"""Spherical colored Gaussian source for one-step residual flow matching."""

import json
import math

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch_harmonics as th
from torch import amp

from vistacast import masks


class ColoredNoiseSampler(nn.Module):
    def __init__(self, stats_file, ar1_rho_scale=1.0, ar1_cutoff_degree=0.0, ar1_rho_degree=0.0,
                 ar1_shared_scale=1.0, ar1_taper_degree=0, spectrum="colored", ar1_independent_channels=()):
        """spectrum "white" keeps only the fitted temporal persistence: every degree and
        channel gets unit, uncorrelated power, so the field is spatially white but its
        AR(1) chain still carries the per-degree memory. It isolates the temporal part
        of the colored source. "nocov" drops the cross-channel covariance and keeps each
        channel's spectrum; "novarmap" drops the spatial variance modulation and keeps
        only the land/sea validity of each channel.

        ar1_independent_channels names channels that leave the AR(1) chain: their noise is
        drawn afresh every day, and the other channels keep the chain as it is. Such a
        channel still follows the chain for the small part of its variance that it shares
        with the channels before it through the cross-channel covariance. It is meant for
        the slow surface channels at the end of the channel list (SST, soil water), whose
        state already integrates the daily residuals, so a persistent source
        over-disperses them."""
        super().__init__()
        if spectrum not in {"colored", "white", "nocov", "novarmap"}:
            raise ValueError("spectrum must be 'colored', 'white', 'nocov' or 'novarmap'")
        with h5py.File(stats_file, "r") as f:
            V = f["V"][:].astype(np.float32)
            var_map = f["var_map"][:].astype(np.float32)
            rho_l = f["rho_l"][:].astype(np.float32)
            shared_l = f["shared_l"][:].astype(np.float32)
            self.channel_names = json.loads(f.attrs["channels"])
            sht_lmax = int(f.attrs.get("sht_lmax", V.shape[0]))
            sht_mmax = int(f.attrs.get("sht_mmax", sht_lmax))

        if spectrum == "white":
            V = np.broadcast_to(np.eye(V.shape[-1], dtype=np.float32), V.shape).copy()
            var_map = np.ones_like(var_map)
        elif spectrum == "nocov":
            V = V * np.eye(V.shape[-1], dtype=np.float32)
        elif spectrum == "novarmap":
            # mask over valid area fraction: area-mean one like var_map, zero off-domain
            valid = masks.get_channel_valid_mask(self.channel_names)
            valid = np.ones_like(var_map) if valid is None else valid[0]
            weights = np.cos(np.linspace(-np.pi / 2, np.pi / 2, var_map.shape[-2]))[:, None]
            fraction = (valid * weights).mean(axis=(-2, -1)) / weights.mean()
            var_map = (valid / fraction[:, None, None]).astype(np.float32)
        self.n_channels = V.shape[-1]
        self.ar1_independent = [self.channel_names.index(name) for name in ar1_independent_channels]
        self.grid_shape = tuple(var_map.shape[-2:])
        self.register_buffer("V", torch.from_numpy(V), persistent=False)
        self.register_buffer("var_map", torch.from_numpy(var_map), persistent=False)
        # The fitted persistence is kept as-is so the scaled version can be re-derived
        # later, for example when an evaluation overrides the scales of a trained model.
        self.register_buffer("fitted_rho_l", torch.from_numpy(rho_l), persistent=False)
        self.register_buffer("fitted_shared_l", torch.from_numpy(shared_l), persistent=False)
        # the persistence in use, per degree and channel
        self.register_buffer("rho", torch.zeros(V.shape[0], self.n_channels), persistent=False)
        self.register_buffer("shared", torch.zeros(V.shape[0], self.n_channels), persistent=False)
        self.set_ar1_scales(ar1_rho_scale, ar1_cutoff_degree, ar1_shared_scale, ar1_taper_degree, ar1_rho_degree)

        height, width = self.grid_shape
        self.sht = th.RealSHT(height, width, lmax=sht_lmax, mmax=sht_mmax, grid="equiangular").float()
        self.isht = th.InverseRealSHT(
            height, width, lmax=self.sht.lmax, mmax=self.sht.mmax, grid="equiangular"
        ).float()
        scale_m = torch.ones(self.sht.mmax)
        scale_m[1:] = 1.0 / math.sqrt(2.0)
        self.register_buffer("_scale_m", scale_m, persistent=False)
        self._chol = None
        # The colored spectrum is calibrated by var_map; the white one is normalised once
        # so a draw has unit variance on the sphere, like torch.randn on the grid.
        self.register_buffer("field_scale", torch.ones(()), persistent=False)
        if spectrum == "white":
            generator = torch.Generator().manual_seed(0)
            with torch.no_grad():
                field = self.sample(8, generator=generator)
            weights = torch.cos(torch.linspace(-math.pi / 2, math.pi / 2, height)).clamp_min(0.0)
            weights = (weights / weights.sum()).view(1, 1, -1, 1)
            self.field_scale.fill_(1.0 / (field.square() * weights).sum(dim=2).mean().sqrt())

    def set_ar1_scales(self, rho_scale=1.0, cutoff_degree=0.0, shared_scale=1.0, taper_degree=0, rho_degree=0.0):
        """Set the day-to-day correlation of the chain for every degree and channel.

        `shared` is the share of a degree's variance that a member draws once and keeps for
        the whole rollout, like a perturbation of the model itself; the rest is redrawn
        daily with lag-one correlation `rho`. With cutoff_degree l0 the fixed share is
        1 / (1 + (l / l0)^2), the response of the
        smoother (1 - L^2 laplacian)^-1 with L = radius / l0: the planetary scales are
        held, the small scales are redrawn, and l0 is where the two parts are equal. The
        one-step residual cannot give this share, because how much memory an ensemble
        needs depends on how the rollout damps the member differences.

        With rho_degree l1 the lag-one correlation is 1 / (1 + l / l1), one half at l1. It
        falls more slowly with degree than the fixed share, so the scales between the two
        cutoffs are not held but still change gradually from day to day.

        cutoff_degree 0 and rho_degree 0 fall back to the fitted spectra: the fitted
        shared_l times shared_scale, the scale falling linearly to nothing from
        taper_degree to the highest degree, and the fitted rho_l times rho_scale.

        Only the day-to-day correlation changes; the marginal draw of every day keeps the
        same spectrum, so a trained one-step model is unaffected.
        """
        degree = np.arange(self.fitted_rho_l.shape[0], dtype=np.float32)
        if rho_degree:
            rho_l = 1.0 / (1.0 + degree / rho_degree)
        else:
            rho_l = self.fitted_rho_l.cpu().numpy() * rho_scale
        if cutoff_degree:
            shared_l = 1.0 / (1.0 + (degree / cutoff_degree) ** 2)
        else:
            scale = np.full_like(degree, shared_scale)
            if taper_degree:
                scale *= np.clip((degree[-1] - degree) / (degree[-1] - taper_degree), 0.0, 1.0)
            shared_l = np.clip(self.fitted_shared_l.cpu().numpy() * scale, 0.0, 1.0)
        self.ar1_rho_scale = float(rho_scale)
        self.ar1_cutoff_degree = float(cutoff_degree)
        self.ar1_rho_degree = float(rho_degree)
        self.ar1_shared_scale = float(shared_scale)
        self.ar1_taper_degree = int(taper_degree)
        rho = torch.from_numpy(np.clip(rho_l, 0.0, 0.999)).to(self.rho)
        shared = torch.from_numpy(shared_l).to(self.shared)
        self.rho.copy_(rho[:, None].expand_as(self.rho))
        self.shared.copy_(shared[:, None].expand_as(self.shared))
        self.rho[:, self.ar1_independent] = 0.0
        self.shared[:, self.ar1_independent] = 0.0

    def _apply(self, fn, recurse=True):
        self._chol = None
        return super()._apply(fn, recurse=recurse)

    def _get_chol(self):
        if self._chol is None:
            scale = self.V.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).mean(dim=-1)
            eye = torch.eye(self.n_channels, device=self.V.device, dtype=self.V.dtype)
            with amp.autocast(device_type="cuda", enabled=False):
                self._chol = torch.linalg.cholesky(self.V + 1e-6 * scale[:, None, None] * eye)
        return self._chol

    def _draw_eps(self, batch_size, generator=None):
        shape = (batch_size, self.sht.lmax, self.sht.mmax, self.n_channels)
        scale = self._scale_m.view(1, 1, -1, 1)
        real = torch.randn(shape, generator=generator, device=self.V.device) * scale
        imag = torch.randn(shape, generator=generator, device=self.V.device) * scale
        return real, imag

    def _grid_field(self, real, imag):
        chol = self._get_chol()
        with amp.autocast(device_type="cuda", enabled=False):
            coeff_real = torch.einsum("lcd,nlmd->nlmc", chol, real.float())
            coeff_imag = torch.einsum("lcd,nlmd->nlmc", chol, imag.float())
            coeffs = torch.complex(coeff_real, coeff_imag).permute(0, 3, 1, 2)
            field = self.isht(coeffs)
        return field * self.var_map.clamp_min(0.0).sqrt().unsqueeze(0) * self.field_scale

    def sample(self, batch_size, generator=None, dtype=None):
        real, imag = self._draw_eps(int(batch_size), generator=generator)
        field = self._grid_field(real, imag)
        return field if dtype is None else field.to(dtype=dtype)

    def ar1_field(self, batch_size, chain=None, day_gap=1, generator=None, dtype=None):
        """One day of an AR(1) chain; pass the returned chain back for the next day.

        Each degree mixes a part the member keeps for the whole rollout with a part that
        follows an AR(1) process (see set_ar1_scales), so the large scales accumulate
        across a rollout while the small scales stay close to independent daily draws;
        the channels in ar1_independent_channels have neither of their own. Holding only
        the coefficients between days keeps a long rollout affordable.
        """
        if chain is None:
            chain = (self._draw_eps(batch_size, generator), self._draw_eps(batch_size, generator))
        else:
            shared, (fast_real, fast_imag) = chain
            noise_real, noise_imag = self._draw_eps(batch_size, generator)
            correlation = self.rho[None, :, None, :].pow(day_gap)
            decay = (1.0 - correlation.square()).clamp_min(0.0).sqrt()
            chain = (shared, (correlation * fast_real + decay * noise_real,
                              correlation * fast_imag + decay * noise_imag))
        (shared_real, shared_imag), (fast_real, fast_imag) = chain
        shared = self.shared[None, :, None, :]
        real = shared.sqrt() * shared_real + (1.0 - shared).sqrt() * fast_real
        imag = shared.sqrt() * shared_imag + (1.0 - shared).sqrt() * fast_imag
        field = self._grid_field(real, imag)
        return (field if dtype is None else field.to(dtype=dtype)), chain
