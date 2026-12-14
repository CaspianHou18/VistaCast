# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file is derived from the FourCastNet 3 network of NVIDIA's makani
# (https://github.com/NVIDIA/makani), released under the Apache License 2.0.
# We thank the makani authors for making it available.
#
# Modifications for VistaCast: forward-mode (JVP) support for the DISCO and spectral
# operators, level-stacked grouped encoders and decoders, a matmul resampler, FiLM
# conditioning of the processor blocks, static surface inputs (land-sea mask, orography,
# TOA shortwave), a G/L block pattern with an adjustable local radius, and gradient
# checkpointing levels. The distributed (multi-GPU spatial) code paths and the model
# registry wrapper of the original are removed.

import math

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.amp as amp
from torch.utils.checkpoint import checkpoint

from contextlib import contextmanager
from functools import partial

# helpers
from makani.models.common import DropPath, LayerScale, MLP, SpectralConv
from vistacast import masks
from vistacast.features import get_channel_groups, get_water_channels
from vistacast.pos_embed import SphericalPositionalEmbedding

# get spectral transforms and spherical convolutions from torch_harmonics
import torch_harmonics as th

# torch-harmonics >= 0.9 routes every FFT output through a custom autograd Function that
# has no forward-mode rule. The map is the identity, so the tangent passes straight
# through; it has to stay aliased the same way the primal is, otherwise autograd rejects it.
try:
    from torch_harmonics.utils import _EnsureContiguous

    def _ensure_contiguous_jvp(ctx, tangent):
        return tangent.view_as(tangent) if tangent.is_contiguous() else tangent.contiguous()

    _EnsureContiguous.jvp = staticmethod(_ensure_contiguous_jvp)
except ImportError:
    pass


# The DISCO CUDA kernels and makani's compiled spectral contractions carry no
# forward-mode rule, so the iMF directional derivative is propagated by hand. Both
# operators are linear in the activation, which makes the output tangent the same
# operator applied to the input tangent -- exact, and still on the native kernels.
def _local_convolution(conv, x):
    primal, tangent = fwAD.unpack_dual(x)
    if tangent is None:
        return conv(x)
    if conv.bias is not None:
        raise NotImplementedError("Forward-mode DISCO convolutions assume no bias")
    return fwAD.make_dual(conv(primal), conv(tangent))


def _match_tangent_dtype(x):
    """Normalisation accumulates its forward-mode tangent in float32 even for a bfloat16
    primal, and the mismatched dual is then rejected by the next autocast operator."""
    primal, tangent = fwAD.unpack_dual(x)
    if tangent is None or tangent.dtype == primal.dtype:
        return x
    return fwAD.make_dual(primal, tangent.to(primal.dtype))


def _spectral_contraction(conv, x):
    if fwAD.unpack_dual(x).tangent is None:
        return conv._contract(
            x, conv.weight, separable=conv.separable, operator_type=conv.operator_type
        )
    # makani's contractions are torch.compile'd, and inductor cannot trace dual complex
    # tensors, so the tangent-carrying pass runs the same contraction eagerly.
    if conv.separable:
        equation = "bgixy,gixy->bgoxy" if conv.operator_type == "diagonal" else "bgixy,gix->bgoxy"
    else:
        equation = "bgixy,gioxy->bgoxy" if conv.operator_type == "diagonal" else "bgixy,giox->bgoxy"
    return torch.einsum(equation, x, conv.weight).contiguous()


# heuristic for finding theta_cutoff
def _compute_cutoff_radius(nlat, kernel_shape, basis_type):
    theta_cutoff_factor = {"piecewise linear": 0.5, "morlet": 0.5, "zernike": math.sqrt(2.0)}

    return (kernel_shape[0] + 1) * theta_cutoff_factor[basis_type] * math.pi / float(nlat - 1)


def _as_slice(indices):
    """The slice equal to a list of channel indices when they form a contiguous range, else None."""
    indices = [int(i) for i in indices]
    if indices and indices == list(range(indices[0], indices[0] + len(indices))):
        return slice(indices[0], indices[0] + len(indices))
    return None

def _soft_clamp(x: torch.Tensor, offset: float = 0.0):
    x = x + offset
    y = torch.where(x > 0.0, x**2, 0.0)
    y = torch.where(x >= 0.5, x - 0.25, y)
    return y


@contextmanager
def _full_float32_matmul():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


class _TwoSidedMatmul(torch.autograd.Function):
    """a @ x @ b in full float32, whatever torch.set_float32_matmul_precision says, so that the
    interpolation weights are not rounded to bfloat16 or TF32; likewise in backward and jvp."""

    @staticmethod
    def forward(x, a, b):
        with _full_float32_matmul():
            return torch.matmul(torch.matmul(a, x), b)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, a, b = inputs
        ctx.save_for_backward(a, b)
        ctx.save_for_forward(a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        with _full_float32_matmul():
            return torch.matmul(torch.matmul(a.mT, grad), b.mT), None, None

    @staticmethod
    def jvp(ctx, x_tangent, a_tangent, b_tangent):
        a, b = ctx.saved_tensors
        with _full_float32_matmul():
            return torch.matmul(torch.matmul(a, x_tangent), b)


class MatmulResampleS2(nn.Module):
    """torch-harmonics' bilinear ResampleS2 as a latitude matrix and a longitude matrix. The
    indexed interpolation spends its backward in a scatter; the two matmuls do not."""

    def __init__(self, nlat_in, nlon_in, nlat_out, nlon_out, grid_in="equiangular", grid_out="equiangular"):
        super().__init__()
        ref = th.ResampleS2(nlat_in, nlon_in, nlat_out, nlon_out, grid_in=grid_in, grid_out=grid_out, mode="bilinear")
        self.skip_resampling = bool(ref.skip_resampling)
        self.expand_poles = bool(ref.expand_poles)

        # rows of the pole-expanded input that each output latitude interpolates between
        rows = torch.arange(nlat_out)
        lat_weights = ref.lat_weights.squeeze(-1)
        a_lat = torch.zeros(nlat_out, nlat_in + 2 * int(self.expand_poles))
        a_lat.index_put_((rows, ref.lat_idx), 1.0 - lat_weights, accumulate=True)
        a_lat.index_put_((rows, ref.lat_idx + 1), lat_weights, accumulate=True)
        cols = torch.arange(nlon_out)
        a_lon = torch.zeros(nlon_out, nlon_in)
        a_lon.index_put_((cols, ref.lon_idx_left), 1.0 - ref.lon_weights, accumulate=True)
        a_lon.index_put_((cols, ref.lon_idx_right), ref.lon_weights, accumulate=True)
        self.register_buffer("a_lat", a_lat, persistent=False)
        self.register_buffer("a_lon_t", a_lon.T.contiguous(), persistent=False)

    def forward(self, x):
        if self.skip_resampling:
            return x
        if self.expand_poles:
            # as torch-harmonics: the first and last rows' zonal means become the two poles
            pole_shape = (*x.shape[:-2], 1, x.shape[-1])
            north = x[..., :1, :].mean(dim=-1, keepdim=True).expand(pole_shape)
            south = x[..., -1:, :].mean(dim=-1, keepdim=True).expand(pole_shape)
            x = torch.cat([north, x, south], dim=-2)
        return _TwoSidedMatmul.apply(x, self.a_lat.to(x.dtype), self.a_lon_t.to(x.dtype))


class _GroupedEncoderDecoder(nn.Module):
    """makani's one-hidden-layer EncoderDecoder of 1x1 convolutions, one independent copy per
    group, with its initialisation and parameter names; groups=1 is EncoderDecoder itself."""

    def __init__(self, groups, dim, hidden_dim, act_layer, gain=1.0):
        super().__init__()
        self.fwd = nn.Sequential(
            nn.Conv2d(groups * dim, groups * hidden_dim, 1, groups=groups, bias=True),
            act_layer(),
            nn.Conv2d(groups * hidden_dim, groups * dim, 1, groups=groups, bias=False),
        )
        nn.init.normal_(self.fwd[0].weight, mean=0.0, std=math.sqrt(2.0 / dim))
        nn.init.constant_(self.fwd[0].bias, 0.0)
        nn.init.normal_(self.fwd[2].weight, mean=0.0, std=math.sqrt(gain / hidden_dim))

    def forward(self, x):
        return self.fwd(x)


def _stack_level_checkpoint(state_dict, prefix, levels):
    """Checkpoints from before the level encoders and decoders were stacked hold one module per
    pressure level, '<prefix><i>.<name>'; concatenating them level by level gives the stacked tensors."""
    if levels == 1 or f"{prefix}0.conv.weight" not in state_dict:
        return
    names = [key[len(prefix) + 2:] for key in list(state_dict) if key.startswith(f"{prefix}0.")]
    for name in names:
        state_dict[prefix + name] = torch.cat([state_dict.pop(f"{prefix}{i}.{name}") for i in range(levels)])


class DiscreteContinuousEncoder(nn.Module):
    """levels > 1 runs that many independent encoders side by side, one per pressure level, as a
    single convolution grouped by level; inputs and outputs are stacked level by level."""

    def __init__(
        self,
        inp_shape=(721, 1440),
        out_shape=(480, 960),
        grid_in="equiangular",
        grid_out="equiangular",
        inp_chans=2,
        out_chans=2,
        kernel_shape=(3,3),
        basis_type="morlet",
        basis_norm_mode="mean",
        use_mlp=False,
        mlp_ratio=2.0,
        activation_function=nn.GELU,
        groups=1,
        bias=False,
        levels=1,
    ):
        super().__init__()
        self.levels = levels

        # heuristic for finding theta_cutoff
        theta_cutoff = _compute_cutoff_radius(nlat=inp_shape[0], kernel_shape=kernel_shape, basis_type=basis_type)

        # set up local convolution
        self.conv = th.DiscreteContinuousConvS2(
            levels * inp_chans,
            levels * out_chans,
            in_shape=inp_shape,
            out_shape=out_shape,
            kernel_shape=kernel_shape,
            basis_type=basis_type,
            basis_norm_mode=basis_norm_mode,
            grid_in=grid_in,
            grid_out=grid_out,
            groups=levels * groups,
            bias=bias,
            theta_cutoff=theta_cutoff,
        )

        if use_mlp:
            with torch.no_grad():
                self.conv.weight *= math.sqrt(2.0)

            self.act = activation_function()

            self.mlp = _GroupedEncoderDecoder(levels, out_chans, int(mlp_ratio * out_chans), activation_function)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        _stack_level_checkpoint(state_dict, prefix, self.levels)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x):
        dtype = x.dtype

        with amp.autocast(device_type="cuda", enabled=False):
            x = x.float()
            x = _local_convolution(self.conv, x)
            x = x.to(dtype=dtype)

        if hasattr(self, "act"):
            x = self.act(x)

        if hasattr(self, "mlp"):
            x = self.mlp(x)

        return x


class DiscreteContinuousDecoder(nn.Module):
    """levels > 1 stacks independent decoders by pressure level, as in DiscreteContinuousEncoder."""

    def __init__(
        self,
        inp_shape=(480, 960),
        out_shape=(721, 1440),
        grid_in="equiangular",
        grid_out="equiangular",
        inp_chans=2,
        out_chans=2,
        kernel_shape=(3, 3),
        basis_type="morlet",
        basis_norm_mode="mean",
        use_mlp=False,
        mlp_ratio=2.0,
        activation_function=nn.GELU,
        groups=1,
        bias=False,
        upsample_sht=False,
        levels=1,
    ):
        super().__init__()
        self.levels = levels

        if use_mlp:
            self.mlp = _GroupedEncoderDecoder(levels, inp_chans, int(mlp_ratio * inp_chans), activation_function, gain=2.0)

            self.act = activation_function()

        if upsample_sht:
            self.sht = th.RealSHT(*inp_shape, grid=grid_in).float()
            self.isht = th.InverseRealSHT(*out_shape, lmax=self.sht.lmax, mmax=self.sht.mmax, grid=grid_out).float()
            self.upsample = nn.Sequential(self.sht, self.isht)
        else:
            self.upsample = MatmulResampleS2(*inp_shape, *out_shape, grid_in=grid_in, grid_out=grid_out)

        # heuristic for finding theta_cutoff
        # not entirely clear if out or in shape should be used here with a non-conv method for upsampling
        theta_cutoff = _compute_cutoff_radius(nlat=out_shape[0], kernel_shape=kernel_shape, basis_type=basis_type)

        # set up DISCO convolution
        self.conv = th.DiscreteContinuousConvS2(
            levels * inp_chans,
            levels * out_chans,
            in_shape=out_shape,
            out_shape=out_shape,
            kernel_shape=kernel_shape,
            basis_type=basis_type,
            basis_norm_mode=basis_norm_mode,
            grid_in=grid_out,
            grid_out=grid_out,
            groups=levels * groups,
            bias=False,
            theta_cutoff=theta_cutoff,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        _stack_level_checkpoint(state_dict, prefix, self.levels)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x):
        dtype = x.dtype

        if hasattr(self, "act"):
            x = self.act(x)

        if hasattr(self, "mlp"):
            x = self.mlp(x)

        with amp.autocast(device_type="cuda", enabled=False):
            x = x.float()
            x = self.upsample(x)
            x = _local_convolution(self.conv, x)
            x = x.to(dtype=dtype)

        return x


class NeuralOperatorBlock(nn.Module):
    def __init__(
        self,
        forward_transform,
        inverse_transform,
        inp_chans,
        out_chans,
        conv_type="local",
        mlp_ratio=2.0,
        mlp_drop_rate=0.0,
        path_drop_rate=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.Identity,
        num_groups=1,
        skip="identity",
        layer_scale=True,
        use_mlp=False,
        kernel_shape=(3, 3),
        basis_type="morlet",
        basis_norm_mode="mean",
        checkpointing_level=0,
        bias=False,
        cond_dim=0,
        local_radius_factor=2.0,
    ):
        super().__init__()

        # determine some shapes
        self.inp_shape = (forward_transform.nlat, forward_transform.nlon)
        self.out_shape = (inverse_transform.nlat, inverse_transform.nlon)
        self.out_chans = out_chans

        # FiLM modulation from an external conditioning vector (zero-init: identity at start)
        self.film = None
        if cond_dim > 0:
            self.film = nn.Linear(cond_dim, 2 * inp_chans)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

        # gain factor for the convolution
        gain_factor = 1.0

        # disco convolution layer
        if conv_type == "local":

            # heuristic for finding theta_cutoff
            theta_cutoff = local_radius_factor * _compute_cutoff_radius(nlat=self.inp_shape[0], kernel_shape=kernel_shape, basis_type=basis_type)

            self.local_conv = th.DiscreteContinuousConvS2(
                inp_chans,
                inp_chans,
                in_shape=self.inp_shape,
                out_shape=self.out_shape,
                kernel_shape=kernel_shape,
                basis_type=basis_type,
                basis_norm_mode=basis_norm_mode,
                groups=num_groups,
                grid_in=forward_transform.grid,
                grid_out=inverse_transform.grid,
                bias=False,
                theta_cutoff=theta_cutoff,
            )

            with torch.no_grad():
                self.local_conv.weight *= gain_factor

        elif conv_type == "global":
            # convolution layer
            self.global_conv = SpectralConv(
                forward_transform,
                inverse_transform,
                inp_chans,
                inp_chans,
                operator_type="dhconv",
                num_groups=num_groups,
                bias=bias,
                gain=gain_factor,
            )
        else:
            raise ValueError(f"Unknown convolution type {conv_type}")

        # norm layer
        self.norm = norm_layer()

        if use_mlp == True:
            mlp_hidden_dim = int(inp_chans * mlp_ratio)
            self.mlp = MLP(
                in_features=inp_chans,
                out_features=out_chans,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop_rate=mlp_drop_rate,
                drop_type="features",
                checkpointing=(checkpointing_level >= 2),
                gain=gain_factor,
            )

        # dropout
        self.drop_path = DropPath(path_drop_rate) if path_drop_rate > 0.0 else nn.Identity()

        if layer_scale:
            self.layer_scale = LayerScale(out_chans)
        else:
            self.layer_scale = nn.Identity()

        # skip connection
        if skip == "linear":
            gain_factor = 1.0
            self.skip = nn.Conv2d(inp_chans, out_chans, 1, 1, bias=False)
            torch.nn.init.normal_(self.skip.weight, std=math.sqrt(gain_factor / inp_chans))
        elif skip == "identity":
            self.skip = nn.Identity()
        elif skip == "none":
            pass
        else:
            raise ValueError(f"Unknown skip connection type {skip}")

    def _forward_global(self, x):
        dtype = x.dtype
        residual = x
        x = x.float()

        with amp.autocast(device_type="cuda", enabled=False):
            x = self.global_conv.forward_transform(x).contiguous()
            if self.global_conv.scale_residual:
                residual = self.global_conv.inverse_transform(x)
                residual = residual.to(dtype)

        batch, channels, height, width = x.shape
        x = x.reshape(
            batch,
            self.global_conv.num_groups,
            channels // self.global_conv.num_groups,
            height,
            width,
        )
        x = _spectral_contraction(self.global_conv, x)
        x = x.reshape(batch, self.global_conv.out_channels, height, width).contiguous()

        with amp.autocast(device_type="cuda", enabled=False):
            x = self.global_conv.inverse_transform(x)

        if hasattr(self.global_conv, "bias"):
            x = x + self.global_conv.bias

        return x.to(dtype=dtype), residual

    def forward(self, x, cond_emb=None):
        if hasattr(self, "global_conv"):
            dx, _ = self._forward_global(x)
        elif hasattr(self, "local_conv"):
            dx = _local_convolution(self.local_conv, x)

        if hasattr(self, "norm"):
            dx = _match_tangent_dtype(self.norm(dx))

        if self.film is not None and cond_emb is not None:
            scale, shift = self.film(cond_emb.to(dtype=dx.dtype)).chunk(2, dim=-1)
            dx = dx * (1.0 + scale[..., None, None]) + shift[..., None, None]

        if hasattr(self, "mlp"):
            dx = self.mlp(dx)

        dx = self.drop_path(dx)

        if hasattr(self, "skip"):
            x = self.skip(x[..., : self.out_chans, :, :]) + self.layer_scale(dx)
        else:
            x = dx

        return x


class AtmoSphericNeuralOperatorNet(nn.Module):
    """
    Backbone of the FourCastNet2 architecture. Uses a Spherical Neural Operator which is derived from the
    Spherical Fourier Neural Operator and augmented with localized spherical Neural Operator Convolutions.
    Encoder and Decoder are grouped into channel groups to treat atmospheric and surface variables appropriately.

    References:
    [1] Bonev et al., Spherical Fourier Neural Operators: Learning Stable Dynamics on the Sphere
    [2] Ocampo et al., Scalable and Equivariant Spherical CNNs by Discrete-Continuous (DISCO) Convolutions
    [3] Liu-Schiaffini et al., Neural Operators with Localized Integral and Differential Kernels
    """

    def __init__(
        self,
        model_grid_type="equiangular",
        sht_grid_type="legendre-gauss",
        inp_shape=(721, 1440),
        out_shape=(721, 1440),
        kernel_shape=(3, 3),
        filter_basis_type="morlet",
        filter_basis_norm_mode="mean",
        scale_factor=8,
        encoder_mlp=False,
        upsample_sht=False,
        channel_names=[],
        output_channel_names=None,
        aux_channel_names=[],
        n_history=0,
        atmo_embed_dim=8,
        surf_embed_dim=8,
        aux_embed_dim=8,
        num_layers=4,
        num_groups=1,
        use_mlp=True,
        mlp_ratio=2.0,
        activation_function="gelu",
        layer_scale=True,
        pos_drop_rate=0.0,
        path_drop_rate=0.0,
        mlp_drop_rate=0.0,
        normalization_layer="none",
        max_modes=None,
        hard_thresholding_fraction=1.0,
        sfno_block_frequency=2,
        block_pattern=None,
        local_radius_factor=2.0,
        grouped_encoder=True,
        static_fields=(),
        orography_normalization="standard",
        big_skip=False,
        clamp_water=False,
        bias=False,
        checkpointing_level=0,
        freeze_encoder=False,
        freeze_processor=False,
        pos_embed=False,
        cond_dim=0,
        **kwargs,
    ):
        super().__init__()

        self.inp_shape = inp_shape
        self.out_shape = out_shape
        self.atmo_embed_dim = atmo_embed_dim
        self.surf_embed_dim = surf_embed_dim
        self.aux_embed_dim = aux_embed_dim
        self.big_skip = big_skip
        self.checkpointing_level = checkpointing_level

        # input history is not supported
        assert n_history == 0

        # compute the downscaled image size
        self.h = int(self.inp_shape[0] // scale_factor)
        self.w = int(self.inp_shape[1] // scale_factor)

        # initialize spectral transforms
        self._init_spectral_transforms(model_grid_type, sht_grid_type, hard_thresholding_fraction, max_modes)

        # compute static permutations to extract
        output_channel_names = channel_names if output_channel_names is None else output_channel_names
        self._precompute_channel_groups(channel_names, output_channel_names, aux_channel_names)

        # compute the total number of internal groups
        self.n_out_chans = self.n_atmo_groups * self.n_out_atmo_chans + self.n_out_surf_chans
        self.total_embed_dim = self.n_atmo_groups * self.atmo_embed_dim + self.surf_embed_dim
        # Static inputs join the surface encoder: the land-sea mask always, then the fixed
        # fields named in static_fields, then TOA shortwave of the valid day if requested.
        static_fields = list(static_fields)
        self.use_toa_sw = "toa_sw" in static_fields
        fixed_fields = [name for name in static_fields if name != "toa_sw"]
        if self.n_surf_chans > 0:
            surface_static = [masks.load_lsm()[None].astype(np.float32)]
            if fixed_fields:
                surface_static.append(masks.load_static_fields(fixed_fields, orography_normalization))
            surface_static = torch.from_numpy(np.concatenate(surface_static, axis=0))
            self.register_buffer("surface_static", surface_static, persistent=False)
            if self.use_toa_sw:
                self.register_buffer("toa_sw", torch.from_numpy(masks.load_toa_sw()), persistent=False)
        elif static_fields:
            raise ValueError("static_fields need surface channels to enter the surface encoder.")

        # convert kernel shape to tuple
        kernel_shape = tuple(kernel_shape)

        # determine activation function
        if activation_function == "relu":
            activation_function = nn.ReLU
        elif activation_function == "gelu":
            activation_function = nn.GELU
        elif activation_function == "silu":
            activation_function = nn.SiLU
        else:
            raise ValueError(f"Unknown activation function {activation_function}")

        # a separate atmospheric encoder/decoder per pressure level, all levels run as one stacked module
        self.atmo_encoder = DiscreteContinuousEncoder(
            inp_shape=inp_shape,
            out_shape=(self.h, self.w),
            inp_chans=self.n_atmo_chans,
            out_chans=self.atmo_embed_dim,
            grid_in=model_grid_type,
            grid_out=sht_grid_type,
            kernel_shape=kernel_shape,
            basis_type=filter_basis_type,
            basis_norm_mode=filter_basis_norm_mode,
            activation_function=activation_function,
            groups=math.gcd(self.n_atmo_chans, self.atmo_embed_dim) if grouped_encoder else 1,
            bias=bias,
            use_mlp=encoder_mlp,
            levels=self.n_atmo_groups,
        )

        # encoder for the surface channels
        if self.n_surf_chans > 0:
            surf_input_chans = self.n_surf_chans + self.surface_static.shape[0] + int(self.use_toa_sw)
            self.surf_encoder = DiscreteContinuousEncoder(
                inp_shape=inp_shape,
                out_shape=(self.h, self.w),
                inp_chans=surf_input_chans,
                out_chans=self.surf_embed_dim,
                grid_in=model_grid_type,
                grid_out=sht_grid_type,
                kernel_shape=kernel_shape,
                basis_type=filter_basis_type,
                basis_norm_mode=filter_basis_norm_mode,
                activation_function=activation_function,
                groups=math.gcd(surf_input_chans, self.surf_embed_dim) if grouped_encoder else 1,
                bias=bias,
                use_mlp=encoder_mlp,
            )

        self.atmo_decoder = DiscreteContinuousDecoder(
            inp_shape=(self.h, self.w),
            out_shape=out_shape,
            inp_chans=self.atmo_embed_dim,
            out_chans=self.n_out_atmo_chans,
            grid_in=sht_grid_type,
            grid_out=model_grid_type,
            kernel_shape=kernel_shape,
            basis_type=filter_basis_type,
            basis_norm_mode=filter_basis_norm_mode,
            activation_function=activation_function,
            groups=math.gcd(self.n_out_atmo_chans, self.atmo_embed_dim) if grouped_encoder else 1,
            bias=bias,
            use_mlp=encoder_mlp,
            upsample_sht=upsample_sht,
            levels=self.n_atmo_groups,
        )

        # decoder for the surface variables
        if self.n_out_surf_chans > 0:
            self.surf_decoder = DiscreteContinuousDecoder(
                inp_shape=(self.h, self.w),
                out_shape=out_shape,
                inp_chans=self.surf_embed_dim,
                out_chans=self.n_out_surf_chans,
                grid_in=sht_grid_type,
                grid_out=model_grid_type,
                kernel_shape=kernel_shape,
                basis_type=filter_basis_type,
                basis_norm_mode=filter_basis_norm_mode,
                activation_function=activation_function,
                groups=math.gcd(self.n_out_surf_chans, self.surf_embed_dim) if grouped_encoder else 1,
                bias=bias,
                use_mlp=encoder_mlp,
                upsample_sht=upsample_sht,
            )

        # encoder for the auxiliary channels
        if self.n_aux_chans > 0:
            self.aux_encoder = DiscreteContinuousEncoder(
                inp_shape=inp_shape,
                out_shape=(self.h, self.w),
                inp_chans=self.n_aux_chans,
                out_chans=self.aux_embed_dim,
                grid_in=model_grid_type,
                grid_out=sht_grid_type,
                kernel_shape=kernel_shape,
                basis_type=filter_basis_type,
                basis_norm_mode=filter_basis_norm_mode,
                activation_function=activation_function,
                groups=math.gcd(self.n_aux_chans, self.aux_embed_dim),
                bias=bias,
                use_mlp=encoder_mlp,
            )

        # dropout
        self.pos_drop = nn.Dropout(p=pos_drop_rate) if pos_drop_rate > 0.0 else nn.Identity()
        dpr = [x.item() for x in torch.linspace(0, path_drop_rate, num_layers)]

        if pos_embed == "sphere":
            self.pos_embed = SphericalPositionalEmbedding(
                self.total_embed_dim,
                grid=sht_grid_type,
            )
        elif pos_embed == "latlon" or pos_embed==True:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.total_embed_dim, self.h, self.w))
            nn.init.constant_(self.pos_embed, 0.0)
        elif pos_embed == "lat":
            self.pos_embed = nn.Parameter(torch.zeros(1, self.total_embed_dim, self.h, 1))
            nn.init.constant_(self.pos_embed, 0.0)
        elif pos_embed == "const":
            self.pos_embed = nn.Parameter(torch.zeros(1, self.total_embed_dim, 1, 1))
            nn.init.constant_(self.pos_embed, 0.0)
        else:
            self.pos_embed = None

        # Internal NO blocks
        self.blocks = nn.ModuleList([])
        # G is a global spectral block and L a local DISCO block; without a pattern the
        # global blocks repeat every sfno_block_frequency layers.
        if block_pattern is None:
            block_pattern = "".join("G" if i % sfno_block_frequency == 0 else "L" for i in range(num_layers))
        if len(block_pattern) != num_layers or set(block_pattern) - {"G", "L"}:
            raise ValueError(f"block_pattern {block_pattern!r} must be {num_layers} letters of G and L")
        for i in range(num_layers):
            conv_type = "global" if block_pattern[i] == "G" else "local"

            block = NeuralOperatorBlock(
                self.sht,
                self.isht,
                self.total_embed_dim + (self.n_aux_chans > 0) * self.aux_embed_dim,
                self.total_embed_dim,
                conv_type=conv_type,
                mlp_ratio=mlp_ratio,
                mlp_drop_rate=mlp_drop_rate,
                path_drop_rate=dpr[i],
                act_layer=activation_function,
                norm_layer=self._get_norm_layer_handle(
                    self.h,
                    self.w,
                    self.total_embed_dim + (self.n_aux_chans > 0) * self.aux_embed_dim,
                    normalization_layer=normalization_layer,
                    sht_grid_type=sht_grid_type,
                ),
                skip="identity",
                layer_scale=layer_scale,
                use_mlp=use_mlp,
                kernel_shape=kernel_shape,
                basis_type=filter_basis_type,
                basis_norm_mode=filter_basis_norm_mode,
                bias=bias,
                checkpointing_level=checkpointing_level,
                cond_dim=int(cond_dim),
                local_radius_factor=local_radius_factor,
            )

            self.blocks.append(block)

        # residual prediction
        if self.big_skip:
            self.residual_transform = nn.Conv2d(self.n_out_chans, self.n_out_chans, 1, bias=False)
            scale = math.sqrt(0.5 / self.n_out_chans)
            nn.init.normal_(self.residual_transform.weight, mean=0.0, std=scale)

        # controlled output normalization of q and tcwv
        if clamp_water:
            water_chans = get_water_channels(output_channel_names)
            if len(water_chans) > 0:
                self.register_buffer("water_channels", torch.LongTensor(water_chans), persistent=False)

        # freeze the encoder/decoder
        if freeze_encoder:
            frozen_params = list(self.atmo_encoder.parameters()) + list(self.atmo_decoder.parameters())
            if hasattr(self, "surf_encoder"):
                frozen_params += list(self.surf_encoder.parameters()) + list(self.surf_decoder.parameters())
            if hasattr(self, "aux_encoder"):
                frozen_params += list(self.aux_encoder.parameters())
            if self.big_skip:
                frozen_params += list(self.residual_transform.parameters())
            for param in frozen_params:
                param.requires_grad = False

        # freeze the processor part
        if freeze_processor:
            frozen_params = self.blocks.parameters()
            for param in frozen_params:
                param.requires_grad = False

    @torch.compiler.disable(recursive=False)
    def _init_spectral_transforms(
        self,
        model_grid_type="equiangular",
        sht_grid_type="legendre-gauss",
        hard_thresholding_fraction=1.0,
        max_modes=None,
    ):
        """
        Initialize the spectral transforms based on the maximum number of modes to keep. Handles the computation
        of local image shapes and domain parallelism.
        """

        # precompute the cutoff frequency on the sphere
        if max_modes is not None:
            modes_lat, modes_lon = max_modes
        else:
            modes_lat = int(self.h * hard_thresholding_fraction)
            modes_lon = int((self.w // 2 + 1) * hard_thresholding_fraction)

        self.sht = th.RealSHT(self.h, self.w, lmax=modes_lat, mmax=modes_lon, grid=sht_grid_type).float()
        self.isht = th.InverseRealSHT(self.h, self.w, lmax=modes_lat, mmax=modes_lon, grid=sht_grid_type).float()

    @torch.compiler.disable(recursive=True)
    def _get_norm_layer_handle(
        self,
        h,
        w,
        embed_dim,
        normalization_layer="none",
        sht_grid_type="legendre-gauss",
    ):
        """
        get the handle for initializing normalization layers
        """
        # pick norm layer
        if normalization_layer == "instance_norm":
            norm_layer_handle = partial(nn.InstanceNorm2d, num_features=embed_dim, eps=1e-6, affine=True, track_running_stats=False)
        elif normalization_layer == "instance_norm_s2":
            from makani.models.common import GeometricInstanceNormS2
            norm_layer_handle = partial(
                GeometricInstanceNormS2,
                img_shape=(h, w),
                crop_shape=(h, w),
                crop_offset=(0, 0),
                grid_type=sht_grid_type,
                pole_mask=0,
                num_features=embed_dim,
                eps=1e-6,
                affine=True,
            )
        elif normalization_layer == "none":
            norm_layer_handle = nn.Identity
        else:
            raise NotImplementedError(f"Error, normalization {normalization_layer} not implemented.")

        return norm_layer_handle

    @torch.compiler.disable(recursive=True)
    def _precompute_channel_groups(
        self,
        channel_names=[],
        output_channel_names=[],
        aux_channel_names=[],
    ):
        """
        group the channels appropriately into atmospheric pressure levels and surface variables
        """

        atmo_chans, surf_chans, aux_chans, pressure_lvls = get_channel_groups(channel_names, aux_channel_names)
        out_atmo_chans, out_surf_chans, _, out_pressure_lvls = get_channel_groups(output_channel_names)
        if list(pressure_lvls) != list(out_pressure_lvls):
            raise ValueError("Input and output atmospheric pressure levels must match.")

        # compute how many channel groups will be kept internally
        self.n_atmo_groups = len(pressure_lvls)
        self.n_atmo_chans = len(atmo_chans) // self.n_atmo_groups

        # make sure they are divisible. Attention! This does not guarantee that the grouping is correct
        if len(atmo_chans) % self.n_atmo_groups:
            raise ValueError(f"Expected number of atmospheric variables to be divisible by number of atmospheric groups but got {len(atmo_chans)} and {self.n_atmo_groups}")

        self.register_buffer("atmo_channels", torch.LongTensor(atmo_chans), persistent=False)
        self.register_buffer("surf_channels", torch.LongTensor(surf_chans), persistent=False)
        self.register_buffer("aux_channels", torch.LongTensor(aux_chans), persistent=False)
        self.register_buffer("out_atmo_channels", torch.LongTensor(out_atmo_chans), persistent=False)
        self.register_buffer("out_surf_channels", torch.LongTensor(out_surf_chans), persistent=False)

        # contiguous channel ranges are read as slices, views whose backward is no scatter, and
        # outputs already in atmosphere-then-surface order are assembled by concatenation
        self._channel_slices = {"atmo_channels": _as_slice(atmo_chans), "surf_channels": _as_slice(surf_chans)}
        self._outputs_in_order = _as_slice(list(out_atmo_chans) + list(out_surf_chans)) == slice(0, len(out_atmo_chans) + len(out_surf_chans))

        self.n_surf_chans = self.surf_channels.shape[0]
        self.n_aux_chans = self.aux_channels.shape[0]
        self.n_out_atmo_chans = len(out_atmo_chans) // self.n_atmo_groups
        self.n_out_surf_chans = self.out_surf_channels.shape[0]

        return
    
    @torch.jit.ignore
    def no_weight_decay(self):
        return {name for name, _ in self.named_parameters() if "pos_embed" in name}

    def _select_channels(self, x, name):
        index = self._channel_slices[name]
        return x[..., getattr(self, name) if index is None else index, :, :]

    def encode(self, x, doy=None):
        """
        forward pass for the encoder; doy is the no-leap day of year of the valid date,
        needed only when TOA shortwave is an input
        """
        batchdims = x.shape[:-3]

        n_atmo = self.n_atmo_groups * self.n_atmo_chans
        x_atmo = self._select_channels(x, "atmo_channels").contiguous().reshape(-1, n_atmo, *x.shape[-2:])
        x_atmo = self.atmo_encoder(x_atmo)
        x_out = x_atmo.reshape(*batchdims, self.n_atmo_groups * self.atmo_embed_dim, *x_atmo.shape[-2:])

        if hasattr(self, "surf_encoder"):
            x_surf = self._select_channels(x, "surf_channels").contiguous()
            batchdims = x_surf.shape[:-3]
            static = self.surface_static.to(dtype=x.dtype).expand(*batchdims, -1, *self.inp_shape)
            parts = [x_surf, static]
            if self.use_toa_sw:
                if doy is None:
                    raise ValueError("TOA shortwave input needs the day of year of the valid date.")
                # linear interpolation between the daily rows; 29 February sits at 58.5
                doy = doy.to(device=x.device, dtype=torch.float32)
                lower = doy.floor().long() % 365
                weight = (doy - doy.floor())[:, None]
                toa = (1.0 - weight) * self.toa_sw[lower] + weight * self.toa_sw[(lower + 1) % 365]
                toa = toa.to(dtype=x.dtype).view(*batchdims, 1, self.inp_shape[0], 1)
                parts.append(toa.expand(*batchdims, 1, *self.inp_shape))
            x_surf = torch.cat(parts, dim=-3)
            x_surf = self.surf_encoder(x_surf)
            x_out = torch.cat((x_out, x_surf), dim=-3)

        x_out = x_out.reshape(*batchdims, self.total_embed_dim, *x_out.shape[-2:])

        return x_out

    def encode_auxiliary_channels(self, x):
        """
        returns the embedded auxiliary channels
        """
        batchdims = x.shape[:-3]

        if hasattr(self, "aux_encoder"):
            x_aux = x[..., self.aux_channels, :, :]
            x_aux = self.aux_encoder(x_aux)
            x_aux = x_aux.reshape(*batchdims, self.aux_embed_dim, *x_aux.shape[-2:])
        else:
            x_aux = None

        return x_aux

    def decode(self, x):
        """
        forward pass for the decoder
        """

        batchdims = x.shape[:-3]

        n_atmo_embed = self.n_atmo_groups * self.atmo_embed_dim
        x_atmo = x[..., :n_atmo_embed, :, :].contiguous().reshape(-1, n_atmo_embed, *x.shape[-2:])
        x_atmo = self.atmo_decoder(x_atmo)
        x_atmo = x_atmo.reshape(*batchdims, self.n_atmo_groups * self.n_out_atmo_chans, *x_atmo.shape[-2:])

        x_surf = None
        if hasattr(self, "surf_decoder"):
            x_surf = self.surf_decoder(x[..., -self.surf_embed_dim :, :, :])
            x_surf = x_surf.reshape(*batchdims, -1, *x_surf.shape[-2:])

        if self._outputs_in_order:
            return x_atmo if x_surf is None else torch.cat([x_atmo, x_surf], dim=-3)

        x_out = torch.zeros(*batchdims, self.n_out_chans, *x_atmo.shape[-2:], dtype=x.dtype, device=x.device)
        x_out[..., self.out_atmo_channels, :, :] = x_atmo
        if x_surf is not None:
            x_out[..., self.out_surf_channels, :, :] = x_surf

        return x_out

    def processor_blocks(self, x, x_aux, cond_emb=None):
        x = self.pos_drop(x)

        # do the feature extraction
        for blk in self.blocks:

            # append the auxiliary channels to the input of each block
            if x_aux is not None:
                x = torch.cat([x, x_aux], dim=-3)

            if self.checkpointing_level >= 3:
                x = checkpoint(blk, x, cond_emb, use_reentrant=False)
            else:
                x = blk(x, cond_emb=cond_emb)

        return x

    def clamp_water_channels(self, x):
        """clamp water channels with a smooth, positive activation function"""
        if hasattr(self, "water_channels"):
            w = _soft_clamp(x[..., self.water_channels, :, :])
            x[..., self.water_channels, :, :] = w

        return x

    def forward(self, x, cond_emb=None, doy=None):

        # save big skip
        if self.big_skip:
            residual = x[..., : self.n_out_chans, :, :].contiguous()

        # extract embeddings for the auxiliary embeddings
        x_aux = self.encode_auxiliary_channels(x)

        # run the encoder
        if self.checkpointing_level >= 1:
            x = checkpoint(self.encode, x, doy, use_reentrant=False)
        else:
            x = self.encode(x, doy)

        if isinstance(self.pos_embed, nn.Module):
            x = self.pos_embed(x)
        elif self.pos_embed is not None:
            x = x + self.pos_embed
            
        # run the processor
        x = self.processor_blocks(x, x_aux, cond_emb=cond_emb)

        # run the decoder
        if self.checkpointing_level >= 1:
            x = checkpoint(self.decode, x, use_reentrant=False)
        else:
            x = self.decode(x)

        if self.big_skip:
            x = x + self.residual_transform(residual)

        # apply output transform
        x = self.clamp_water_channels(x)

        return x
