import math
from pathlib import Path

import lightning.pytorch as pl
import torch
import torch.autograd.forward_ad as forward_ad
import torch.nn as nn
import torch_harmonics as th
from torch import amp
from torch.utils.data import DataLoader

from vistacast import calendar_features, colored_noise, config, criterion, dataset, masks, model, pred_dataset, sfno


def _cond_channel_names(names, suffix):
    conditioned = []
    for name in names:
        if "-" in name and name.rsplit("-", 1)[1].isdigit():
            variable, level = name.rsplit("-", 1)
            conditioned.append(f"{variable}{suffix}-{level}")
        else:
            conditioned.append(f"{name}__{suffix}")
    return conditioned


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256, max_period=10000):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period

    def forward(self, timestep):
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=timestep.device, dtype=torch.float32) / half
        )
        angles = timestep.float()[:, None] * frequencies[None]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return self.mlp(embedding.to(dtype=self.mlp[0].weight.dtype))


class FlowConditionEmbedder(nn.Module):
    def __init__(self, cond_dim, lead_condition=False):
        super().__init__()
        self.t_embed = TimestepEmbedder(cond_dim)
        self.r_embed = TimestepEmbedder(cond_dim)
        self.doy_proj = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.lead_proj = None
        if lead_condition:
            self.lead_proj = nn.Sequential(nn.Linear(1, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
            # zero output at the start, so switching the lead on leaves the pretrained flow unchanged
            nn.init.zeros_(self.lead_proj[-1].weight)
            nn.init.zeros_(self.lead_proj[-1].bias)

    def forward(self, r, t, doy_sin, doy_cos, lead=None):
        dtype = self.doy_proj[0].weight.dtype
        doy = torch.stack([doy_sin, doy_cos], dim=-1).to(dtype=dtype)
        cond = self.r_embed(r) + self.t_embed(t) + self.doy_proj(doy)
        if self.lead_proj is not None:
            # lead in days of the transition's prediction, scaled like the deterministic lead
            step = (lead.to(dtype=dtype) - 1.0) / (calendar_features.DEFAULT_MAX_ROLLOUT_STEPS - 1)
            cond = cond + self.lead_proj(step[:, None])
        return cond


class FlowResidualModel(pl.LightningModule):
    """Daily conditional Improved MeanFlow residual injection."""

    def __init__(self, model_args, data_args):
        super().__init__()
        self.save_hyperparameters()
        self.model_args = model_args
        self.data_args = data_args
        self.training_mode = str(data_args.get("training_mode", "pretrain"))
        if self.training_mode not in {"pretrain", "rollout"}:
            raise ValueError(f"Unknown iMF training mode: {self.training_mode}")

        self.atmo_vars = config.normalize_atmo_vars(data_args.get("atmo_vars"))
        self.surface_vars = list(data_args.get("surface_vars", []))
        self.res_channel_names = config.build_atmospheric_channels(self.atmo_vars) + self.surface_vars
        self.n_res_chans = len(self.res_channel_names)
        input_names = list(self.res_channel_names)
        input_names += _cond_channel_names(self.res_channel_names, "s")
        input_names += _cond_channel_names(self.res_channel_names, "p")

        valid_mask = masks.get_channel_valid_mask(self.res_channel_names)
        if valid_mask is None:
            self.loss_valid_mask = None
        else:
            self.register_buffer("loss_valid_mask", torch.from_numpy(valid_mask), persistent=False)

        dump_dir = Path(data_args.get("dump_dir") or config.ONE_STEP_DUMP_DIR)
        stats_file = data_args.get("stats_file") or dump_dir / "residual_stats.h5"
        _, residual_std = pred_dataset.load_residual_stats(stats_file, self.res_channel_names)
        self.register_buffer(
            "residual_sigma", torch.from_numpy(residual_std).view(1, -1, 1, 1), persistent=True
        )

        self.spatial_noise = str(model_args.get("spatial_noise", "colored"))
        if self.spatial_noise not in {"white", "colored", "nocov", "novarmap"}:
            raise ValueError("spatial_noise must be 'white', 'colored', 'nocov' or 'novarmap'")
        # Daily draws are independent by default; the AR(1) chain instead holds part of the
        # source fixed per member and correlates the rest from day to day, so the large
        # scales accumulate across a rollout. With a white source the chain runs on a flat
        # spectrum, isolating the temporal part. Checkpoints without ar1_cutoff_degree
        # and ar1_rho_degree keep the chain they were trained with (ar1_shared_scale,
        # ar1_taper_degree, ar1_rho_scale).
        self.ar1_noise = bool(model_args.get("ar1_noise", False))
        self.noise_sampler = None
        if self.spatial_noise != "white" or self.ar1_noise:
            # a bare file name is looked up in the dump directory
            noise_stats = dump_dir / (model_args.get("noise_stats_file") or "residual_spectral_stats.h5")
            self.noise_sampler = colored_noise.ColoredNoiseSampler(
                noise_stats,
                ar1_rho_scale=float(model_args.get("ar1_rho_scale", 1.0)),
                ar1_cutoff_degree=float(model_args.get("ar1_cutoff_degree", 0.0)),
                ar1_rho_degree=float(model_args.get("ar1_rho_degree", 0.0)),
                ar1_shared_scale=float(model_args.get("ar1_shared_scale", 1.0)),
                ar1_taper_degree=int(model_args.get("ar1_taper_degree", 0)),
                spectrum=self.spatial_noise,
                ar1_independent_channels=model_args.get("ar1_independent_channels") or (),
            )
            if self.noise_sampler.channel_names != self.res_channel_names:
                raise ValueError("Colored-noise channels do not match flow residual channels")
        # The deterministic model damps the member differences it propagates. The gain
        # restores part of that at the low degrees, p' = p + (gain - 1) P_L (p - mean),
        # which leaves the ensemble mean untouched at the moment it is applied. One is
        # the unmodified model. The surface channels take their own gain. The ramp is the
        # lead (in days) at which the full gain is reached, rising linearly from one at
        # lead zero; zero applies the full gain from the first day.
        self.perturbation_gain = float(model_args.get("perturbation_gain", 1.0))
        self.perturbation_gain_surface = float(model_args.get("perturbation_gain_surface", self.perturbation_gain))
        self.perturbation_gain_ramp = int(model_args.get("perturbation_gain_ramp", 0))
        self.perturbation_gain_degree = int(model_args.get("perturbation_gain_degree", 10))
        self._lowpass = None
        # The cross-member mean R of the flow residual corrects the deterministic bias at
        # short lead and over-corrects at long lead, where it drives the ensemble mean away.
        # r_m <- r_m - (1 - beta) R with beta one up to residual_mean_start, falling linearly
        # to residual_mean_scale at residual_mean_end; the member deviations are untouched.
        # The surface channels take their own scale; one is the unmodified model.
        self.residual_mean_scale = float(model_args.get("residual_mean_scale", 1.0))
        self.residual_mean_scale_surface = float(model_args.get("residual_mean_scale_surface", 1.0))
        self.residual_mean_start = int(model_args.get("residual_mean_start", 14))
        self.residual_mean_end = int(model_args.get("residual_mean_end", 21))

        cond_dim = int(model_args.get("cond_dim", 128))
        self.flow_checkpointing_level = int(model_args.get("checkpointing_level", 0))
        self.model = sfno.AtmoSphericNeuralOperatorNet(
            inp_shape=config.RESOLUTION, out_shape=config.RESOLUTION,
            channel_names=input_names, output_channel_names=self.res_channel_names,
            aux_channel_names=[], scale_factor=model_args["scale_factor"],
            atmo_embed_dim=model_args["atmo_embed_dim"], surf_embed_dim=model_args["surf_embed_dim"],
            aux_embed_dim=0, n_history=0, num_layers=model_args["num_layers"],
            sfno_block_frequency=model_args["sfno_block_frequency"],
            block_pattern=model_args.get("block_pattern"),
            local_radius_factor=model_args.get("local_radius_factor", 2.0),
            grouped_encoder=model_args.get("grouped_encoder", True),
            num_groups=model_args.get("num_groups", 1), use_mlp=model_args.get("use_mlp", True),
            mlp_ratio=model_args.get("mlp_ratio", 2.0), mlp_drop_rate=model_args.get("mlp_drop_rate", 0.0),
            activation_function=model_args.get("activation_function", "gelu"),
            normalization_layer=model_args.get("normalization_layer", "instance_norm"),
            layer_scale=model_args.get("layer_scale", True), pos_drop_rate=model_args.get("pos_drop_rate", 0.0),
            path_drop_rate=model_args.get("path_drop_rate", 0.0), big_skip=False, clamp_water=False,
            bias=model_args.get("bias", False), model_grid_type=model_args["model_grid_type"],
            sht_grid_type=model_args["sht_grid_type"], upsample_sht=model_args.get("upsample_sht", False),
            kernel_shape=tuple(model_args["kernel_shape"]), filter_basis_type=model_args["filter_basis_type"],
            filter_basis_norm_mode=model_args["filter_basis_norm_mode"], max_modes=model_args.get("max_modes"),
            hard_thresholding_fraction=model_args.get("hard_thresholding_fraction", 1.0),
            checkpointing_level=self.flow_checkpointing_level,
            pos_embed=model_args.get("pos_embed", "sphere"), encoder_mlp=model_args.get("encoder_mlp", True),
            cond_dim=cond_dim,
        )
        self.cond_embedder = FlowConditionEmbedder(cond_dim, lead_condition=bool(model_args.get("lead_condition", False)))
        # A single-depth pretraining stage gives the lead embedding nothing to learn but a bias,
        # so it stays at its zero initialization there; the mixed-depth stage (leads 1-4) and
        # the rollout stages, which cover every lead, train it.
        single_depth = len(set(data_args.get("depths", [1]))) == 1
        if self.cond_embedder.lead_proj is not None and self.training_mode == "pretrain" and single_depth:
            self.cond_embedder.lead_proj.requires_grad_(False)
        self.imf_p_mean = float(model_args.get("imf_p_mean", -0.4))
        self.imf_p_std = float(model_args.get("imf_p_std", 1.0))
        self.fm_boundary_probability = float(model_args.get("fm_boundary_probability", 0.5))
        lat_adjusted = model_args.get("loss_lat_adjusted", True)
        self.loss = (
            criterion.AdaptiveMSE(lat_adjusted=lat_adjusted, power=float(model_args.get("imf_weight_power", 0.5)))
            if model_args.get("imf_adaptive_weighting", False)
            else criterion.MSE(lat_adjusted=lat_adjusted)
        )
        self.rollout_crps = criterion.AlmostFairEnsembleCRPS(
            alpha=float(model_args.get("afcrps_alpha", 0.95)), lat_adjusted=True
        )
        # A positive scale fine-tunes the deterministic model jointly with the flow in a rollout
        # stage, at that multiple of the flow's learning rate; zero keeps it frozen. Its weights
        # travel in the rollout checkpoint, so later stages and the evaluation pick them up.
        self.det_lr_scale = float(model_args.get("det_lr_scale", 0.0))
        self.control_model = None
        self.det_model = None
        if self.training_mode == "rollout":
            self.det_model = self._load_deterministic_model(trainable=self.det_lr_scale > 0)

    def _load_deterministic_model(self, trainable=False):
        det_name = config.qualify_model_name(self.model_args["det_model_name"])
        det_version = int(self.model_args["det_version"])
        ckpt_dir = Path("logs") / det_name / f"lightning_logs/version_{det_version}/checkpoints"
        ckpts = sorted(ckpt_dir.glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No deterministic checkpoint found under {ckpt_dir}")
        ckpt = ckpt_dir / "last.ckpt" if (ckpt_dir / "last.ckpt").exists() else ckpts[0]
        det_model = model.VistaCastDeterministic.load_from_checkpoint(ckpt).set_inference_year()
        det_model.eval()
        det_model.requires_grad_(trainable)
        det_model.model.checkpointing_level = int(self.model_args.get("det_checkpointing_level", 0))
        return det_model

    def train(self, mode=True):
        super().train(mode)
        self.model.checkpointing_level = self.flow_checkpointing_level if mode else 0
        if self.det_model is not None:
            self.det_model.eval()
            self.det_model.model.checkpointing_level = (
                int(self.model_args.get("det_checkpointing_level", 0)) if mode else 0
            )
        return self

    def forward(self, residual, batch, r, t):
        model_input = torch.cat([residual, batch["state"], batch["pred"]], dim=1)
        cond = self.cond_embedder(r, t, batch["doy_sin"], batch["doy_cos"], batch.get("depth"))
        return self.model(model_input, cond_emb=cond)

    def _source_noise(self, template, generator=None):
        # independent white draws stay on the grid, so a white run with the AR(1) chain
        # shares its pretraining with the plain white run
        if self.spatial_noise == "white":
            return torch.randn(template.shape, generator=generator, device=template.device, dtype=template.dtype)
        return self.noise_sampler.sample(template.size(0), generator=generator, dtype=template.dtype)

    def _sample_times(self, batch_size, device, dtype):
        times = torch.sigmoid(
            self.imf_p_mean + self.imf_p_std * torch.randn(batch_size, 2, device=device)
        )
        r, t = times.min(dim=1).values, times.max(dim=1).values
        # Stratify the r == t fraction instead of drawing it per sample: same expectation,
        # lower variance, and the boundary split below then sees a fixed shape every step.
        boundary = torch.zeros(batch_size, dtype=torch.bool, device=device)
        n_boundary = round(batch_size * self.fm_boundary_probability)
        boundary[torch.randperm(batch_size, device=device)[:n_boundary]] = True
        r = torch.where(boundary, t, r)
        return r.to(dtype), t.to(dtype)

    def _imf_loss(self, batch):
        target = batch["target"]
        source = self._source_noise(target)
        r, t = self._sample_times(target.size(0), target.device, target.dtype)
        t_field = t.view(-1, 1, 1, 1)
        z = (1.0 - t_field) * target + t_field * source
        velocity = source - target

        # At t == r the (t - r) factor cancels the derivative term outright, so those
        # samples need one plain forward rather than the instantaneous-velocity pass and
        # the tangent-carrying pass. Predictions and targets are gathered in the same
        # order so the two groups stay paired.
        boundary = r == t
        predictions, targets = [], []
        for mask, with_derivative in ((boundary, False), (~boundary, True)):
            if not bool(mask.any()):
                continue
            part = {key: value[mask] for key, value in batch.items()}
            predictions.append(
                self._imf_prediction(z[mask], part, r[mask], t[mask])
                if with_derivative
                else self.forward(z[mask], part, r[mask], t[mask])
            )
            targets.append(velocity[mask])
        return self.loss(
            torch.cat(predictions), torch.cat(targets), valid_mask=self.loss_valid_mask
        )

    def _imf_prediction(self, z, batch, r, t):
        """u + (t - r) du/dt, with the derivative entering only through a stop-gradient."""
        # iMF replaces the conditional velocity by the model's own instantaneous velocity
        # as the tangent along z.
        with torch.no_grad():
            velocity = self.forward(z, batch, t, t)
        # One dual pass yields both u and its total time derivative, so the graph the
        # optimizer backpropagates through is built by the same forward that carries the
        # tangent instead of a third evaluation of the network.
        with forward_ad.dual_level():
            z_dual = forward_ad.make_dual(z, velocity.to(z.dtype))
            r_dual = forward_ad.make_dual(r.clone(), torch.zeros_like(r))
            t_dual = forward_ad.make_dual(t.clone(), torch.ones_like(t))
            u, jvp = forward_ad.unpack_dual(self.forward(z_dual, batch, r_dual, t_dual))
            return u + (t - r).view(-1, 1, 1, 1) * jvp.detach()

    def sample(self, batch, nfe=1, latents=None, seed=None):
        nfe = int(nfe)
        if nfe not in {1, 2, 4}:
            raise ValueError(f"NFE must be 1, 2 or 4, got {nfe}")
        if latents is None:
            generator = None
            if seed is not None:
                generator = torch.Generator(device=batch["pred"].device).manual_seed(int(seed))
            latents = self._source_noise(batch["pred"], generator=generator)
        state = latents
        times = torch.linspace(1.0, 0.0, nfe + 1, device=state.device, dtype=state.dtype)
        for t_value, r_value in zip(times[:-1], times[1:]):
            t = t_value.expand(state.size(0))
            r = r_value.expand(state.size(0))
            state = state + (r_value - t_value) * self.forward(state, batch, r, t)
        if self.loss_valid_mask is not None:
            state = masks.apply_torch_input_mask(state, self.loss_valid_mask)
        return state

    def transition_batch(self, state, pred, timestamps, step_idx):
        doy = calendar_features.dayofyear_features(
            timestamps, step_idx + 1, device=state.device, dtype=state.dtype
        )
        lead = torch.full((state.size(0),), step_idx + 1, device=state.device)
        return {"state": state, "pred": pred, "doy_sin": doy[:, 0], "doy_cos": doy[:, 1], "depth": lead}

    def deterministic_step(self, state, timestamps, step_idx):
        if self.det_model is None:
            raise RuntimeError("Daily transitions require a deterministic model")
        pred = self.det_model(state, timestamps=timestamps, step_idx=step_idx)
        return masks.apply_torch_input_mask(pred, self.loss_valid_mask)

    def control_step(self, state, timestamps, step_idx):
        """One day of the control forecast: the deterministic model as it was trained on its own.

        Joint fine-tuning changes the copy that carries the members, so the original is
        loaded beside it the first time the control is asked for."""
        if self.det_lr_scale <= 0:
            return self.deterministic_step(state, timestamps, step_idx)
        if self.control_model is None:
            self.control_model = self._load_deterministic_model().to(state.device)
        pred = self.control_model(state, timestamps=timestamps, step_idx=step_idx)
        return masks.apply_torch_input_mask(pred, self.loss_valid_mask)

    def perturbation_gain_channels(self, lead=None):
        """Per-channel gain minus one at this lead, shaped to broadcast over the field."""
        n_atmo = len(config.build_atmospheric_channels(self.atmo_vars))
        gain = torch.full((self.n_res_chans,), self.perturbation_gain - 1.0)
        gain[n_atmo:] = self.perturbation_gain_surface - 1.0
        ramp = 1.0
        if lead is not None and self.perturbation_gain_ramp > 0:
            ramp = min(1.0, lead / self.perturbation_gain_ramp)
        return ramp * gain.view(1, -1, 1, 1)

    def inflate_perturbations(self, pred, members, lead=None):
        if self._lowpass is None:
            height, width = pred.shape[-2:]
            self._lowpass = (
                th.RealSHT(height, width, lmax=height, mmax=width // 2 + 1, grid="equiangular").to(pred.device),
                th.InverseRealSHT(height, width, lmax=height, mmax=width // 2 + 1, grid="equiangular").to(pred.device),
            )
        sht, isht = self._lowpass
        deviation = pred.reshape(-1, members, *pred.shape[1:])
        deviation = (deviation - deviation.mean(dim=1, keepdim=True)).reshape(pred.shape)
        with amp.autocast(device_type="cuda", enabled=False):
            coeffs = sht(deviation.float())
            coeffs[:, :, self.perturbation_gain_degree + 1 :] = 0.0
            lowpass = isht(coeffs).to(pred.dtype)
        return pred + self.perturbation_gain_channels(lead).to(pred.device, pred.dtype) * lowpass

    def scale_residual_mean(self, residual, members, lead):
        """Scale the cross-member mean of the residual by beta at this lead."""
        n_atmo = len(config.build_atmospheric_channels(self.atmo_vars))
        scale = torch.full((self.n_res_chans,), self.residual_mean_scale)
        scale[n_atmo:] = self.residual_mean_scale_surface
        ramp = (lead - self.residual_mean_start) / max(self.residual_mean_end - self.residual_mean_start, 1)
        beta = 1.0 - min(1.0, max(0.0, ramp)) * (1.0 - scale)
        grouped = residual.reshape(-1, members, *residual.shape[1:])
        beta = beta.view(1, 1, -1, 1, 1).to(residual.device, residual.dtype)
        grouped = grouped - (1.0 - beta) * grouped.mean(dim=1, keepdim=True)
        return grouped.reshape(residual.shape)

    def daily_flow_transition(self, state, timestamps, step_idx, nfe=1, latents=None, members=None):
        pred = self.deterministic_step(state, timestamps, step_idx)
        if members and (self.perturbation_gain != 1.0 or self.perturbation_gain_surface != 1.0):
            pred = self.inflate_perturbations(pred, members, step_idx + 1)
            pred = masks.apply_torch_input_mask(pred, self.loss_valid_mask)
        batch = self.transition_batch(state, pred, timestamps, step_idx)
        residual = self.residual_sigma * self.sample(batch, nfe=nfe, latents=latents)
        if members and (self.residual_mean_scale != 1.0 or self.residual_mean_scale_surface != 1.0):
            residual = self.scale_residual_mean(residual, members, step_idx + 1)
        state = pred + residual
        return masks.apply_torch_input_mask(state, self.loss_valid_mask)

    def training_step(self, batch, batch_idx):
        if self.training_mode == "rollout":
            return self._rollout_loss(batch)
        loss = self._imf_loss(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        # Rollout checkpoints are scored out of process (eval/score_rollout_checkpoint.py):
        # the long-horizon training step alone fills an 80 GB card.
        loss = self._imf_loss(batch)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def _rollout_afcrps(self, batch):
        timestamps, state0, targets = batch["timestamp"], batch["x"], batch["y"]
        n_members = int(self.model_args.get("rollout_members", 3))
        state = state0.repeat_interleave(n_members, dim=0)
        member_timestamps = timestamps.repeat_interleave(n_members)
        losses, latents, chain = [], None, None
        for step_idx in range(targets.size(1)):
            if self.ar1_noise:
                latents, chain = self.noise_sampler.ar1_field(state.size(0), chain, dtype=state.dtype)
            state = self.daily_flow_transition(
                state, member_timestamps, step_idx, nfe=1, latents=latents, members=n_members
            )
            members = state.reshape(state0.size(0), n_members, *state.shape[1:])
            losses.append(self.rollout_crps(members, targets[:, step_idx], valid_mask=self.loss_valid_mask))
        return torch.stack(losses).mean()

    def _rollout_loss(self, batch):
        targets = batch["y"]
        loss = self._rollout_afcrps(batch)
        self.log_dict(
            {"train_loss": loss, "train_afcrps": loss, "train_horizon": float(targets.size(1))},
            on_step=True, on_epoch=True, prog_bar=True,
        )
        return loss

    def setup(self, stage=None):
        if self.training_mode == "rollout":
            self.train_dataset = dataset.S2SAtmoDatasetWb2(
                years=self.data_args["train_years"], n_step=int(self.data_args["max_rollout_steps"]),
                lead_time=1, atmo_vars=self.det_model.atmo_vars, surface_vars=self.det_model.surface_vars,
                sample_interval_days=self.data_args.get("sample_interval_days", 1),
                sample_offset_days=self.data_args.get("sample_offset_days", 0),
            )
            self.val_dataset = None
            return
        kwargs = {
            "dump_dir": self.data_args.get("dump_dir") or config.ONE_STEP_DUMP_DIR,
            "stats_file": self.data_args.get("stats_file"), "atmo_vars": self.atmo_vars,
            "surface_vars": self.surface_vars, "depths": self.data_args.get("depths", [1]),
        }
        self.train_dataset = pred_dataset.PredResidualDataset(years=self.data_args["train_years"], **kwargs)
        self.val_dataset = pred_dataset.PredResidualDataset(years=self.data_args["val_years"], **kwargs)
        expected_name = config.qualify_model_name(self.model_args["det_model_name"])
        if self.train_dataset.dump.model_name != expected_name:
            raise ValueError(
                f"Flow dump uses {self.train_dataset.dump.model_name}, expected {expected_name}"
            )
        if self.train_dataset.dump.version_num != int(self.model_args["det_version"]):
            raise ValueError(
                f"Flow dump uses version {self.train_dataset.dump.version_num}, "
                f"expected {self.model_args['det_version']}"
            )

    def _loader_kwargs(self):
        workers = int(self.model_args.get("num_workers", 0))
        kwargs = {"num_workers": workers, "pin_memory": True}
        if workers:
            kwargs.update(persistent_workers=True, prefetch_factor=self.model_args.get("prefetch_factor", 2))
        return kwargs

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.data_args["batch_size"], shuffle=True, **self._loader_kwargs())

    def val_dataloader(self):
        if self.val_dataset is None:
            return None
        return DataLoader(self.val_dataset, batch_size=self.data_args["batch_size"], **self._loader_kwargs())

    def configure_optimizers(self):
        learning_rate = float(self.model_args["learning_rate"])
        # Two parts take their own multiple of the learning rate: the lead embedding, which
        # starts from zero in the rollout stages at the rates of a fine-tune, and the
        # deterministic model when it is trained jointly.
        scaled = {"lead": (self.cond_embedder.lead_proj, float(self.model_args.get("lead_lr_scale", 1.0))),
                  "det": (self.det_model, self.det_lr_scale)}
        scaled = {name: ([p for p in module.parameters() if p.requires_grad], scale)
                  for name, (module, scale) in scaled.items() if module is not None}
        own_rate = {id(p) for params, _ in scaled.values() for p in params}
        groups = [{"params": [p for p in self.parameters() if p.requires_grad and id(p) not in own_rate]}]
        groups += [{"params": params, "lr": learning_rate * scale} for params, scale in scaled.values() if params]
        optimizer = torch.optim.AdamW(
            groups, lr=learning_rate,
            betas=tuple(self.model_args.get("betas", (0.9, 0.98))),
            weight_decay=float(self.model_args.get("weight_decay", 0.01)),
        )
        total_steps = int(self.trainer.estimated_stepping_batches)
        warmup_steps = max(1, int(total_steps * float(self.model_args.get("warmup_fraction", 0.1))))
        cosine_steps = max(1, total_steps - warmup_steps)
        min_lr_ratio = float(self.model_args.get("min_lr_ratio", 0.1))

        def lr_factor(step):
            if step < warmup_steps:
                return min_lr_ratio + (1.0 - min_lr_ratio) * step / warmup_steps
            progress = min((step - warmup_steps) / cosine_steps, 1.0)
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
