import math
from datetime import date, timedelta

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import lightning.pytorch as pl

from vistacast import calendar_features, dataset, config, criterion, sfno, masks


_LEAD_WEIGHT_DAYS = (7, 14)
_LEAD_WEIGHT_RANGE = (1.0, 2.0)
_TRAIN_MONTH_WEIGHT_RANGE = (0.9, 1.1)
# The first 42 days of the training record were once the window the history encoder
# needed; the no-history runs kept skipping them, so reruns do too.
_TRAIN_START_OFFSET_DAYS = 42


class VistaCastDeterministic(pl.LightningModule):
    def __init__(self, model_args, data_args):
        super().__init__()
        self.save_hyperparameters()

        self.model_args = model_args
        self.data_args = data_args

        self.atmo_vars = config.normalize_atmo_vars(self.data_args.get("atmo_vars"))
        self.atmo_channel_names = config.build_atmospheric_channels(self.atmo_vars)
        self.surface_vars = list(self.data_args.get("surface_vars", []))
        self.aux_channel_names = list(self.model_args.get("aux_channel_names", []))
        self.use_forecast_condition = bool(
            self.model_args.get("forecast_condition", True)
        )
        self.use_year_condition = bool(self.model_args.get("year_condition", False))
        self.inference_year = None    # set by set_inference_year; training and validation keep the true year

        self.lead_time = int(self.data_args.get("lead_time", 1))
        train_years = self.data_args["train_years"]
        self.train_year_range = (min(train_years), max(train_years))
        self.max_rollout_steps = int(
            self.model_args.get("max_rollout_steps", config.N_STEPS - 1)
        )

        self._validate_configuration()

        self.channel_names = self.atmo_channel_names + self.surface_vars
        self.out_chans_total = len(self.channel_names)
        loss_valid_mask = masks.get_channel_valid_mask(self.channel_names)
        if loss_valid_mask is None:
            self.loss_valid_mask = None
        else:
            self.register_buffer(
                "loss_valid_mask",
                torch.from_numpy(loss_valid_mask),
                persistent=False,
            )

        self.inp_shape = config.RESOLUTION
        self.out_shape = config.RESOLUTION

        self.model = sfno.AtmoSphericNeuralOperatorNet(
            inp_shape=self.inp_shape,
            out_shape=self.out_shape,
            channel_names=self.channel_names,
            aux_channel_names=self.aux_channel_names,
            scale_factor=self.model_args["scale_factor"],
            atmo_embed_dim=self.model_args["atmo_embed_dim"],
            surf_embed_dim=self.model_args["surf_embed_dim"],
            aux_embed_dim=self.model_args["aux_embed_dim"],
            n_history=self.model_args["n_history"],
            num_layers=self.model_args["num_layers"],
            sfno_block_frequency=self.model_args["sfno_block_frequency"],
            block_pattern=self.model_args.get("block_pattern"),
            local_radius_factor=self.model_args.get("local_radius_factor", 2.0),
            grouped_encoder=self.model_args.get("grouped_encoder", True),
            static_fields=self.model_args.get("static_fields", []),
            orography_normalization=self.model_args.get("orography_normalization", "standard"),
            num_groups=self.model_args["num_groups"],
            use_mlp=self.model_args["use_mlp"],
            mlp_ratio=self.model_args["mlp_ratio"],
            mlp_drop_rate=self.model_args["mlp_drop_rate"],
            activation_function=self.model_args["activation_function"],
            normalization_layer=self.model_args["normalization_layer"],
            layer_scale=self.model_args["layer_scale"],
            pos_drop_rate=self.model_args["pos_drop_rate"],
            path_drop_rate=self.model_args["path_drop_rate"],
            big_skip=self.model_args["big_skip"],
            clamp_water=self.model_args["clamp_water"],
            bias=self.model_args["bias"],
            model_grid_type=self.model_args["model_grid_type"],
            sht_grid_type=self.model_args["sht_grid_type"],
            upsample_sht=self.model_args["upsample_sht"],
            kernel_shape=tuple(self.model_args["kernel_shape"]),
            filter_basis_type=self.model_args["filter_basis_type"],
            filter_basis_norm_mode=self.model_args["filter_basis_norm_mode"],
            max_modes=self.model_args["max_modes"],
            hard_thresholding_fraction=self.model_args["hard_thresholding_fraction"],
            checkpointing_level=self.model_args["checkpointing_level"],
            pos_embed=self.model_args.get("pos_embed", False),
            encoder_mlp=self.model_args["encoder_mlp"],
            freeze_encoder=self.model_args["freeze_encoder"],
            freeze_processor=self.model_args["freeze_processor"],
            cond_dim=3 + int(self.use_year_condition),
        )

        if self.model_args.get("freeze_backbone", False):
            for parameter in self.model.parameters():
                parameter.requires_grad = False

        self.loss = self.init_loss_fn()

    def _validate_configuration(self):
        aux_channel_names = list(self.model_args.get("aux_channel_names", []))
        aux_embed_dim = int(self.model_args.get("aux_embed_dim", 0))
        calendar_features.validate_aux_channel_names(aux_channel_names)
        if aux_channel_names and aux_embed_dim <= 0:
            raise ValueError("aux_embed_dim must be > 0 when aux_channel_names are configured.")
        surf_embed_dim = int(self.model_args.get("surf_embed_dim", 0))
        if self.surface_vars and surf_embed_dim <= 0:
            raise ValueError("surf_embed_dim must be > 0 when surface_vars are configured.")
        if not self.surface_vars and surf_embed_dim != 0:
            raise ValueError("surf_embed_dim must be 0 when surface_vars is empty.")

    def init_loss_fn(self):
        loss_name = self.model_args.get("loss_func", "MSE")
        if loss_name == "MSE":
            return criterion.MSE(lat_adjusted=self.model_args.get("loss_lat_adjusted"))
        if loss_name == "AMSE":
            if self.loss_valid_mask is not None:
                raise ValueError("AMSE does not support land/sea-masked surface target channels.")
            return criterion.SpectralAMSELoss(
                img_shape=self.out_shape,
                crop_shape=self.out_shape,
                crop_offset=(0, 0),
                channel_names=self.channel_names,
                grid_type=self.model_args["sht_grid_type"],
                spatial_distributed=False,
            )
        raise ValueError(f"Unknown loss_func '{loss_name}'")

    def _append_aux_channels(self, x, timestamps=None, step_idx: int = 0):
        if not self.aux_channel_names:
            return x
        if timestamps is None:
            raise ValueError("timestamps are required when dynamic auxiliary channels are enabled.")
        return calendar_features.append_aux_channels(
            x,
            self.aux_channel_names,
            timestamps,
            step_idx=step_idx,
            max_rollout_steps=self.max_rollout_steps,
            doy_offset_days=self.lead_time + step_idx,
        )

    def set_inference_year(self, year=calendar_features.INFERENCE_YEAR):
        """Fix the year feature of valid dates after `year` at `year` for inference outside
        the training years."""
        self.inference_year = year
        return self

    def _forecast_context(self, timestamps, step_idx: int, batch_size: int, device, dtype):
        """FiLM context of DOY sin/cos, normalized lead and optionally the year feature,
        plus the no-leap day of year of the valid date for the TOA shortwave input."""
        if timestamps is None:
            raise ValueError("timestamps are required for forecast conditioning.")
        valid_doy, year = calendar_features.valid_date_features(
            timestamps, self.lead_time + step_idx, device=device, dtype=dtype, max_year=self.inference_year
        )
        if valid_doy.size(0) != batch_size:
            raise ValueError(f"Expected {batch_size} timestamps, got {valid_doy.size(0)}")
        phase = 2.0 * math.pi * valid_doy / 365.0
        denominator = float(max(self.max_rollout_steps - 1, 1))
        step = torch.full_like(phase, float(step_idx) / denominator)
        columns = [torch.sin(phase), torch.cos(phase), step]
        if self.use_year_condition:
            columns.append(year)
        context = torch.stack(columns, dim=1).to(dtype=dtype)
        if not self.use_forecast_condition:
            context = torch.zeros_like(context)
        return context, valid_doy

    def forward(self, x, timestamps=None, step_idx: int = 0):
        model_input = self._append_aux_channels(x, timestamps, step_idx=step_idx)
        forecast_context, valid_doy = self._forecast_context(
            timestamps,
            step_idx=step_idx,
            batch_size=model_input.size(0),
            device=model_input.device,
            dtype=model_input.dtype,
        )
        preds = self.model(model_input, cond_emb=forecast_context, doy=valid_doy)
        return preds[:, : self.out_chans_total]

    def _compute_loss(self, preds, targets, per_sample=False):
        if isinstance(self.loss, criterion.SpectralAMSELoss):
            losses = self.loss(preds, targets)
        elif isinstance(self.loss, criterion.MSE):
            reduce_dims = tuple(range(1, preds.ndim)) if per_sample else None
            losses = self.loss(
                preds,
                targets,
                valid_mask=self.loss_valid_mask,
                reduce_dims=reduce_dims,
            )
        else:
            losses = self.loss(preds, targets, valid_mask=self.loss_valid_mask)

        if per_sample and losses.ndim > 1:
            losses = losses.flatten(1).mean(dim=1)
        return losses

    def _apply_state_valid_mask(self, state):
        if self.loss_valid_mask is None:
            return state
        return masks.apply_torch_input_mask(state, self.loss_valid_mask)

    def _shared_deterministic_step(self, batch, stage):
        timestamps, x, y = batch

        n_steps = y.size(1)
        month_weights = None
        if stage == "train":
            month_weights = calendar_features.linear_month_weights(
                timestamps,
                *self.train_year_range,
                weight_range=_TRAIN_MONTH_WEIGHT_RANGE,
                device=x.device,
            )

        loss = x.new_tensor(0.0)
        total_step_weight = 0.0
        lead_span = _LEAD_WEIGHT_DAYS[1] - _LEAD_WEIGHT_DAYS[0]
        next_input = x
        for step_idx in range(n_steps):
            preds = self.forward(next_input, timestamps=timestamps, step_idx=step_idx)
            targets = y[:, step_idx, : self.out_chans_total]
            step_loss = self._compute_loss(preds, targets, per_sample=True)
            if month_weights is not None:
                step_loss = step_loss * month_weights

            lead_day = self.lead_time + step_idx
            lead_progress = (
                min(max(lead_day - _LEAD_WEIGHT_DAYS[0], 0), lead_span) / lead_span
            )
            step_weight = _LEAD_WEIGHT_RANGE[0] + lead_progress * (
                _LEAD_WEIGHT_RANGE[1] - _LEAD_WEIGHT_RANGE[0]
            )
            loss = loss + step_weight * step_loss.mean()
            total_step_weight += step_weight

            next_input = self._apply_state_valid_mask(preds)

        loss = loss / total_step_weight
        self.log(f"{stage}_loss", loss, on_step=(stage == "train"), on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_deterministic_step(batch, stage="train")

    def validation_step(self, batch, batch_idx):
        return self._shared_deterministic_step(batch, stage="val")

    def configure_optimizers(self):
        learning_rate = float(self.model_args["learning_rate"])
        t_max = int(self.model_args["t_max"])

        optimizer = torch.optim.AdamW(self.parameters(), lr=learning_rate, betas=(0.9, 0.95))

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": CosineAnnealingLR(optimizer, T_max=t_max, eta_min=learning_rate / 10.0),
                # Fixed-step stages end within one epoch, so their learning rate stays constant.
                "interval": "epoch",
            },
        }

    def setup(self, stage=None):
        train_years = self.data_args["train_years"]
        val_years = self.data_args["val_years"]
        split_gap = timedelta(days=config.SPLIT_CONTEXT_DAYS)
        train_last_target = date(max(train_years), 12, 31) - split_gap
        val_last_target = date(max(val_years), 12, 31) - split_gap

        dataset_kwargs = {
            "n_step": self.data_args["n_step"],
            "lead_time": self.data_args["lead_time"],
            "surface_vars": self.surface_vars,
            "atmo_vars": self.atmo_vars,
        }
        self.train_dataset = dataset.S2SObsDatasetWb2(
            years=train_years,
            first_init_date=date(min(train_years), 1, 1) + timedelta(days=_TRAIN_START_OFFSET_DAYS),
            last_target_date=train_last_target,
            **dataset_kwargs,
        )
        self.val_dataset = dataset.S2SObsDatasetWb2(
            years=val_years,
            first_init_date=date(min(val_years), 1, 1),
            last_target_date=val_last_target,
            **dataset_kwargs,
        )

    def _dataloader_kwargs(self, num_workers):
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": True,
        }

        if num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = self.model_args.get("prefetch_factor", 2)

        return kwargs

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.data_args["batch_size"],
            shuffle=True,
            **self._dataloader_kwargs(self.model_args.get("num_workers", 0)),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.data_args["batch_size"],
            **self._dataloader_kwargs(
                self.model_args.get("val_num_workers", self.model_args.get("num_workers", 0))
            ),
        )
