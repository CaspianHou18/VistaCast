"""Dump the first four deterministic rollout steps of every init date for daily iMF training."""

import json
import os
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.fabric import Fabric
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent.parent))

from vistacast import config, dataset, masks, model
from vistacast.pred_dataset import DUMP_DEPTHS, SCHEMA

# ----------------------------------------------------------------- options
MODEL_NAME = os.environ.get("MODEL_NAME", "vistacast_main_1.5deg")
VERSION_NUM = int(os.environ.get("VERSION_NUM", -1))
YEARS = list(range(1979, 2022))
OUT_DIR = config.ONE_STEP_DUMP_DIR
DEVICES = os.environ.get("DEVICES", "auto")
BATCH_SIZE = 12  # per GPU/rank
NUM_WORKERS = 7
# ---------------------------------------------------------------------------

pl.seed_everything(3407)
warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")


def load_det_model(device):
    if VERSION_NUM < 0:
        raise ValueError("Set VERSION_NUM to a completed no-history deterministic version.")
    ckpt_dir = Path("logs") / MODEL_NAME / f"lightning_logs/version_{VERSION_NUM}/checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint found under {ckpt_dir}")
    ckpt = ckpt_dir / "last.ckpt" if (ckpt_dir / "last.ckpt").exists() else ckpts[0]
    det_model = model.VistaCastDeterministic.load_from_checkpoint(ckpt).to(device).set_inference_year()
    det_model.eval()
    return det_model


def load_state_normalization(det_model, device):
    atmo_mean, atmo_std, surf_mean, surf_std = dataset._load_normalization_arrays(
        Path(config.NORMALIZATION_FILE_DIR), det_model.atmo_vars, det_model.surface_vars
    )
    if surf_mean is not None:
        atmo_mean = np.concatenate([atmo_mean, surf_mean], axis=1)
        atmo_std = np.concatenate([atmo_std, surf_std], axis=1)
    state_mean = torch.from_numpy(atmo_mean).to(device)
    state_std = torch.from_numpy(atmo_std).to(device)
    valid_mask = masks.get_channel_valid_mask(det_model.channel_names)
    if valid_mask is not None:
        valid_mask = torch.from_numpy(valid_mask).to(device)
    return state_mean, state_std, valid_mask


def output_path(timestamp_ns):
    day = pd.Timestamp(int(timestamp_ns))
    return Path(OUT_DIR) / str(day.year) / f"{day.strftime('%Y%m%d')}.h5"


def is_complete(path):
    """A file counts only when it was written by this model version with the current depths,
    so a dump directory reused for a new version or depth set is refreshed rather than kept."""
    if not path.exists():
        return False
    try:
        with h5py.File(path, "r") as f:
            if f.attrs.get("schema") != SCHEMA:
                return False
            if f.attrs.get("model_name") != MODEL_NAME or int(f.attrs.get("version_num", -1)) != VERSION_NUM:
                return False
            if json.loads(f.attrs.get("depths", "[]")) != list(DUMP_DEPTHS):
                return False
            return "preds" in f and f["preds"].shape[0] == len(DUMP_DEPTHS)
    except OSError:
        return False


def write_sample(path, preds, timestamp_ns, channel_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with h5py.File(tmp_path, "w") as f:
        f.attrs["schema"] = SCHEMA
        f.attrs["timestamp"] = int(timestamp_ns)
        f.attrs["channels"] = json.dumps(list(channel_names))
        f.attrs["model_name"] = MODEL_NAME
        f.attrs["version_num"] = VERSION_NUM
        f.attrs["depths"] = json.dumps(list(DUMP_DEPTHS))
        f.create_dataset("preds", data=preds.numpy().astype(np.float16))
    tmp_path.rename(path)


def rollout_conditions(det_model, state, timestamps, valid_mask=None):
    preds = []
    for step_idx in range(len(DUMP_DEPTHS)):
        state = det_model(state, timestamps=timestamps, step_idx=step_idx)
        state = masks.apply_torch_input_mask(state, valid_mask)
        preds.append(state)
    return torch.stack(preds, dim=1).to("cpu", dtype=torch.float16)


def run(fabric=None):
    device = fabric.device if fabric is not None else config.device
    rank = fabric.global_rank if fabric is not None else 0
    world_size = fabric.world_size if fabric is not None else 1

    det_model = load_det_model(device)
    state_mean, state_std, valid_mask = load_state_normalization(det_model, device)
    ds = dataset.S2SAtmoDatasetWb2(
        years=YEARS,
        n_step=len(DUMP_DEPTHS),
        lead_time=1,
        atmo_vars=det_model.atmo_vars,
        surface_vars=det_model.surface_vars,
        is_normalized=False,
    )

    pending = [
        i
        for i, current_idx in enumerate(ds.current_indices)
        if not is_complete(output_path(ds.timestamps[current_idx].astype("datetime64[ns]").astype(np.int64)))
    ]
    if rank == 0:
        print(f"{len(pending)} / {len(ds)} dates left to dump -> {OUT_DIR}")
    loader = DataLoader(
        Subset(ds, pending[rank::world_size]),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
    )

    with torch.inference_mode():
        for batch in tqdm(loader, disable=rank != 0):
            timestamps = batch["timestamp"]
            state = batch["x"].to(device, non_blocking=True)
            state = masks.apply_torch_input_mask((state - state_mean) / state_std, valid_mask)
            preds = rollout_conditions(det_model, state, timestamps, valid_mask)

            for b in range(state.size(0)):
                ts = int(timestamps[b])
                write_sample(
                    output_path(ts),
                    preds[b],
                    ts,
                    det_model.channel_names,
                )

    if fabric is not None:
        fabric.barrier()
    if rank == 0:
        print("Dump complete.")


def main():
    devices = DEVICES if DEVICES == "auto" else int(DEVICES)
    if devices == "auto" or devices > 1:
        fabric = Fabric(accelerator="auto", devices=devices, strategy="auto")
        fabric.launch()
        run(fabric=fabric)
    else:
        run()


if __name__ == "__main__":
    main()
