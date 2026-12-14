"""Score rollout checkpoints with the objective they were trained on.

The long-horizon training step fills an 80 GB card on its own, so rollout stages do not
validate in process. This scores the saved step checkpoints of one version on held-out
years with the same rollout afCRPS. The model and data are built once and only the weights
change between checkpoints, and every checkpoint sees the same source noise, so the
differences between them are not sampling noise.
"""

import os
import sys
import warnings
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from vistacast import config, dataset, flow_matching

# ----------------------------------------------------------------- options
MODEL_NAME = "vistacast_flow_colored_1.5deg"
MODEL_VERSION = 14
CHECKPOINT_STEP = 0              # 0 scores every step checkpoint in the version
HORIZON = 42
VAL_YEARS = [2020]
SAMPLE_INTERVAL_DAYS = 30
BATCH_SIZE = 1
MAX_BATCHES = 12
SEED = 0
# ---------------------------------------------------------------------------

MODEL_NAME = os.environ.get("MODEL_NAME", MODEL_NAME)
MODEL_VERSION = int(os.environ.get("MODEL_VERSION", MODEL_VERSION))
CHECKPOINT_STEP = int(os.environ.get("CHECKPOINT_STEP", CHECKPOINT_STEP))
HORIZON = int(os.environ.get("HORIZON", HORIZON))
MAX_BATCHES = int(os.environ.get("MAX_BATCHES", MAX_BATCHES))

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")


def main():
    device = config.device
    ckpt_dir = Path("logs") / MODEL_NAME / f"lightning_logs/version_{MODEL_VERSION}/checkpoints"
    checkpoints = sorted(ckpt_dir.glob("*step=*.ckpt"), key=lambda path: int(path.stem.split("step=")[-1]))
    if CHECKPOINT_STEP:
        checkpoints = [path for path in checkpoints if path.stem.endswith(f"step={CHECKPOINT_STEP}")]
    if not checkpoints:
        raise FileNotFoundError(f"No step checkpoint to score under {ckpt_dir}")

    flow = flow_matching.FlowResidualModel.load_from_checkpoint(checkpoints[0]).to(device)
    flow.eval()
    ds = dataset.S2SAtmoDatasetWb2(
        years=VAL_YEARS, n_step=HORIZON, lead_time=1,
        atmo_vars=flow.det_model.atmo_vars, surface_vars=flow.det_model.surface_vars,
        sample_interval_days=SAMPLE_INTERVAL_DAYS,
    )
    indices = list(range(min(MAX_BATCHES * BATCH_SIZE, len(ds))))
    batches = list(DataLoader(Subset(ds, indices), batch_size=BATCH_SIZE, num_workers=4))

    for checkpoint in checkpoints:
        state = torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"]
        flow.load_state_dict(state)
        torch.manual_seed(SEED)
        with torch.inference_mode():
            losses = [
                float(flow._rollout_afcrps({key: value.to(device) for key, value in batch.items()}))
                for batch in tqdm(batches, desc=checkpoint.name)
            ]
        print(f"{checkpoint.name}: rollout afCRPS over {len(losses)} batches = {sum(losses) / len(losses):.5f}")


if __name__ == "__main__":
    main()
