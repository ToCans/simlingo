# Run this file from the top directory like "python3 playground/dry_run.py"

import os
import sys
from pathlib import Path

os.environ["HYDRA_FULL_ERROR"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Edit this to point at your checkpoint (same as eval.py)

from dataclasses import fields, is_dataclass

import hydra
import pytorch_lightning as pl
import torch
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
from omegaconf import OmegaConf
from transformers import AutoProcessor, AutoTokenizer

from simlingo_training.config import TrainConfig

project_root = Path.cwd()
CONFIG_PATH = project_root / "model/simlingo/"
MODEL_PATH = CONFIG_PATH / "checkpoints" / "epoch=013.ckpt"


def move_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if hasattr(obj, "_fields"):  # NamedTuple (e.g. DrivingSample)
        return type(obj)(*(move_to_device(x, device) for x in obj))
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            setattr(obj, f.name, move_to_device(getattr(obj, f.name), device))
        return obj
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            setattr(obj, k, move_to_device(v, device))
        return obj
    return obj


@hydra.main(
    config_path=f"{project_root}/simlingo_training/config",
    config_name="config",
    version_base="1.1",
)
def main(cfg: TrainConfig):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_float32_matmul_precision("high")
    pl.seed_everything(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Project root: {project_root}")

    # Load the config the checkpoint was trained with (as in eval.py)
    cfg = OmegaConf.load(Path(CONFIG_PATH) / ".hydra/config_debug.yaml")

    cfg.data_module.base_dataset.data_path = "database/simlingo_v2_2025_01_10"
    cfg.data_module.base_dataset.bucket_path = "database/simlingo_v2_2025_01_10"

    # Only the driving dataset, so we get labels; no augmentation; small batch
    cfg.data_module.qa_dataset = None
    cfg.data_module.insteval_dataset = None
    cfg.data_module.base_dataset.img_augmentation = False
    cfg.data_module.base_dataset.img_shift_augmentation = False
    cfg.data_module.batch_size = 1
    cfg.data_module.num_workers = 2

    print("driving:", cfg.data_module.driving_dataset is not None)
    print("dreamer:", cfg.data_module.dreamer_dataset is not None)

    # Processor / tokenizer
    if "2B" in cfg.model.language_model.variant:
        processor = AutoTokenizer.from_pretrained(
            cfg.model.language_model.variant, trust_remote_code=True, use_fast=False
        )
    else:
        processor = AutoProcessor.from_pretrained(
            cfg.model.language_model.variant, trust_remote_code=True, use_fast=False
        )
    cache_dir = f"pretrained/{cfg.model.vision_model.variant.split('/')[1]}"

    # Data module
    data_module = hydra.utils.instantiate(
        cfg.data_module,
        processor=processor,
        encoder_variant=cfg.model.vision_model.variant,
        llm_variant=cfg.model.language_model.variant,
        predict=False,
        _recursive_=False,
    )
    data_module.setup()

    loader = data_module.train_dataloader()
    if isinstance(loader, (list, tuple)):
        loader = loader[1]
    print(f"Train batches: {len(loader)}")

    batch = next(iter(loader))
    print("Batch type:", type(batch))
    for attr in ("driving_input", "driving_label", "run_id", "qa_templates"):
        if hasattr(batch, attr):
            print(f"  {attr}: type={type(getattr(batch, attr)).__name__}")

    """
    # Used to get the last sample of the dataset (which is a dreamer sample)
    ds = data_module.train_dataset
    sample = ds[len(ds) - 1]
    print(type(ds.datasets[-1]).__name__)  # confirm it's Data_Dreamer
    batch = data_module.dl_collate_fn([sample])
    """

    # Model
    model = hydra.utils.instantiate(
        cfg.model,
        cfg_data_module=cfg.data_module,
        processor=processor,
        cache_dir=cache_dir,
        _recursive_=False,
    )
    state_dict = get_fp32_state_dict_from_zero_checkpoint(MODEL_PATH)
    print("load_state_dict:", model.load_state_dict(state_dict))
    model = model.to(device).eval()

    # Forward pass on one batch
    batch = move_to_device(batch, device)

    with torch.no_grad():
        outputs = model(batch, return_language=False)
    speed_wps, route, language = outputs

    label = batch.driving_label

    print("Input String", batch.driving_input.prompt.language_string)
    print("route pred ", route[0, :20])
    print("route label", label.path[0, :20])
    print("wps pred   ", speed_wps[0, :10])
    print("wps label  ", label.waypoints[0, :10])

    n = route.size(1)
    ade_route = (route - label.path[:, :n]).norm(dim=-1).mean(-1)
    print("route ADE per sample:", ade_route)


if __name__ == "__main__":
    main()
