"""Materialize a selected compact checkpoint for existing inference entry points."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()

    import torch
    from accelerate import Accelerator
    from .config import pipeline_config
    from .setup import prepare_training_pipeline
    from .training import load_adapter_state

    run_dir = Path(args.run_dir).resolve()
    checkpoint = run_dir / "checkpoints" / f"epoch_{args.epoch:04}"
    if not (checkpoint / "progress.json").is_file():
        raise FileNotFoundError(f"Incomplete or missing checkpoint: {checkpoint}")
    settings = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))["settings"]
    config = pipeline_config(settings, 1)
    accelerator = Accelerator(mixed_precision=config.mixed_precision)
    if accelerator.num_processes != 1:
        raise ValueError("Export is a single-process command")
    pipeline = prepare_training_pipeline(config, accelerator)
    load_adapter_state(pipeline.unet, checkpoint / "adapter.pt")
    output = run_dir / "models_state_dict" / f"model_{args.epoch}.pth"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pth.tmp")
    torch.save({key: value.detach().cpu() for key, value in pipeline.unet.state_dict().items()}, temporary)
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
