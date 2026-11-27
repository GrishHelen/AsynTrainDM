import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parents[1]
    sys.path[:] = [str(project_root)] + [
        entry for entry in sys.path if Path(entry).resolve() not in (script_dir, project_root)
    ]
    __package__ = "experiments.mask_replay"

from experiments.mask_ablation.storage import run_lock, write_json
from .config import load_run, prepare_run, resolve_experiment, variant_budget


def main(argv=None):
    parser = argparse.ArgumentParser(description="AsynDM with same-noise RMBG and last-attention replay")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--stage", choices=("all", "generate", "score", "report"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--compare-budget", action="store_true", default=None,
                        help="Add dynamic original at (1 + num_replays) * num_steps, with the same initial noise")
    parser.add_argument("--replay-methods", nargs="+", choices=("rmbg", "last_attention"))
    parser.add_argument("--num-steps", type=int, help="Diffusion steps in each first/replay pass")
    parser.add_argument("--num-replays", type=int,
                        help="Repeats after the first pass (default 1); each uses the preceding pass's mask")
    parser.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"))
    parser.add_argument("--mask-type", choices=("mean", "optim"))
    parser.add_argument("--item-k", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples-per-prompt", type=int)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--no-traces", action="store_true", help="Disable intermediate VAE decoding/trace grids")
    args = parser.parse_args(argv)
    overrides = {key: getattr(args, key) for key in
                 ("compare_budget", "replay_methods", "num_replays", "seed", "samples_per_prompt", "datasets")
                 if getattr(args, key) is not None}
    inference = {key: getattr(args, key) for key in ("num_steps", "mixed_precision", "item_k")
                 if getattr(args, key) is not None}
    if args.mask_type is not None:
        inference["attn_mask_threshold_type"] = args.mask_type
    if inference:
        overrides["inference"] = inference
    if args.output_root is not None:
        overrides["output_root"] = str(args.output_root.resolve())
    if args.no_traces:
        overrides["visualization"] = {"enabled": False}
    if args.run_dir is not None and overrides:
        parser.error("Overrides require --config; --run-dir resumes the frozen experiment unchanged")
    if args.config is not None:
        resolved, run_dir = resolve_experiment(args.config, overrides)
    else:
        run_dir = args.run_dir.resolve()
        resolved = load_run(run_dir)
    print(f"[Replay] Results: {run_dir}", flush=True)
    print(f"[Replay] Checkpoint: {resolved['checkpoint'] or 'base'} | datasets: {', '.join(resolved['datasets'])} "
          f"| samples per prompt: {resolved['samples_per_prompt']} | item_k: {resolved['pipeline_config']['sample']['item_k']}", flush=True)
    print(f"[Replay] Attention masks: {resolved['pipeline_config']['sample'].get('attn_mask_threshold_type', 'mean')}", flush=True)
    print(f"[Replay] Replays per chain: {resolved.get('num_replays', 1)} "
          f"| total passes: {resolved.get('num_replays', 1) + 1}", flush=True)
    for variant in resolved["variants"]:
        budget = variant_budget(resolved, variant)
        print(f"[Replay] {variant}: {budget['passes']} x {budget['pass_steps']} steps"
              f" = {budget['total_unet_calls']} CFG-batched UNet calls"
              + (f" + {budget['segmentation_calls']} RMBG calls" if budget["includes_segmentation"] else ""), flush=True)
    calls = sum(variant_budget(resolved, variant)["pass_steps"] for variant in resolved["variants"])
    print(f"[Replay] Entire run per prompt/sample: {calls} UNet calls (shared first pass)", flush=True)
    if "budget_steps" in resolved:
        print("[Replay] Equal UNet-call budget, not equal wall time. Initial noise is paired per image; "
              "stepwise noise is not time-aligned between different step grids.", flush=True)
    if args.dry_run:
        print(json.dumps({key: resolved[key] for key in ("variants", "rmbg", "visualization")}, indent=2))
        return run_dir
    from .generation import generate
    from .report import score, write_report

    with run_lock(run_dir):
        prepare_run(run_dir, resolved)
        write_json(run_dir / "status.json", {"stage": args.stage, "status": "running"})
        try:
            if args.stage in ("all", "generate"):
                generate(resolved, run_dir)
                write_report(resolved, run_dir)
            if args.stage in ("all", "score"):
                score(resolved, run_dir)
            rows = write_report(resolved, run_dir)
        except BaseException as error:
            write_json(run_dir / "status.json", {"stage": args.stage, "status": "failed", "error": str(error)})
            raise
        write_json(run_dir / "status.json", {"stage": args.stage, "status": "complete",
                                             "metrics_complete": bool(rows) and all(row["complete"] for row in rows)})
    for row in rows:
        print(f"[Replay] {row['experiment']} | {row['dataset']} | CLIP={row.get('clip')} | Qwen={row.get('qwen')}"
              f" | UNet calls={row['total_unet_calls']} | seconds={row.get('mean_generation_seconds')}", flush=True)
    print(f"[Replay] Open {run_dir / 'index.html'}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
