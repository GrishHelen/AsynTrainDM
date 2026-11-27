import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parents[1]
    sys.path[:] = [str(project_root)] + [entry for entry in sys.path
                                       if Path(entry).resolve() not in (script_dir, project_root)]
    __package__ = "experiments.mask_convergence"

from experiments.mask_ablation.storage import read_json, run_lock, write_json
from .config import METHODS, load_run, prepare_run, resolve_experiment
from .parallel import launch_generation, parallel_options


def main(argv=None):
    parser = argparse.ArgumentParser(description="Experiment A: same-noise mask convergence with early stopping")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--stage", choices=("generate", "score", "report", "all"), default="generate",
                        help="Default: generate and report masks; CLIP/Qwen scoring is opt-in")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps-per-pass", type=int, nargs="+")
    parser.add_argument("--max-passes", type=int)
    parser.add_argument("--bootstrap-steps", type=int)
    parser.add_argument("--samples-per-prompt", type=int)
    parser.add_argument("--prompts-per-dataset", type=int, help="0 uses all prompts; pilot default is 4")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-workers", type=int, help="Independent generation processes; not DDP")
    parser.add_argument("--gpu-ids", type=int, nargs="+", help="Visible GPU index per worker; implies worker count")
    parser.add_argument("--cpu-threads", type=int, help="CPU compute threads per worker")
    args = parser.parse_args(argv)
    overrides = {key: getattr(args, key) for key in ("steps_per_pass", "max_passes", "bootstrap_steps",
                 "samples_per_prompt", "prompts_per_dataset", "methods", "datasets", "seed")
                 if getattr(args, key) is not None}
    if args.output_root is not None:
        overrides["output_root"] = str(args.output_root.resolve())
    if args.run_dir is not None and overrides:
        parser.error("Overrides require --config; --run-dir uses frozen settings")
    if args.config is not None:
        resolved, run_dir = resolve_experiment(args.config, overrides)
    else:
        run_dir = args.run_dir.resolve()
        resolved = load_run(run_dir)
    requested_parallel = read_json(args.config).get("parallel", {}) if args.config is not None else {}
    execution = parallel_options(requested_parallel, num_workers=args.num_workers,
                                 gpu_ids=args.gpu_ids, cpu_threads=args.cpu_threads)
    if resolved.get("experiment") != "mask_convergence":
        raise ValueError("This is not a mask_convergence run")
    units = sum(len(d["prompts"]) for d in resolved["datasets"].values()) * resolved["samples_per_prompt"]
    verification = int(resolved["verify_repeat"])
    calls = units * (resolved["bootstrap_steps"] + len(resolved["methods"]) * sum(resolved["steps_per_pass"])
                     * (resolved["max_passes"] + verification))
    print(f"[Convergence] Results: {run_dir}", flush=True)
    print(f"[Convergence] K={resolved['steps_per_pass']} | max fixed-mask passes={resolved['max_passes']} "
          f"| bootstrap={resolved['bootstrap_steps']} | methods={resolved['methods']}", flush=True)
    print(f"[Convergence] Samples={units} | stopping={resolved['stopping']} | "
          f"repeat verification={resolved['verify_repeat']}", flush=True)
    print(f"[Convergence] Generation execution: {execution}", flush=True)
    print(f"[Convergence] Maximum fresh-run UNet calls: {calls}; early stopping reduces this. "
          "RMBG/VAE, reporting and scoring costs are extra.", flush=True)
    if args.dry_run:
        return run_dir
    from .report import score, write_report

    with run_lock(run_dir):
        prepare_run(run_dir, resolved)
        write_json(run_dir / "status.json", {"stage": args.stage, "status": "running", "execution": execution})
        try:
            if args.stage in ("generate", "all"):
                launch_generation(resolved, run_dir, execution)
            if args.stage in ("score", "all"):
                score(resolved, run_dir)
            rows = write_report(resolved, run_dir)
        except BaseException as error:
            write_json(run_dir / "status.json", {"stage": args.stage, "status": "failed", "error": str(error),
                                                "execution": execution})
            raise
        write_json(run_dir / "status.json", {"stage": args.stage, "status": "complete",
                   "execution": execution,
                   "generation_complete": all(r["completed_chains"] == r["expected_chains"] for r in rows)})
    print(f"[Convergence] Open {run_dir / 'index.html'}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
