import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def parallel_options(requested=None, *, num_workers=None, gpu_ids=None, cpu_threads=None):
    options = {"num_workers": 1, "gpu_ids": None, "cpu_threads": 1, **(requested or {})}
    if set(options) - {"num_workers", "gpu_ids", "cpu_threads"}:
        raise ValueError("Unknown parallel option")
    if gpu_ids is not None:
        options["gpu_ids"] = gpu_ids
        options["num_workers"] = len(gpu_ids) if num_workers is None else num_workers
    elif num_workers is not None:
        options["num_workers"] = num_workers
    if cpu_threads is not None:
        options["cpu_threads"] = cpu_threads
    for name in ("num_workers", "cpu_threads"):
        if type(options[name]) is not int or options[name] < 1:
            raise ValueError(f"parallel.{name} must be a positive integer")
    ids = options["gpu_ids"]
    if ids is not None and (not isinstance(ids, list) or len(ids) != options["num_workers"]
                           or any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("gpu_ids must contain one nonnegative visible GPU index per worker")
    return options


def worker_devices(options, default_device=0):
    import torch

    count = torch.cuda.device_count()
    ids = options["gpu_ids"]
    if count == 0:
        if ids is not None:
            raise ValueError("gpu_ids were provided, but no CUDA devices are visible")
        return [None] * options["num_workers"]
    if ids is None:
        ids = [default_device] if options["num_workers"] == 1 else list(range(options["num_workers"]))
    if any(i >= count for i in ids):
        raise ValueError(f"Requested GPUs {ids}, but only {count} are visible. Allocate more GPUs, "
                         "reduce --num-workers, or explicitly share one via --gpu-ids 0 0 (extra VRAM required).")
    if len(set(ids)) != len(ids):
        print("[Convergence] WARNING: workers share GPUs; each loads its own SD/RMBG weights. "
              "This may run out of VRAM and is not guaranteed to be faster.", flush=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = [v.strip() for v in visible.split(",")] if visible else [str(i) for i in range(count)]
    if max(ids) >= len(tokens):
        raise ValueError("CUDA_VISIBLE_DEVICES does not match the visible GPU count")
    return [tokens[i] for i in ids]


def launch_generation(resolved, run_dir, options):
    from .generation import all_complete

    if all_complete(resolved, run_dir):
        print("[Convergence] All chains complete; no workers needed", flush=True)
        return
    for variable in ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS"):
        if int(os.environ.get(variable, "1")) > 1:
            raise ValueError("Launch once with python (one Slurm task), not torchrun/accelerate/DDP; "
                             "this experiment starts its own independent workers")
    if any(m.startswith("rmbg") for m in resolved["methods"]) and resolved["rmbg"]["device"] not in ("auto", "cpu"):
        raise ValueError("Use rmbg.device=auto or cpu; each worker gets its own visible GPU")
    devices = worker_devices(options, resolved["pipeline_config"].get("dev_id", 0))
    run_dir = Path(run_dir).resolve()
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    processes, logs = [], []
    try:
        for rank, device in enumerate(devices):
            env = os.environ.copy()
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                        "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP", "ACCELERATE_USE_CPU"):
                env.pop(key, None)
            env.update(CUDA_VISIBLE_DEVICES="" if device is None else device,
                       ACCELERATE_TORCH_DEVICE="cpu" if device is None else "cuda:0",
                       OMP_NUM_THREADS=str(options["cpu_threads"]), MKL_NUM_THREADS=str(options["cpu_threads"]),
                       TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
            command = [sys.executable, "-B", "-m", "experiments.mask_convergence.parallel",
                       "--run-dir", str(run_dir), "--worker-index", str(rank),
                       "--worker-count", str(len(devices)), "--cpu-threads", str(options["cpu_threads"])]
            log_path = log_dir / f"worker_{rank}.log"
            log = log_path.open("a", encoding="utf-8")
            logs.append(log)
            process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[2], env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            processes.append(process)
            print(f"[Convergence] worker {rank}: GPU={device or 'CPU'} | {log_path}", flush=True)
        pending = set(range(len(processes)))
        while pending:
            for rank in list(pending):
                code = processes[rank].poll()
                if code is None:
                    continue
                if code != 0:
                    raise RuntimeError(f"Generation worker {rank} failed (exit {code}); see {log_dir / f'worker_{rank}.log'}")
                pending.remove(rank)
                print(f"[Convergence] worker {rank} finished", flush=True)
            if pending:
                time.sleep(.25)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
    if not all_complete(resolved, run_dir):
        raise RuntimeError("Workers finished but some chains are incomplete; inspect worker logs")


def worker_main(argv=None):
    parser = argparse.ArgumentParser(description="Internal mask-convergence generation worker")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--worker-count", type=int, required=True)
    parser.add_argument("--cpu-threads", type=int, required=True)
    args = parser.parse_args(argv)
    if args.cpu_threads < 1 or not 0 <= args.worker_index < args.worker_count:
        parser.error("Invalid worker count/index or CPU thread count")
    import torch
    from .config import load_run
    from .generation import generate

    torch.set_num_threads(args.cpu_threads)
    resolved = load_run(args.run_dir)
    if resolved.get("experiment") != "mask_convergence":
        raise ValueError("Not a mask_convergence run")
    # GPU isolation is configured before Python starts, so Accelerate sees cuda:0 only.
    resolved["pipeline_config"]["dev_id"] = 0
    generate(resolved, args.run_dir, worker_index=args.worker_index, worker_count=args.worker_count)


if __name__ == "__main__":
    worker_main()
