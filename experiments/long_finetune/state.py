import json
import math
from pathlib import Path


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def shard(items, rank, world_size):
    return list(items)[rank::world_size]


def aggregate_scores(rows, num_prompts, samples_per_prompt):
    expected = num_prompts * samples_per_prompt
    by_index = {}
    for row in rows:
        index, score = row["index"], float(row["score"])
        if index in by_index or not 0 <= index < expected or not math.isfinite(score):
            raise ValueError("Duplicate, out-of-range or non-finite metric score")
        by_index[index] = score
    if set(by_index) != set(range(expected)):
        raise ValueError(f"Expected {expected} scores, received {len(by_index)}")
    scores = [by_index[i] for i in range(expected)]
    per_prompt = [sum(scores[p::num_prompts]) / samples_per_prompt for p in range(num_prompts)]
    return sum(per_prompt) / num_prompts, per_prompt, scores


def latest_checkpoint(run_dir):
    candidates = []
    for path in (Path(run_dir) / "checkpoints").glob("epoch_*"):
        if (path / "progress.json").is_file():
            progress = json.loads((path / "progress.json").read_text(encoding="utf-8"))
            candidates.append((progress["epoch"], path))
    if not candidates:
        raise FileNotFoundError(f"No complete training checkpoint in {run_dir}")
    return max(candidates)[1]


def check_resume_settings(saved, requested, world_size):
    # Epoch count may increase; changing the dataset, RNG or batch contract may not.
    keys = set(requested) - {"epochs", "output_root", "name"}
    previous = dict(saved["settings"])
    previous.setdefault("sample_item_k", previous.get("item_k", .7))
    previous.setdefault("qwen_max_gpu_memory_gib", None)
    previous.setdefault("qwen_max_cpu_memory_gib", 48)
    changed = [key for key in keys if previous.get(key) != requested[key]]
    if saved["world_size"] != world_size:
        changed.append("world_size")
    if changed:
        raise ValueError(f"Resume settings differ: {sorted(changed)}")


def check_run_directory(run_dir, settings, world_size, *, resume=False):
    run_dir = Path(run_dir)
    settings_path = run_dir / "experiment.json"
    if settings_path.exists():
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        check_resume_settings(saved, settings, world_size)
    elif resume:
        raise FileNotFoundError(f"Missing saved experiment settings: {settings_path}")

    if resume:
        latest_checkpoint(run_dir)
        return

    # A failed initialization leaves only these files. Never restart over even
    # an incomplete checkpoint, generated images, metrics or unknown contents.
    startup_files = {".run.lock", "experiment.json", "config.json", "experiment.json.tmp", "config.json.tmp"}
    if run_dir.exists():
        outputs = sorted(path.name for path in run_dir.iterdir()
                         if not path.is_file() or path.name not in startup_files)
        if outputs:
            raise FileExistsError(
                f"{run_dir} contains outputs: {outputs}; use --resume latest if a complete "
                "training checkpoint exists, or a new --name"
            )
