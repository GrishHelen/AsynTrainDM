import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

from metrics.gen_images import get_dataset_prompts

from .config import compact_config, digest, load_prompt_sets


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def run_lock(run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".run.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process is using this run (or file locking is unavailable): {run_dir}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def prepare_run(run_dir, resolved):
    run_dir = Path(run_dir)
    path = run_dir / "resolved_config.json"
    saved = compact_config(resolved)
    if path.exists():
        if compact_config(read_json(path)) != saved:
            raise ValueError(
                f"Different settings already exist in {run_dir}. Choose another output_root "
                "for a new experiment, or use --run-dir to resume the saved settings."
            )
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(path, saved)


def load_run(run_dir, *, load_items=True):
    run_dir = Path(run_dir)
    saved = read_json(run_dir / "resolved_config.json")
    identity = {key: value for key, value in saved.items() if key != "signature"}
    if digest(identity) != saved["signature"]:
        raise ValueError("The saved resolved_config.json was modified; create a new experiment")
    resolved = compact_config(saved)
    if isinstance(saved["datasets"], dict):
        resolved["datasets"] = saved["datasets"]
    elif load_items:
        resolved["datasets"] = load_prompt_sets(saved["datasets"])
    else:
        # Score/report must use the prompts that actually produced the saved images.
        resolved["datasets"] = {}
        for name in saved["datasets"]:
            manifest = run_dir / name / "generation.json"
            prompts = read_json(manifest)["prompts"] if manifest.exists() else get_dataset_prompts(name)
            resolved["datasets"][name] = {"prompts": prompts}
    return resolved


def generation_complete(directory, resolved, dataset):
    directory = Path(directory)
    manifest = directory / "generation.json"
    if not manifest.exists():
        return False
    try:
        info = read_json(manifest)
    except json.JSONDecodeError:
        return False
    if not info.get("complete"):
        return False
    if "run_signature" not in info:
        return False
    if info["run_signature"] != resolved["signature"]:
        raise ValueError(f"Images belong to a different experiment in {directory}")
    expected = {
        "prompts": resolved["datasets"][dataset]["prompts"],
        "samples_per_prompt": resolved["samples_per_prompt"], "seed": resolved["seed"],
        "order": "round_major", "samplers": ["AsynDM"],
    }
    if resolved.get("schema_version") == 3:
        # Completed runs from the retired batch-first protocol remain scoreable.
        expected.update({"inference_batch_size": resolved["pipeline_config"]["sample"]["batch_size"],
                         "selected_batch_index": 0, "rng_mode": "per_prompt_continuous_v1"})
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Generation metadata disagrees with the experiment in {directory}")
    count = len(expected["prompts"]) * expected["samples_per_prompt"]
    return all((directory / f"{index:05}_AsynDM.png").is_file() for index in range(count))


def read_scores(path, resolved, dataset):
    path = Path(path)
    scores = {"clip": {}, "qwen": {}}
    if not path.exists():
        return scores
    prompts = resolved["datasets"][dataset]["prompts"]
    count = len(prompts) * resolved["samples_per_prompt"]
    # A killed process may leave only the final JSONL line truncated.
    valid_end = 0
    with path.open("rb") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            index = row["image_index"]
            if row.get("run_signature") != resolved["signature"] or row.get("dataset") != dataset:
                raise ValueError(f"Scores belong to a different experiment: {path}")
            if row["metric"] not in scores or not isinstance(index, int) or not 0 <= index < count:
                raise ValueError(f"Invalid score index or metric in {path}")
            if (row["prompt_index"] != index % len(prompts) or row["sample_index"] != index // len(prompts)
                    or not math.isfinite(row["score"])):
                raise ValueError(f"Invalid score or prompt mapping in {path}")
            metric_scores = scores[row["metric"]]
            if index in metric_scores and metric_scores[index] != row["score"]:
                raise ValueError(f"Conflicting duplicate score in {path}")
            metric_scores[index] = row["score"]
            valid_end = stream.tell()
    if path.stat().st_size != valid_end:
        with path.open("r+b") as stream:
            stream.truncate(valid_end)
    return scores


def append_scores(path, resolved, dataset, metric, indices, values):
    prompts = resolved["datasets"][dataset]["prompts"]
    rows = []
    if len(indices) != len(values):
        raise ValueError("Expected one metric score per image")
    for index, value in zip(indices, values):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Metric evaluator returned a non-finite score")
        rows.append({
            "run_signature": resolved["signature"], "dataset": dataset, "metric": metric,
            "image_index": index, "prompt_index": index % len(prompts),
            "sample_index": index // len(prompts), "image": f"{index:05}_AsynDM.png",
            "score": value,
        })
    with Path(path).open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
