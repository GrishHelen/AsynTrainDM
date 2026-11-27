import csv

import numpy as np

from .storage import read_scores, write_json


def write_summary(run_dir, resolved):
    rows = []
    for dataset, data in resolved["datasets"].items():
        directory = run_dir / dataset
        if not directory.exists():
            continue
        count = len(data["prompts"]) * resolved["samples_per_prompt"]
        scores = read_scores(directory / "scores.jsonl", resolved, dataset)
        row = {
            "experiment": resolved["experiment"], "dataset": dataset, "sampler": "AsynDM",
            "seed": resolved["seed"], "num_prompts": len(data["prompts"]),
            "samples_per_prompt": resolved["samples_per_prompt"], "num_images": count,
            "scored_images": {metric: len(values) for metric, values in scores.items()},
        }
        for metric, values in scores.items():
            if len(values) == count:
                ordered = np.array([values[index] for index in range(count)], dtype=np.float64)
                per_prompt = ordered.reshape(resolved["samples_per_prompt"], len(data["prompts"])).mean(axis=0)
                row[metric] = float(per_prompt.mean())
                row[f"{metric}_per_prompt"] = per_prompt.tolist()
        row["complete"] = all(metric in row for metric in ("clip", "qwen"))
        write_json(directory / "metrics.json", row)
        rows.append(row)
    write_json(run_dir / "metrics.json", rows)
    columns = ["experiment", "dataset", "sampler", "seed", "num_prompts", "samples_per_prompt",
               "num_images", "clip", "qwen", "complete"]
    temporary = run_dir / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(run_dir / "summary.csv")
    return rows
