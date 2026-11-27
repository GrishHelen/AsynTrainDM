import csv
import html

from PIL import Image

from experiments.mask_ablation.report import write_summary
from experiments.mask_ablation.run import make_evaluator
from experiments.mask_ablation.storage import append_scores, generation_complete, read_json, read_scores, write_json

from .config import variant_budget, variant_config
from .generation import comparison_path, release_memory, sample_directory


def write_report(resolved, run_dir):
    rows = []
    mask_type = resolved["pipeline_config"]["sample"].get("attn_mask_threshold_type", "mean")
    for variant in resolved["variants"]:
        directory = run_dir / variant
        directory.mkdir(parents=True, exist_ok=True)
        rows.extend(write_summary(directory, variant_config(resolved, variant)))
    timings = {}
    for dataset, data in resolved["datasets"].items():
        timings[dataset] = []
        for index in range(len(data["prompts"]) * resolved["samples_per_prompt"]):
            path = sample_directory(run_dir, dataset, index) / "sample.json"
            if path.exists():
                sample = read_json(path)
                if sample.get("complete") and sample.get("run_signature") == resolved["signature"]:
                    timings[dataset].append(sample.get("generation_seconds", {}))
    for row in rows:
        row["attention_mask_type"] = mask_type
        row.update(variant_budget(resolved, row["experiment"]))
        seconds = [t[row["experiment"]] for t in timings[row["dataset"]] if row["experiment"] in t]
        row["timed_images"] = len(seconds)
        row["mean_generation_seconds"] = sum(seconds) / len(seconds) if seconds else None
    write_json(run_dir / "metrics.json", rows)
    columns = ("experiment", "attention_mask_type", "dataset", "seed", "num_prompts", "samples_per_prompt",
               "num_images", "pass_steps", "passes", "replay_index", "mask_source_variant",
               "total_unet_calls", "includes_segmentation", "segmentation_calls",
               "mean_generation_seconds", "timed_images", "clip", "qwen", "complete")
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    page = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Mask replay</title>',
            '<style>body{font:14px sans-serif;margin:24px;color:#222;background:#fff}'
            'table{border-collapse:collapse;margin-bottom:24px;display:block;max-width:100%;overflow-x:auto}'
            'td,th{border:1px solid #ccc;padding:8px;vertical-align:top}'
            'img{width:192px;height:192px;object-fit:contain}p{max-width:900px;overflow-wrap:anywhere}'
            'a{color:#176b8c}h2{font-size:20px}</style>',
            f'<h1>Mask replay | {html.escape(mask_type)}</h1><table><tr>']
    page.extend(f'<th>{key}</th>' for key in columns)
    page.append('</tr>')
    for row in rows:
        page.append('<tr>' + ''.join(f'<td>{html.escape(str(row.get(key, "")))}</td>' for key in columns) + '</tr>')
    page.append('</table>')
    page.append('<p>UNet calls count one CFG-batched forward per denoising step. Each replay includes all preceding passes. '
                'Equal UNet calls do not mean equal latency: RMBG and extra VAE decoding cost more. '
                'Seconds include sampler/decode/image saving and RMBG where used, not model loading, '
                'prompt encoding, diagnostic grid saving or scoring; warmup and enabled traces can affect them.</p>')
    if "budget_steps" in resolved:
        page.append(f'<p>Equal-budget comparison: the FINAL replay of each chain '
                    f'(replay {resolved.get("num_replays", 1)}) vs original_budget '
                    f'({resolved["budget_steps"]} steps). Earlier passes have smaller budgets. '
                    'Initial noise is identical per image, '
                    'but stochastic step noise is not time-aligned across different step grids.</p>')
    page.append('<p>Each chain takes its mask from the immediately preceding image/attention prediction. '
                'Every pass restarts from the original noise, not from the preceding image latent. '
                'Comparison overlays use the source image of each replay mask.</p>')
    for dataset, data in resolved["datasets"].items():
        page.append(f'<h2>{html.escape(dataset)}</h2>')
        for index in range(len(data["prompts"]) * resolved["samples_per_prompt"]):
            directory = sample_directory(run_dir, dataset, index)
            if not (directory / "sample.json").exists():
                continue
            relative = directory.relative_to(run_dir).as_posix()
            comparison = comparison_path(run_dir, dataset, index, existing=True).relative_to(run_dir).as_posix()
            prompt = data["prompts"][index % len(data["prompts"])]
            page.append(f'<p><b>{index:05} | round {index // len(data["prompts"]) + 1}</b><br>{html.escape(prompt)}</p>')
            page.append(f'<p><a href="{comparison}">Comparison and masks</a> | '
                        f'<a href="{relative}/sample.json">Sample metadata</a></p><table><tr>')
            for variant in resolved["variants"]:
                image = f'{variant}/{dataset}/{index:05}_AsynDM.png'
                page.append(f'<td>{variant}<br><a href="{image}"><img loading="lazy" src="{image}" alt="{variant}"></a>')
                if resolved["visualization"]["enabled"]:
                    page.append(f'<br><a href="{relative}/{variant}_trace.png">Attention and denoising trace</a>')
                page.append('</td>')
            page.append('</tr></table>')
    page.append('</html>')
    (run_dir / "index.html").write_text('\n'.join(page), encoding="utf-8")
    return rows


def score(resolved, run_dir):
    for variant in resolved["variants"]:
        for dataset in resolved["datasets"]:
            if not generation_complete(run_dir / variant / dataset, variant_config(resolved, variant), dataset):
                raise ValueError(f"Generate complete images before scoring: {variant}/{dataset}")
    for metric in ("clip", "qwen"):
        evaluator = None
        try:
            for variant in resolved["variants"]:
                selected = variant_config(resolved, variant)
                for dataset, data in resolved["datasets"].items():
                    directory = run_dir / variant / dataset
                    path = directory / "scores.jsonl"
                    done = read_scores(path, selected, dataset)[metric]
                    count = len(data["prompts"]) * resolved["samples_per_prompt"]
                    pending = [i for i in range(count) if i not in done]
                    if pending and evaluator is None:
                        evaluator = make_evaluator(metric, resolved)
                    batch_size = getattr(evaluator, "batch_size", 1)
                    for start in range(0, len(pending), batch_size):
                        indices = pending[start:start + batch_size]
                        images = []
                        try:
                            for index in indices:
                                with Image.open(directory / f"{index:05}_AsynDM.png") as image:
                                    images.append(image.convert("RGB"))
                            prompts = [data["prompts"][index % len(data["prompts"])] for index in indices]
                            values = evaluator.evaluate_scores(images, prompts)
                            append_scores(path, selected, dataset, metric, indices, values)
                        finally:
                            for image in images:
                                image.close()
                    rows = write_summary(run_dir / variant, selected)
                    row = next(row for row in rows if row["dataset"] == dataset)
                    print(f"[Replay] {variant} | {dataset} | {metric.upper()}={row[metric]:.6f}", flush=True)
        finally:
            del evaluator
            release_memory()
