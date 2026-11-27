# Spatially-Adaptive Noise Scheduling for Diffusion Models / Пространственно-адаптивное расписание зашумления для диффузионных моделей
## Гришина Елена, ВКР

### Baseline
[AsynDM](https://github.com/hu-zijing/AsynDM.git)

### Fine-tuning

See `diploma_text.pdf` for method and resuls

### Optim Masks At Inference

`optim` means `resize+robust_threshold+hysteresis+local_filter`: 16x16 attention
resized to 64x64 before thresholding, without multiscale, opening or closing.
The existing `mean` and `robust` modes remain unchanged.

Set `config.sample.attn_mask_threshold_type = "optim"`, use
`--sample_attn_mask_threshold_type optim` with `asyn_sample.py`.

Metric images are saved under `animal_optim` (with `, k=...` if an explicit common
schedule coefficient is set), separately from mean and robust results. Static
attention-mask inference also supports optim. This does not change training defaults.

For same-noise two-pass experiments, see [Mask Replay](experiments/mask_replay/README.md)
and its `base_optim.json` / `bg_optim.json` configs.

### Reproducing Legacy Metric Samples

`metrics/gen_images.py` defaults to `--rng_mode legacy`: each prompt resets the
generator to the same seed, reproducing the historical single-sample RNG policy.
To use it, run:

```bash
python metrics/gen_images.py --config_path /path/to/config.json --dataset animal \
  --finetuned_model /path/to/model_5.pth --attn_mask_threshold_type mean \
  --samples_per_prompt 1
```

The output is the usual `animal/` directory; robust/optim and explicit `k`
suffixes are preserved. Both modes overwrite matching image files and
`generation.json` in that directory, including when switching RNG policies.
Pass this directory to `metrics/compute_metrics.py --img_folder` to recompute
metrics after generation completes. The manifest records the RNG policy, mask
mode, object markup and sampling settings. Metric generation during fine-tuning
also defaults to legacy. To use a continuous random stream across prompts and
repeat rounds instead, explicitly pass `--rng_mode stream`.

For multiple legacy rounds, round `r` resets every prompt to `seed + r`
(zero-based), avoiding repeated copies of the same image. Only the first round
reproduces the historical single-sample policy. Matching historical pixels or
scores also requires the same checkpoint, tokenizer/object mapping, sampler,
precision, software and evaluator. A better result on one noise realization
does not establish better expected quality; compare models on matched noise
and multiple seeds.

### Fine-tuning Validation Images

Validation folders use the sampling mask mode (`--sample_attn_mask_threshold_type`),
not the training mask mode. Mean has no suffix; robust and optim add `_robust`
and `_optim`. For example, metric images are saved to
`../results/<experiment>/eval_images/epoch_1/animal_optim/`.

Metric generation is controlled by `--metrics_epoch` and `--metrics_datasets`.
With `--metrics_epoch 0`, these dataset folders are not generated.
Ordinary previews controlled by `--eval_epoch` are saved separately to
`eval_images/epoch_1/previews/<dataset>[_robust|_optim]/` so their image indexing
cannot collide with metric samples. The preview dataset name is the stem of
`--prompt_file`; without a prompt file it is `custom` (the inline prompt list).
Attention grids, when enabled, remain inside the corresponding preview folder.
Existing files are not moved. Metric records retain the canonical dataset name
and include the sampling mask mode and actual image-directory path.

