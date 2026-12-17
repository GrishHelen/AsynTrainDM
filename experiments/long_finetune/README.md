# Long Fine-Tuning

Independent experiment runner for long LoRA training on one or several GPUs.
Run commands from the repository root, inside an allocated cluster GPU job.
All ranks must see the same dataset, pretrained models and output filesystem.
Use accelerate >= 1.10.1, as pinned in the repository requirements; older releases
may fail to restore RNG state with PyTorch >= 2.6.

## Launch

```bash
accelerate launch --multi_gpu --num_processes 3 \
  -m experiments.long_finetune.run
```

The runner uses `experiments/long_finetune/configs/asyndm_optim.json` by default;
pass `--config` only to choose another JSON. Precision comes from that JSON, so
`--mixed_precision no` need not be repeated in the launch command.
With standard Accelerate defaults, this is a single-node launch with compilation
disabled; neither `--num_machines` nor `--dynamo_backend` is needed. Warnings that
report these defaults are informational. A custom Accelerate config can override
them. `PYTHONFAULTHANDLER=1` is optional crash diagnostics, not a training setting.

The default example trains AsynDM with attention-derived optim masks for 20 epochs and evaluates DM and
AsynDM after EVERY epoch, on animal, drawbench and coyo_test, with 4 images per
prompt. `mask_type=optim` controls both training and AsynDM validation masks.
Training masks are computed online from attention; stored dataset masks are ignored.
Object annotations come from `config/prompt/coyo_30k_item.json`. LTG is disabled.
Paths in the JSON are cluster examples; set `--pretrained_model`, `--dataset`,
`--clip_model` and `--qwen_model` to existing local directories for offline use.
Relative paths are resolved from the working directory, not from the JSON file.

```bash
# Synchronous baseline (its preset uses 50 epochs and global batch 160):
accelerate launch --multi_gpu --num_processes 4 \
  -m experiments.long_finetune.run \
  --config experiments/long_finetune/configs/sync.json

# Resume using exactly the same command/settings plus:
# --resume latest

# One GPU (same global batch, accumulation is adjusted automatically):
python -m experiments.long_finetune.run \
  --name coyo_30k_asyndm_optim_single_gpu
```

Use `--mode ltg` for the existing full-image LTG generator (no masks).
The [masked LTG preset](configs/masked_ltg.json) restricts the sampler to AsynDM foreground:

```bash
accelerate launch --multi_gpu --num_processes 3 \
  -m experiments.long_finetune.run \
  --config experiments/long_finetune/configs/masked_ltg.json
```

It keeps the baseline's online `optim` masks and writes to a separate run directory. For stored masks, pass
`--mask_source dataset` and a dataset with a `mask` column. Background timesteps
are taken from the unmodified AsynDM schedule. Foreground cleanliness cannot
exceed either the per-image LTG draw or the scheduled object's cleanliness;
LTG never moves a patch to the cleaner side of its object timestep. Inference
is unchanged. Both LTG modes accept `ltg_loc`, `ltg_scale`, `ltg_std` and
`ltg_block_size` in JSON or as CLI flags.
`--epochs`, `--lr`, `--samples_per_prompt`, `--datasets` and `--output_root` can
also override the JSON. No original training CLI behavior is changed.

### CPU Threads in Slurm

Use one Slurm task for one Accelerate launcher; Accelerate creates the three GPU
worker processes itself. For `--nodes=1`, `--ntasks=1`, `--cpus-per-task=6` and
`--gpus=3`, an optional starting point is `--num_cpu_threads_per_process 2`
(6 / 3), placed before `-m` in the launch command. The earlier value 4 requests
12 OpenMP compute threads across the workers, competing for the six CPUs.

This flag sets `OMP_NUM_THREADS` in each worker for CPU-side computation. It does
not allocate CPUs from Slurm, set DataLoader `num_workers`, pin cores, or cap all
background/library threads. The repository's training DataLoader uses
`num_workers=0`. For GPU launches without this flag, Accelerate uses the existing
`OMP_NUM_THREADS`, or 1 if unset. Two threads is a tuning starting point, not a
requirement or a guaranteed speedup.

`dynamo_backend` selects a backend for optional PyTorch `torch.compile`
optimization; `no` disables it. It is unrelated to distributing training over
GPUs and is not required for this experiment. See the [Accelerate launch
implementation](https://github.com/huggingface/accelerate/blob/v1.10.1/src/accelerate/commands/launch.py),
[worker environment setup](https://github.com/huggingface/accelerate/blob/v1.10.1/src/accelerate/utils/launch.py),
and [compilation guide](https://huggingface.co/docs/accelerate/v1.10.1/en/usage_guides/compilation).

## 20 Epochs on V100 32 GB

This preset follows the AsynDM/optim settings of the supplied training config,
with 20 epochs and the same effective batch of 150:

```bash
accelerate launch --multi_gpu --num_processes 3 \
  -m experiments.long_finetune.run
```

Output goes to `output_root/name` (the current preset uses `output_root=../results`),
NOT into the experiments or long_finetune results subdirectory:

```text
../results/coyo_30k optim, lora32, bs2, lr2e-6, accum25, gpu3, ep20/
```

- Training: AsynDM, attention-derived optim masks, no LTG, no stored dataset masks,
  LoRA rank 32 / alpha 64, LR 2e-6, FP32. The original 1 * bs2 * accum75 is now
  3 * bs2 * accum25 = 150. Keeping accum75 on three GPUs would instead give 450.
- Validation: DM and AsynDM on the same three sets, four images per prompt, every
  epoch. `sample_item_k: null` preserves the original `sample.item_k=null`:
  inference uses per-object values from the prompt annotations, not a global .7.
  If omitted, `sample_item_k` inherits training `item_k` (the old runner behavior).
- Qwen: FP32 weights with partial CPU offload, no quantization. The model-placement
  budget is 20 GiB on the local rank's GPU and 48 GiB on CPU, controlled by
  `qwen_max_gpu_memory_gib` / `qwen_max_cpu_memory_gib`. Other ranks' GPUs are NOT
  used for this replica. This budget covers weights, not total CUDA use; UNet,
  activations, CUDA context and temporary buffers need additional memory.
- Plan for three dedicated 32 GB GPUs and about 128 GB host RAM for the node
  (a planning allowance, not a measured peak). Verify actual peaks on the cluster.
  FP32 Qwen alone has about 31 GiB of weights; full GPU placement alongside the
  roughly 3.25 GiB UNet cannot fit in 32 GiB. Offload trades transfer time for VRAM.
- With exactly 30,000 training examples: 5,000 local microbatches per GPU and 200
  optimizer updates per epoch, or 4,000 updates over 20 epochs. Validation produces
  3 * 40 * 4 * 2 = 960 images per epoch, or 19,200 in total. GPU count does not
  multiply the dataset or evaluation sample count.
- `runtime.json` stores elapsed time and PyTorch peak allocated/reserved CUDA
  memory per rank for training and evaluation. The console estimates remaining
  hours after each full epoch. CUDA context/driver memory is not included in
  PyTorch's figures; also inspect `nvidia-smi` for total device use.

Start with `--epochs 1` to measure one complete epoch (including Qwen), then run
the command above with `--resume latest` to continue to epoch 20 in the SAME
directory. Resume validates the GPU count and settings. The folder's ep20 label
describes the intended final run, even during this one-epoch check.

At batch size 2, global batch 150 is not divisible by 4 GPUs. For four GPUs, either
change the batch contract explicitly (e.g. global batch 152, accumulation 19), or
use the three-GPU preset to keep the original optimization budget. Changing GPU
count/batch contract requires a new run name, not resume.

CPU offload keeps the precision, but is not a promise of bitwise-identical results.
The runner still uses the continuous validation RNG protocol described below,
which differs from older per-prompt seed-reset runs.

## Distributed Contract

- One process per GPU. A module wrapping the custom diffusion forward is passed
  through DDP, including its forward and backward synchronization. Mask probes
  and evaluation use the bare shared UNet under no_grad, with no DDP collectives.
  Pipeline initialization suppresses the shared helper's `prepare_model` calls;
  this also works with older `utils/setup.py` versions without `prepare_models`.
- The training dataloader is sharded by Accelerate. A seedable sampler receives
  the epoch number. Noise/timestep RNG streams differ between training ranks.
- Global batch = per-GPU batch * GPU count * accumulation. The AsynDM example uses
  2 * 3 * 25 = 150; the sync preset uses 2 * 4 * 20 = 160.
  Invalid division is rejected, not rounded silently.
  To match an earlier global batch of 150, use 3 GPUs, batch 2, global batch 150
  (accumulation 25), or choose a compatible combination. Do not compare runs
  at different global batch sizes as though the optimization budget were equal.
- A short final accumulation window is normalized by its actual length. The
  final optimizer step may have a smaller global batch. Accelerate may pad a
  shard with repeated examples when the dataset size does not divide evenly.
- Generation is sharded by validation DATASET, preserving each dataset's complete
  RNG stream. Three datasets can occupy at most three generation GPUs. Inside
  each dataset the seed is set once, then full prompt-list rounds continue without
  resetting it. The same streams are used at every epoch, independent of rank.
  This is `rng_mode=stream`, NOT the legacy per-prompt seed-reset protocol.
- CLIP/Qwen scoring is sharded by IMAGE across all ranks, without padding or
  duplicated samples. Scores are gathered, averaged over samples per prompt,
  then over prompts. Only rank 0 writes aggregate JSON and reports best epochs.
- Every evaluator is a full replica on its rank's GPU. DDP does NOT pool GPU RAM.
  During scoring, VAE and text encoder are moved to CPU, but the DDP-owned UNet
  stays on GPU. Qwen uses the existing evaluator, without new quantization/dtype
  changes. Check that it fits alongside UNet and optimizer on EACH GPU. For a
  RAM-rich CPU fallback use `--metrics_device cpu` (one replica per rank; slow).
- Evaluation restores training RNG, scheduler and model mode. All epoch images
  are retained, so plan disk space for epochs * datasets * prompts * samples * 2
  samplers. Training targets respect the scheduler's epsilon/v_prediction mode.

## Saved Results and Resume

```text
<output_root>/<name>/
  experiment.json             # resolved settings and distributed batch contract
  config.json                 # repository-compatible model/inference config
  runtime.json                # per-epoch/rank timing and PyTorch CUDA peaks
  metrics.json                # CLIP/Qwen, per-prompt and per-image scores
  best.json                   # best epoch per dataset/sampler/metric
  eval_images/epoch_1/animal_optim/{00000_DM.png,00000_AsynDM.png,...}
  eval_images/epoch_1/animal_optim/generation.json
  checkpoints/epoch_0001/
    adapter.pt                # only trainable LoRA parameters
    optimizer.bin             # Accelerate optimizer/scaler/RNG state files
    progress.json             # completed training epoch, loss and update count
    metrics_complete.json     # present only after successful evaluation
```

All epochs are kept. Checkpoints do not duplicate the frozen SD backbone. Resume
requires the same pretrained weights, settings, environment and number of GPUs;
only the requested epoch count may increase. A checkpoint is committed before
evaluation: if evaluation is interrupted, resume repeats that epoch's evaluation,
then continues training. An interruption during training loses only the unfinished
epoch. A run lock prevents two jobs writing into the same experiment directory.

If initialization failed before any training outputs were written (for example,
`prepare_pipeline() got an unexpected keyword argument 'prepare_models'`), update
the repository on the cluster and rerun the same command WITHOUT `--resume latest`.
A directory containing only startup config/lock files can be reused with matching
settings and GPU count. No files are deleted. Checkpoints (even partial ones),
images, metrics and unknown contents block a fresh start. `--resume latest` still
requires a completed training checkpoint and checks this before loading SD.

To use a selected epoch with existing `metrics/gen_images.py` / sampling scripts,
export its complete UNet state once (not once per epoch):

```bash
python -m experiments.long_finetune.export \
  --run_dir ../results/long_finetune/coyo_30k_asyndm_optim_lora32_lr2e-6_gbs160_ep50 \
  --epoch 12

python metrics/gen_images.py \
  --config_path ../results/long_finetune/coyo_30k_asyndm_optim_lora32_lr2e-6_gbs160_ep50/config.json \
  --finetuned_model ../results/long_finetune/coyo_30k_asyndm_optim_lora32_lr2e-6_gbs160_ep50/models_state_dict/model_12.pth \
  --dataset_type animal --samples_per_prompt 4 --rng_mode stream \
  --attn_mask_threshold_type optim --asyn_k 0.7
```

References: [Accelerate accumulation](https://huggingface.co/docs/accelerate/main/usage_guides/gradient_accumulation),
[PyTorch DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html),
[CPU offload](https://huggingface.co/docs/accelerate/en/concept_guides/big_model_inference),
[Qwen weight size](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/model.safetensors.index.json).
