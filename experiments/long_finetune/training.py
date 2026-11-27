import torch
import torch.nn.functional as F
from torch import nn

from diffusion.asyn_ddim_with_logprob import latents_encode
from finetuning.asyndm import build_attention_object_masks, compute_state_t
from finetuning.utils import add_noise, generate_ltg_timesteps_tensor, generate_timesteps_tensor, predict_noise


class NoisePredictor(nn.Module):
    """DDP must wrap the custom forward, not an unused UNet.forward method."""

    def __init__(self, unet, scheduler):
        super().__init__()
        self.unet = unet
        self.scheduler = scheduler

    def forward(self, latents, timesteps, prompt_embeds):
        return predict_noise(None, self, latents, timesteps, prompt_embeds)


def training_target(scheduler, latents, noise, timesteps):
    prediction_type = scheduler.config.prediction_type
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "v_prediction":
        alpha = scheduler.alphas_cumprod.to(latents.device)[timesteps].unsqueeze(1)
        return alpha.sqrt() * noise - (1 - alpha).sqrt() * latents
    raise ValueError(f"Unsupported training prediction_type: {prediction_type}")


@torch.no_grad()
def prepare_batch(config, mode, accelerator, pipeline, batch, epoch, item_maps):
    latents = latents_encode(pipeline, batch["image"].to(accelerator.device))
    prompt_embeds = batch["prompt_embeds"].to(accelerator.device)
    noise = torch.randn_like(latents)
    if mode == "ltg":
        timesteps = generate_ltg_timesteps_tensor(config, pipeline, latents.shape[0])
    elif mode == "sync":
        timesteps = generate_timesteps_tensor(pipeline, latents.shape[0], config.finetune.ts_type)
    else:
        step = int(torch.randint(pipeline.scheduler.config.num_train_timesteps, (1,)).item())
        if config.finetune.mask_source == "attention":
            mask = build_attention_object_masks(
                config, accelerator, pipeline, latents, noise, prompt_embeds, batch["prompt"],
                step, *item_maps,
            )
        else:
            mask = batch["mask"].to(accelerator.device, dtype=torch.float32)
        timesteps = compute_state_t(config, accelerator, pipeline, mask, step, epoch)
    return (add_noise(pipeline.scheduler, latents, noise, timesteps), timesteps, prompt_embeds,
            training_target(pipeline.scheduler, latents, noise, timesteps))


def train_epoch(config, mode, accelerator, pipeline, predictor, loader, optimizer, epoch, item_maps):
    predictor.train()
    pipeline.vae.eval()
    pipeline.text_encoder.eval()
    loader.set_epoch(epoch)
    stats = torch.zeros(2, device=accelerator.device, dtype=torch.float64)
    params = [p for p in predictor.parameters() if p.requires_grad]
    accumulation = config.finetune.grad_accumulation_steps
    updates = 0
    optimizer.zero_grad()
    for index, batch in enumerate(loader):
        with accelerator.accumulate(predictor):
            with accelerator.autocast():
                noisy, timesteps, prompts, target = prepare_batch(
                    config, mode, accelerator, pipeline, batch, epoch, item_maps,
                )
                prediction = predictor(noisy, timesteps, prompts)
                loss = F.mse_loss(prediction.float(), target.float())
            # Accelerate divides by accumulation even for a short final window.
            window_size = min(accumulation, len(loader) - (index // accumulation) * accumulation)
            accelerator.backward(loss * accumulation / window_size)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params, config.finetune.max_grad_norm)
                updates += 1
            optimizer.step()
            optimizer.zero_grad()
        stats[0] += loss.detach().double() * len(noisy)
        stats[1] += len(noisy)
        if accelerator.sync_gradients and (updates % 10 == 0 or index + 1 == len(loader)):
            accelerator.print(f"[Train] epoch={epoch + 1} batch={index + 1}/{len(loader)} loss={loss.item():.6f}",
                              flush=True)
    stats = accelerator.reduce(stats, reduction="sum")
    return {"epoch": epoch + 1, "train_loss": (stats[0] / stats[1]).item(),
            "optimizer_steps": updates, "examples_seen": int(stats[1].item())}


def adapter_state(unet):
    return {name: param.detach().cpu().clone() for name, param in unet.named_parameters() if param.requires_grad}


def load_adapter_state(unet, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    expected = {name for name, param in unet.named_parameters() if param.requires_grad}
    if set(weights) != expected:
        raise ValueError(f"Checkpoint adapter keys differ from this model: {path}")
    unet.load_state_dict(weights, strict=False)


def register_checkpoint_hooks(accelerator, unet):
    from pathlib import Path

    def save_hook(models, weights, directory):
        if accelerator.is_main_process:
            torch.save(adapter_state(unet), Path(directory) / "adapter.pt")
        # The frozen backbone is reproducible from pretrained_model, not saved per epoch.
        weights.clear()

    def load_hook(models, directory):
        load_adapter_state(unet, Path(directory) / "adapter.pt")
        models.clear()

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)
