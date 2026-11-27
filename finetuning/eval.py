from functools import partial
from pathlib import Path

import torch
import tqdm
from diffusers import DDIMScheduler

from sampling.all import sample_all
from metrics.gen_images import dataset_image_folder_name

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)


def val_epoch(config, accelerator, pipeline, images_save_dir):
    prompt_file = config.get("prompt_file", "")
    dataset = Path(prompt_file).stem if prompt_file else "custom"
    folder = dataset_image_folder_name(dataset, config.sample.get("attn_mask_threshold_type", "mean"))
    # Previews and metric generations have different sample indexing and must not share files.
    images_save_dir = str(Path(images_save_dir) / "previews" / folder)
    autocast = accelerator.autocast
    pipeline.unet.eval()
    with autocast():
        with torch.no_grad():
            old_scheduler = pipeline.scheduler
            old_save_attn_grids = config.sample.get("save_attn_grids", False)
            old_attn_grid_dir = config.sample.get("attn_grid_dir", "attn_grids")

            save_validation_attn_grids = config.finetune.get("mask_source", "dataset") == "attention"
            if save_validation_attn_grids:
                config.sample.save_attn_grids = True
                config.sample.attn_grid_dir = "attn_grid"

            try:
                pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
                sample_all(config, accelerator, pipeline, img_save_dir=images_save_dir)
            finally:
                pipeline.scheduler = old_scheduler
                config.sample.save_attn_grids = old_save_attn_grids
                config.sample.attn_grid_dir = old_attn_grid_dir
