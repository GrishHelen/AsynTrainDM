import textwrap

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from diffusion.asyn_ddim_with_logprob import latents_decode
from sampling.asyn import map_to_grid_image, tensor_image_to_pil


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def canvas(prompt, columns, row_labels, cell):
    label_width = 210
    width = label_width + cell * len(columns)
    title_font = font(16)
    lines = textwrap.wrap(prompt, max(20, (width - 24) // 10)) or [""]
    top = len(lines) * 23 + 48
    image = Image.new("RGB", (width, top + len(row_labels) * (cell + 8)), "white")
    draw = ImageDraw.Draw(image)
    draw.multiline_text((10, 8), "\n".join(lines), fill="black", font=title_font, spacing=5)
    for i, title in enumerate(columns):
        draw.text((label_width + cell * i + 5, top - 26), title, fill="black", font=font(13))
    for i, label in enumerate(row_labels):
        label_lines = textwrap.wrap(label, 24)
        if len(label_lines) * 17 > cell:
            label_lines = textwrap.wrap(label, 30)
            label_font = font(10)
        else:
            label_font = font(12)
        draw.multiline_text((8, top + i * (cell + 8) + 5), "\n".join(label_lines),
                            fill="black", font=label_font, spacing=2)
    return image, label_width, top


def save_mask(path, mask):
    array = (mask.detach().cpu().numpy().astype(np.uint8) * 255)
    Image.fromarray(array, mode="L").save(path)


class TraceRecorder:
    def __init__(self, config, pipeline, accelerator, prompt, labels, settings):
        self.config, self.pipeline, self.accelerator = config, pipeline, accelerator
        self.prompt, self.labels, self.settings = prompt, labels, settings
        self.records = []

    @torch.no_grad()
    def __call__(self, data):
        step = data["step"]
        if not self.settings["enabled"] or (step % self.settings["every"] and step != self.config.sample.num_steps - 1):
            return
        dtype = data["latents"].dtype
        # Decode separately so diagnostics do not double the VAE batch's peak memory.
        decoded = latents_decode(self.pipeline, data["latents"], self.accelerator.device, dtype)
        record = {"step": step, "image": tensor_image_to_pil(decoded[0])}
        del decoded
        decoded = latents_decode(self.pipeline, data["predicted_clean"], self.accelerator.device, dtype)
        record["predicted_image"] = tensor_image_to_pil(decoded[0])
        for key in ("raw_maps", "attention_masks", "used_masks", "state_t"):
            record[key] = data[key][0].detach().cpu().clone()
        self.records.append(record)

    def save(self, directory, variant):
        if not self.records:
            return
        cell = self.settings["cell_size"]
        labels = ["decoded z_next", "predicted clean image"]
        labels += [f"attention: {name}" for name in self.labels]
        labels += [f"predicted mask: {name}" for name in self.labels]
        labels += ["USED foreground (this update)", "input timestep (0 to T-1)"]
        grid, left, top = canvas(self.prompt, [f"step {r['step'] + 1}" for r in self.records], labels, cell)
        for col, record in enumerate(self.records):
            cells = [record["image"].resize((cell, cell)), record["predicted_image"].resize((cell, cell))]
            for index in range(len(self.labels)):
                low = min(float(r["raw_maps"][index].min()) for r in self.records)
                high = max(float(r["raw_maps"][index].max()) for r in self.records)
                cells.append(map_to_grid_image(record["raw_maps"][index], cell, "raw", (low, high)))
            cells.extend(map_to_grid_image(mask, cell, "mask") for mask in record["attention_masks"])
            cells.append(map_to_grid_image(record["used_masks"].bool().any(dim=0).float(), cell, "mask"))
            cells.append(map_to_grid_image(record["state_t"], cell, "raw",
                                            (0, self.pipeline.scheduler.config.num_train_timesteps - 1)))
            for row, image in enumerate(cells):
                grid.paste(image, (left + col * cell, top + row * (cell + 8)))
        grid.save(directory / f"{variant}_trace.png")


def save_comparison(path, prompt, images, masks, attention_mask_type="mean", mask_sources=None):
    names = tuple(images)
    cell = 320
    titles = [name if attention_mask_type == "mean" or name == "rmbg" or name.startswith("rmbg_replay_")
              else f"{name} ({attention_mask_type})" for name in names]
    grid, left, top = canvas(prompt, titles, ["final image", "foreground mask", "mask over source image",
                                           "mask over final image"], cell)
    for col, name in enumerate(names):
        mask = masks[name]
        binary = Image.fromarray((mask.numpy().astype(np.uint8) * 255), mode="L")
        expanded = np.asarray(binary.resize((cell, cell), Image.Resampling.NEAREST)) > 0
        source = (mask_sources or {}).get(name, "original")
        overlay = np.asarray(images[source].convert("RGB").resize((cell, cell))).copy()
        overlay[expanded] = (0.6 * overlay[expanded] + 0.4 * np.array([20, 220, 100])).astype(np.uint8)
        final_overlay = np.asarray(images[name].convert("RGB").resize((cell, cell))).copy()
        final_overlay[expanded] = (0.6 * final_overlay[expanded] + 0.4 * np.array([20, 220, 100])).astype(np.uint8)
        cells = [images[name].resize((cell, cell)), map_to_grid_image(mask, cell, "mask"),
                 Image.fromarray(overlay), Image.fromarray(final_overlay)]
        for row, image in enumerate(cells):
            grid.paste(image, (left + col * cell, top + row * (cell + 8)))
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
