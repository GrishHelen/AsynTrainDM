"""Reuse SD/LoRA initialization while leaving DDP ownership to the runner."""


class _PipelineAccelerator:
    def __init__(self, accelerator):
        self._accelerator = accelerator

    def __getattr__(self, name):
        return getattr(self._accelerator, name)

    def prepare_model(self, model, *args, **kwargs):
        return model


def prepare_training_pipeline(config, accelerator):
    from utils.setup import prepare_pipeline

    # Older shared helpers have no prepare_models flag. Suppress registration and
    # wrapping here: only NoisePredictor may be prepared for DDP/checkpointing.
    return prepare_pipeline(config, _PipelineAccelerator(accelerator), finetuning=True)
