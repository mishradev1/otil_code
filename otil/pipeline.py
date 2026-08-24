"""SDXL pipeline wrapper that adds OTIL step-level synchronisation.

Implements guide section 4.3 on top of distrifuser's DistriSDXLPipeline, plus the
periodic layer-context refresh that Pitfall 3 calls for.
"""

from __future__ import annotations

import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel

from distrifuser.models.distri_sdxl_unet_pp import DistriUNetPP
from distrifuser.pipelines import DistriSDXLPipeline

from . import patches
from .comm import OTILCommManager
from .presets import OTILConfig
from .schedule import FINALIZE, REBASELINE, SYNC, StepScheduler

DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


class OTILSDXLPipeline(DistriSDXLPipeline):
    def __init__(self, pipeline: StableDiffusionXLPipeline, distri_config, otil_config: OTILConfig):
        self.otil_config = otil_config
        self.otil = OTILCommManager(
            distri_config,
            k_h=otil_config.k_h,
            k_w=otil_config.k_w,
            k_transmit=otil_config.k_transmit,
            verbose=distri_config.verbose,
        )
        self.step_scheduler = StepScheduler(
            warmup_steps=distri_config.warmup_steps,
            latent_sync=otil_config.latent_sync,
            refresh_every=otil_config.refresh_every,
        )
        # prepare() runs inside the parent constructor.
        super().__init__(pipeline, distri_config)

    @staticmethod
    def from_pretrained(distri_config, otil_config: OTILConfig, **kwargs):
        device = distri_config.device
        model_id = kwargs.pop("pretrained_model_name_or_path", DEFAULT_MODEL)
        torch_dtype = kwargs.pop("torch_dtype", torch.float16)

        # Upstream loads the UNet without a variant, which pulls the fp32 checkpoint
        # (about 10 GB) even though everything downstream runs in fp16.
        unet_kwargs = {}
        if torch_dtype == torch.float16:
            unet_kwargs["variant"] = "fp16"
        unet = UNet2DConditionModel.from_pretrained(
            model_id, torch_dtype=torch_dtype, subfolder="unet", **unet_kwargs
        ).to(device)

        assert distri_config.parallelism == "patch", "OTIL is defined for patch parallelism"
        unet = DistriUNetPP(unet, distri_config)

        # Must happen before the parent constructor calls prepare(), which is where
        # CUDA graphs are captured.
        patches.apply(unet, distri_config, otil_config)

        pipeline = StableDiffusionXLPipeline.from_pretrained(
            model_id, torch_dtype=torch_dtype, unet=unet, **kwargs
        ).to(device)
        return OTILSDXLPipeline(pipeline, distri_config, otil_config)

    # ------------------------------------------------------------------ callback --

    def _make_callback(self):
        unet = self.pipeline.unet

        def _callback(pipe, step, timestep, callback_kwargs):
            decision = self.step_scheduler.on_step_end(step, len(pipe.scheduler.timesteps))

            if decision.restore_counter >= 0:
                unet.set_counter(decision.restore_counter)

            latents = callback_kwargs["latents"]
            if decision.action == FINALIZE:
                callback_kwargs["latents"] = self.otil.finalize(latents)
                return callback_kwargs
            if decision.action == SYNC:
                callback_kwargs["latents"] = self.otil.sync_latents(latents)
            elif decision.action == REBASELINE:
                self.otil.update_prev_patch(latents)

            if decision.start_refresh:
                unet.set_counter(0)

            return callback_kwargs

        return _callback

    # ---------------------------------------------------------------------- call --

    @torch.no_grad()
    def __call__(self, *args, **kwargs):
        assert "height" not in kwargs, "height should not be in kwargs"
        assert "width" not in kwargs, "width should not be in kwargs"
        config = self.distri_config

        if not config.do_classifier_free_guidance:
            if "guidance_scale" not in kwargs:
                kwargs["guidance_scale"] = 1
            else:
                assert kwargs["guidance_scale"] == 1

        self.pipeline.unet.set_counter(0)
        self.otil.reset()
        self.step_scheduler.begin()

        if config.n_device_per_batch > 1:
            kwargs["callback_on_step_end"] = self._make_callback()
            kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

        return self.pipeline(height=config.height, width=config.width, *args, **kwargs)
