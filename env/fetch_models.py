"""Pre-download every weight the sweep needs, from a single process.

Four ranks racing the same HuggingFace cache is the most common way a multi-GPU job
dies on a shared filesystem. Run this once, then set HF_HUB_OFFLINE=1 for the jobs.

Only the fp16 variant of SDXL is fetched (about 7 GB). otil.pipeline loads the UNet
with variant="fp16" specifically so the fp32 checkpoint is never needed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--skip_eval_models", action="store_true", help="Skip CLIP and LPIPS weights")
    args = parser.parse_args()

    hf_home = os.environ.get("HF_HOME")
    print("HF_HOME = %s" % (hf_home or "<default: ~/.cache/huggingface>"))
    if hf_home:
        Path(hf_home).mkdir(parents=True, exist_ok=True)

    import torch
    from diffusers import StableDiffusionXLPipeline

    print("==> fetching %s (fp16 variant)" % args.model)
    pipeline = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    )
    del pipeline

    # The UNet is loaded separately by otil.pipeline; touching it here makes sure the
    # subfolder resolves offline later.
    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(
        args.model, subfolder="unet", torch_dtype=torch.float16, variant="fp16"
    )
    del unet
    print("    ok")

    if args.skip_eval_models:
        print("==> skipping evaluation models")
        return

    print("==> fetching %s for CLIP score" % args.clip_model)
    from transformers import CLIPModel, CLIPProcessor

    CLIPModel.from_pretrained(args.clip_model)
    CLIPProcessor.from_pretrained(args.clip_model)
    print("    ok")

    print("==> fetching LPIPS (AlexNet) weights")
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
    print("    ok")

    print("\nall weights cached. Jobs can now run with HF_HUB_OFFLINE=1")


if __name__ == "__main__":
    main()
