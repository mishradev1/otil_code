"""Single-configuration OTIL entrypoint. Launch with torchrun.

Two modes:
  generation  generate every prompt, time each one, save PNGs (rank 0). This is what
              the sweep uses -- it yields both the latency row and the images the
              quality metrics need.
  benchmark   latency only, output_type=latent so the VAE decode is excluded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler
from torch import distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distrifuser.utils import DistriConfig  # noqa: E402

from otil.pipeline import DEFAULT_MODEL, OTILSDXLPipeline  # noqa: E402
from otil.presets import add_arguments, resolve_config  # noqa: E402


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="generation", choices=["generation", "benchmark"])
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--prompt_file", type=str, default=str(Path(__file__).parent / "prompts.txt"))
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt, overrides --prompt_file")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--image_size", type=int, nargs="*", default=1024)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--scheduler", type=str, default="ddim", choices=["euler", "dpm-solver", "ddim"])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup_steps", type=int, default=4, help="DistriFusion warmup steps")
    parser.add_argument("--no_split_batch", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--warmup_times", type=int, default=1, help="Untimed generations before measuring")
    parser.add_argument("--repeats", type=int, default=1, help="Timed passes over the prompt list")
    parser.add_argument("--tag", type=str, default=None, help="Label recorded in the results JSON")

    add_arguments(parser)
    args = parser.parse_args()

    if isinstance(args.image_size, int):
        args.image_size = [args.image_size, args.image_size]
    elif len(args.image_size) == 1:
        args.image_size = [args.image_size[0], args.image_size[0]]
    else:
        assert len(args.image_size) == 2
    return args


def build_scheduler(name: str, model_id: str):
    if name == "euler":
        return EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
    if name == "dpm-solver":
        return DPMSolverMultistepScheduler.from_pretrained(model_id, subfolder="scheduler")
    return DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")


def load_prompts(args) -> list:
    if args.prompt is not None:
        return [args.prompt]
    with open(args.prompt_file, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def main() -> None:
    args = get_args()
    otil_config = resolve_config(args)

    distri_config = DistriConfig(
        height=args.image_size[0],
        width=args.image_size[1],
        do_classifier_free_guidance=args.guidance_scale > 1,
        split_batch=not args.no_split_batch,
        warmup_steps=args.warmup_steps,
        mode=otil_config.sync_mode,
        use_cuda_graph=otil_config.use_cuda_graph,
        parallelism="patch",
        verbose=args.verbose,
    )
    is_main = distri_config.rank == 0

    if is_main:
        print(
            "[otil] world_size=%d n_device_per_batch=%d preset=%s | %s"
            % (
                distri_config.world_size,
                distri_config.n_device_per_batch,
                args.preset,
                otil_config.describe(),
            ),
            flush=True,
        )

    pipeline = OTILSDXLPipeline.from_pretrained(
        distri_config=distri_config,
        otil_config=otil_config,
        pretrained_model_name_or_path=args.model,
        variant="fp16",
        use_safetensors=True,
        scheduler=build_scheduler(args.scheduler, args.model),
    )
    pipeline.set_progress_bar_config(disable=True)

    prompts = load_prompts(args)
    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    output_type = "pil" if args.mode == "generation" else "latent"

    def generate(prompt: str, index: int):
        return pipeline(
            prompt=prompt,
            generator=torch.Generator(device="cuda").manual_seed(args.seed + index),
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            output_type=output_type,
        )

    for _ in range(args.warmup_times):
        generate(prompts[0], 0)
    torch.cuda.synchronize()
    if distri_config.world_size > 1:
        dist.barrier()

    latencies = [[] for _ in prompts]
    for _ in range(args.repeats):
        for index, prompt in enumerate(prompts):
            if distri_config.world_size > 1:
                dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = generate(prompt, index)
            torch.cuda.synchronize()
            latencies[index].append(time.perf_counter() - start)

            if args.mode == "generation" and is_main:
                result.images[0].save(output_dir / ("%02d.png" % index))

    if not is_main:
        return

    per_prompt = [sum(values) / len(values) for values in latencies]
    payload = {
        "tag": args.tag or args.preset,
        "preset": args.preset,
        "world_size": distri_config.world_size,
        "n_device_per_batch": distri_config.n_device_per_batch,
        "split_batch": distri_config.split_batch,
        "mode": distri_config.mode,
        "config": otil_config.describe(),
        "image_size": args.image_size,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "scheduler": args.scheduler,
        "seed": args.seed,
        "mean_latency_s": sum(per_prompt) / len(per_prompt),
        "batch_time_s": sum(per_prompt),
        "per_prompt_latency_s": per_prompt,
        "prompts": prompts,
    }
    with open(output_dir / "timings.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(
        "[otil] %d GPU | %s | mean %.4f s | batch %.2f s"
        % (distri_config.world_size, args.preset, payload["mean_latency_s"], payload["batch_time_s"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
