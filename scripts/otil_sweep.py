"""Drive the 1/2/4-GPU x preset sweep and collect a latency table.

Runs as a plain single process; each configuration is a separate torchrun invocation,
so a crash in one config does not take the sweep down with it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_otil.py"

# Plan entries are (gpus, preset, split_batch).
#
# DistriConfig turns world_size into n_device_per_batch = world_size // 2 when
# classifier-free guidance and split_batch are both on, and patch parallelism only
# engages when that is above 1. So with SDXL defaults:
#
#   1 GPU  -> 1-way patch   (undistributed; the quality reference)
#   2 GPU  -> 1-way patch   (pure CFG batch split -- exact, and identical under every
#                            preset, which is why only one 2-GPU row is worth running)
#   4 GPU  -> 2-way patch   (the configuration the presets actually differ in)
#
# --no_split_batch trades the batch split for more patch splitting, giving a 4-way
# spatial split on 4 GPUs: three slice seams instead of one, so it is the harder case
# for image quality and worth measuring separately.
DEFAULT_PLAN = [
    (1, "distrifusion", True),
    (2, "distrifusion", True),
    # On a 2-GPU allocation these nosplit rows are the only ones that exercise OTIL at
    # all, so --max_gpus 2 still yields a complete comparison.
    (2, "guide", False),
    (2, "otil", False),
    (2, "balanced", False),
    (2, "quality", False),
    (4, "guide", True),
    (4, "otil", True),
    (4, "balanced", True),
    (4, "quality", True),
    (4, "guide", False),
    (4, "balanced", False),
]


def plan_tag(ngpu: int, preset: str, split_batch: bool) -> str:
    return "%dgpu_%s%s" % (ngpu, preset, "" if split_batch else "_nosplit")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup_times", type=int, default=1)
    parser.add_argument(
        "--plan",
        type=str,
        default=None,
        help="Comma separated ngpu:preset[:nosplit] entries, e.g. 4:guide,4:balanced:nosplit",
    )
    parser.add_argument("--max_gpus", type=int, default=None, help="Skip plan entries needing more GPUs than this")
    parser.add_argument(
        "--mode",
        type=str,
        default="generation",
        choices=["generation", "benchmark"],
        help="generation writes PNGs (needed for quality metrics); benchmark times the "
        "denoising loop only (output_type=latent, no VAE) to match the OTIL/DistriFusion papers",
    )
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def parse_plan(spec: str):
    plan = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        ngpu, preset = int(parts[0]), parts[1]
        split_batch = not (len(parts) > 2 and parts[2] == "nosplit")
        plan.append((ngpu, preset, split_batch))
    return plan


def run_one(args, ngpu: int, preset: str, split_batch: bool, output_dir: Path) -> dict:
    tag = plan_tag(ngpu, preset, split_batch)
    # Keep benchmark (latency-only) runs in their own directory so they never overwrite
    # the PNGs a generation sweep leaves for the quality metrics.
    run_dir = output_dir / (tag if args.mode == "generation" else tag + "_bench")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=%d" % ngpu,
        str(RUNNER),
        "--mode",
        args.mode,
        "--preset",
        preset,
        "--output_dir",
        str(run_dir),
        "--num_inference_steps",
        str(args.num_inference_steps),
        "--image_size",
        str(args.image_size),
        "--guidance_scale",
        str(args.guidance_scale),
        "--seed",
        str(args.seed),
        "--repeats",
        str(args.repeats),
        "--warmup_times",
        str(args.warmup_times),
        "--tag",
        tag,
    ]
    if not split_batch:
        command.append("--no_split_batch")

    print("\n=== %s ===" % tag, flush=True)
    print(" ".join(command), flush=True)
    if args.dry_run:
        return {}

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "8")
    result = subprocess.run(command, cwd=str(ROOT), env=env)
    if result.returncode != 0:
        print("!!! %s failed with exit code %d" % (tag, result.returncode), flush=True)
        return {}

    timings = run_dir / "timings.json"
    if not timings.exists():
        print("!!! %s produced no timings.json" % run_dir, flush=True)
        return {}
    with open(timings, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan = parse_plan(args.plan) if args.plan else list(DEFAULT_PLAN)
    if args.max_gpus is not None:
        plan = [entry for entry in plan if entry[0] <= args.max_gpus]

    rows = []
    for ngpu, preset, split_batch in plan:
        payload = run_one(args, ngpu, preset, split_batch, output_dir)
        if payload:
            rows.append(payload)

    if not rows:
        print("no successful runs", flush=True)
        return

    baseline = next((row for row in rows if row["world_size"] == 1), None)
    csv_path = output_dir / "latency.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run", "gpus", "preset", "patch_split", "mean_latency_s", "speedup_vs_1gpu", "batch_time_s", "config"]
        )
        for row in rows:
            speedup = ""
            if baseline is not None and row["mean_latency_s"] > 0:
                speedup = "%.2f" % (baseline["mean_latency_s"] / row["mean_latency_s"])
            writer.writerow(
                [
                    row["tag"],
                    row["world_size"],
                    row["preset"],
                    row["n_device_per_batch"],
                    "%.4f" % row["mean_latency_s"],
                    speedup,
                    "%.2f" % row["batch_time_s"],
                    row["config"],
                ]
            )

    print("\nwrote %s" % csv_path, flush=True)
    for row in rows:
        print(
            "  %-18s %d GPU  mean %.4f s  batch %.2f s"
            % (row["tag"], row["world_size"], row["mean_latency_s"], row["batch_time_s"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
