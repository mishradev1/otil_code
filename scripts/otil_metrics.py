"""Quality metrics for every sweep run, measured against the single-GPU reference.

Single process, one GPU. Run after otil_sweep.py.

  PSNR  / LPIPS  fidelity to the undistributed result -- how much the parallel
                 approximation moved the image.
  CLIP           prompt adherence, so a run cannot look good by simply being blurry.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default=str(ROOT / "results"))
    parser.add_argument("--reference", type=str, default=None, help="Defaults to the 1 GPU run in --results_dir")
    parser.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--no_contact_sheet", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_images(run_dir: Path):
    return sorted(run_dir.glob("[0-9][0-9].png"))


def to_tensor(path: Path, device: str) -> torch.Tensor:
    import numpy as np

    image = Image.open(path).convert("RGB")
    array = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
    return array.unsqueeze(0).to(device).float() / 255.0


def contact_sheet(reference: Path, candidate: Path, destination: Path) -> None:
    left, right = Image.open(reference).convert("RGB"), Image.open(candidate).convert("RGB")
    sheet = Image.new("RGB", (left.width + right.width, max(left.height, right.height)))
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.width, 0))
    sheet.save(destination)


def main() -> None:
    args = get_args()
    results_dir = Path(args.results_dir)

    run_dirs = sorted(path for path in results_dir.iterdir() if path.is_dir() and (path / "timings.json").exists())
    if not run_dirs:
        raise SystemExit("no runs with timings.json under %s" % results_dir)

    if args.reference is not None:
        reference_dir = Path(args.reference)
    else:
        reference_dir = None
        for path in run_dirs:
            with open(path / "timings.json", "r", encoding="utf-8") as handle:
                if json.load(handle)["world_size"] == 1:
                    reference_dir = path
                    break
        if reference_dir is None:
            raise SystemExit("no single-GPU reference run found; pass --reference")

    print("reference: %s" % reference_dir)

    from torchmetrics.functional.image import peak_signal_noise_ratio
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from torchmetrics.multimodal.clip_score import CLIPScore

    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(args.device)
    clip = CLIPScore(model_name_or_path=args.clip_model).to(args.device)

    reference_images = load_images(reference_dir)
    with open(reference_dir / "timings.json", "r", encoding="utf-8") as handle:
        prompts = json.load(handle)["prompts"]

    sheets_dir = results_dir / "contact_sheets"
    if not args.no_contact_sheet:
        sheets_dir.mkdir(exist_ok=True)

    rows = []
    for run_dir in run_dirs:
        with open(run_dir / "timings.json", "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        candidates = load_images(run_dir)
        if len(candidates) != len(reference_images):
            print("skipping %s: %d images, reference has %d" % (run_dir.name, len(candidates), len(reference_images)))
            continue

        psnr_values, lpips_values, clip_values = [], [], []
        for index, (reference_path, candidate_path) in enumerate(zip(reference_images, candidates)):
            reference = to_tensor(reference_path, args.device)
            candidate = to_tensor(candidate_path, args.device)

            psnr_values.append(float(peak_signal_noise_ratio(candidate, reference, data_range=1.0)))
            with torch.no_grad():
                lpips_values.append(float(lpips(candidate, reference)))
                clip_values.append(
                    float(clip((candidate * 255).to(torch.uint8).squeeze(0), prompts[index]))
                )

            if not args.no_contact_sheet and run_dir != reference_dir:
                contact_sheet(
                    reference_path, candidate_path, sheets_dir / ("%s_%02d.png" % (run_dir.name, index))
                )

        row = {
            "run": meta["tag"],
            "gpus": meta["world_size"],
            "preset": meta["preset"],
            "mean_latency_s": meta["mean_latency_s"],
            "psnr_db": sum(psnr_values) / len(psnr_values),
            "lpips": sum(lpips_values) / len(lpips_values),
            "clip": sum(clip_values) / len(clip_values),
            "config": meta["config"],
        }
        rows.append(row)
        print(
            "  %-18s PSNR %6.2f dB  LPIPS %.4f  CLIP %5.2f  latency %.4f s"
            % (row["run"], row["psnr_db"], row["lpips"], row["clip"], row["mean_latency_s"]),
            flush=True,
        )

    csv_path = results_dir / "quality.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["run", "gpus", "preset", "mean_latency_s", "psnr_db", "lpips", "clip", "config"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print("\nwrote %s" % csv_path)


if __name__ == "__main__":
    main()
