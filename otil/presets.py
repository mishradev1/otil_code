"""Configuration presets for OTIL runs.

A preset fixes every knob that distinguishes "OTIL exactly as the guide specifies"
from the variants that trade a few milliseconds of communication for image quality.
Individual fields stay overridable from the command line; anything left unset on the
command line falls back to the preset value.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, replace


@dataclass
class OTILConfig:
    # --- DistriFusion layer-level communication -------------------------------
    # Passed straight through to DistriConfig.mode. "no_sync" removes DistriFusion's
    # ~200 MB/step activation all_gathers (attention KV + conv halos), which is where
    # the actual speedup on a PCIe node comes from.
    sync_mode: str = "no_sync"

    # --- UNet noise-prediction all_gather -------------------------------------
    # "keep": leave upstream's gather intact. It moves 2x4xHxW fp16 (256 KB at 1024px,
    #         ~100 us/step) and keeps the latent globally exact on every rank.
    # "skip": guide section 4.2 -- each rank writes only its own spatial slice into
    #         output_buffer, so remote slices stay frozen at the last warmup step.
    noise_gather: str = "keep"

    # --- OTIL step-level selective latent sync (guide 4.1 + 4.3) --------------
    # Only meaningful together with noise_gather="skip". When the noise prediction is
    # gathered the latent is already exact everywhere, and running the selective sync
    # on top of that would overwrite correct pixels with stale sub-blocks.
    latent_sync: bool = False

    # --- Pitfall 3 remedies ---------------------------------------------------
    # all_reduce GroupNorm statistics every step (two scalars per group). Removes the
    # brightness/contrast step at the slice boundary that "no_sync" otherwise leaves.
    gn_sync: bool = True
    # Re-run one full-sync UNet step every N steps so the cross-slice attention KV and
    # conv halo buffers stop being frozen at warmup step 4. 0 disables.
    refresh_every: int = 8

    # --- Execution ------------------------------------------------------------
    use_cuda_graph: bool = True

    # --- Sub-block grid and transmit budget (guide 3.2 / 3.4) -----------------
    k_h: int = 8
    k_w: int = 8
    k_transmit: int = 16

    # Repair the second classifier-free-guidance half of output_buffer when the noise
    # gather is skipped. Without this, guidance post-warmup is computed against a
    # noise_pred_text frozen at warmup step 4. Only exposed so the bug can be
    # reproduced deliberately; leave it on.
    cfg_repair: bool = True

    def describe(self) -> str:
        parts = [
            f"mode={self.sync_mode}",
            f"noise_gather={self.noise_gather}",
            f"latent_sync={self.latent_sync}",
            f"gn_sync={self.gn_sync}",
            f"refresh_every={self.refresh_every}",
            f"cuda_graph={self.use_cuda_graph}",
        ]
        if self.latent_sync:
            parts.append(f"grid={self.k_h}x{self.k_w}")
            parts.append(f"k={self.k_transmit}")
        return " ".join(parts)


PRESETS: dict[str, OTILConfig] = {
    # Guide sections 4.1-4.3 verbatim: no layer comm, no noise gather, selective
    # latent sync, no GroupNorm sync, no periodic refresh, no CUDA graph (Pitfall 2).
    "guide": OTILConfig(
        sync_mode="no_sync",
        noise_gather="skip",
        latent_sync=True,
        gn_sync=False,
        refresh_every=0,
        use_cuda_graph=False,
    ),
    # OTIL with the Pitfall 3 remedies actually applied.
    "otil": OTILConfig(
        sync_mode="no_sync",
        noise_gather="skip",
        latent_sync=True,
        gn_sync=True,
        refresh_every=8,
        use_cuda_graph=False,
    ),
    # OTIL with CUDA graphs left on. Measurement on 4x L40S showed the guide/otil
    # presets were overhead-bound rather than communication-bound -- 78.7 ms/step
    # against balanced's 50.9 ms, and a speedup that did not improve at all going from
    # 2 to 4 GPUs (1.43x -> 1.44x). That gap is kernel launch overhead from running the
    # UNet eagerly, not anything OTIL communicates. This preset isolates it.
    "otil_graph": OTILConfig(
        sync_mode="no_sync",
        noise_gather="skip",
        latent_sync=True,
        gn_sync=True,
        refresh_every=8,
        use_cuda_graph=True,
    ),
    # Default. Keeps the cheap noise gather so the latent stays exact, spends the
    # savings on GroupNorm sync and a periodic layer-context refresh instead.
    "balanced": OTILConfig(
        sync_mode="no_sync",
        noise_gather="keep",
        latent_sync=False,
        gn_sync=True,
        refresh_every=8,
        use_cuda_graph=True,
    ),
    "quality": OTILConfig(
        sync_mode="no_sync",
        noise_gather="keep",
        latent_sync=False,
        gn_sync=True,
        refresh_every=4,
        use_cuda_graph=True,
    ),
    # Upstream DistriFusion, unchanged. Baseline row.
    "distrifusion": OTILConfig(
        sync_mode="corrected_async_gn",
        noise_gather="keep",
        latent_sync=False,
        gn_sync=False,
        refresh_every=0,
        use_cuda_graph=True,
    ),
}

DEFAULT_PRESET = "balanced"


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add preset selection plus per-field overrides.

    Every override defaults to None so `resolve_config` can tell "not given" from
    "given a value that happens to match the preset".
    """
    group = parser.add_argument_group("OTIL")
    group.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET,
        choices=sorted(PRESETS.keys()),
        help="Configuration preset (see otil/presets.py). Default: %(default)s",
    )
    group.add_argument(
        "--sync_mode",
        type=str,
        default=None,
        choices=["separate_gn", "stale_gn", "corrected_async_gn", "sync_gn", "full_sync", "no_sync"],
        help="Override DistriConfig.mode",
    )
    group.add_argument(
        "--noise_gather",
        type=str,
        default=None,
        choices=["keep", "skip"],
        help="Override whether the UNet all_gathers its noise prediction",
    )
    group.add_argument("--latent_sync", dest="latent_sync", action="store_true", default=None)
    group.add_argument("--no_latent_sync", dest="latent_sync", action="store_false", default=None)
    group.add_argument("--otil_gn_sync", dest="gn_sync", action="store_true", default=None)
    group.add_argument("--no_otil_gn_sync", dest="gn_sync", action="store_false", default=None)
    group.add_argument("--otil_refresh_every", dest="refresh_every", type=int, default=None)
    group.add_argument("--no_cuda_graph", dest="use_cuda_graph", action="store_false", default=None)
    group.add_argument("--cuda_graph", dest="use_cuda_graph", action="store_true", default=None)
    group.add_argument(
        "--otil_grid",
        type=str,
        default=None,
        help="Sub-block grid as KHxKW, e.g. 8x8",
    )
    group.add_argument("--otil_k", dest="k_transmit", type=int, default=None, help="Sub-blocks transmitted per step")
    group.add_argument(
        "--no_cfg_repair",
        dest="cfg_repair",
        action="store_false",
        default=None,
        help="Reproduce the guide's classifier-free-guidance bug on purpose",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> OTILConfig:
    """Apply the preset, then layer any explicit command-line overrides on top."""
    cfg = replace(PRESETS[args.preset])

    overrides = {}
    for f in fields(OTILConfig):
        value = getattr(args, f.name, None)
        if value is not None:
            overrides[f.name] = value

    grid = getattr(args, "otil_grid", None)
    if grid:
        k_h, _, k_w = grid.lower().partition("x")
        overrides["k_h"] = int(k_h)
        overrides["k_w"] = int(k_w)

    cfg = replace(cfg, **overrides)

    # Pitfall 2 says dynamic top-k selection cannot live in a static CUDA graph. That is
    # true of the *selection*, but the selection runs in the pipeline callback, outside
    # the UNet forward that actually gets captured. Inside the forward, the only
    # skip-specific code is the gather shim, and its Python branch
    # (unet.counter <= warmup_steps) is the very predicate DistriUNetPP uses to pick
    # graph_idx, while prepare() captures at counters [0, warmup+1, warmup+2]. So the
    # capture-time branch is a pure function of graph_idx:
    #   graph 0 <- captured at counter 0        -> real all_gather, replayed when counter <= warmup
    #   graph 1 <- captured at counter warmup+1 -> local copy,      replayed when counter  > warmup
    #   graph 2 <- captured at counter warmup+2 -> local copy,      replayed when counter  > warmup
    # which is exactly the condition for capture to be sound. The presets that ship with
    # graphs off keep them off for fidelity to the guide; use --cuda_graph or the
    # otil_graph preset to opt in.

    # Selective latent sync only makes sense when the latent is not already exact.
    if cfg.noise_gather == "keep" and cfg.latent_sync:
        cfg = replace(cfg, latent_sync=False)

    return cfg
