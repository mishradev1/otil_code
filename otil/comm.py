"""Selective latent communication for OTIL (implementation guide section 4.1).

Same algorithm as the guide -- cosine dissimilarity per sub-block, dynamic polling so
slow-moving regions still get refreshed, stale memory for everything not selected --
but expressed as whole-tensor operations.

The reference implementation in the guide calls .item() inside three Python loops
(K scoring + k packing + (N-1)*k scatter), which forces roughly 128 device
synchronisations per denoising step. Here scoring collapses to one topk, packing to
one index_select, and reconstruction to one index_copy_ per remote device, so a
step costs zero synchronisations and exactly two collectives.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import distributed as dist

# Any unvisited block must outrank any visited block. Cosine dissimilarity is bounded
# by [0, 2], so a constant above that makes topk reproduce the guide's two-stage
# "unvisited first, then highest dissimilarity" selection exactly.
_UNVISITED_BONUS = 10.0


class OTILCommManager:
    def __init__(self, distri_config, k_h: int = 8, k_w: int = 8, k_transmit: int = 16, verbose: bool = False):
        self.config = distri_config
        self.k_h_req = k_h
        self.k_w_req = k_w
        self.k_transmit_req = k_transmit
        self.verbose = verbose

        self.k_h = k_h
        self.k_w = k_w
        self.block_h = 0
        self.block_w = 0
        self.K = k_h * k_w
        self.k_transmit = k_transmit

        self.reset()

    # ------------------------------------------------------------------ state --

    def reset(self) -> None:
        """Clear per-generation state.

        Called once per pipeline invocation so repeated benchmark iterations do not
        inherit a polling cursor or a stale latent from the previous image.
        """
        self.prev_local_patch = None
        self.stale_latents = None
        self.unvisited = None
        self.last_selected = None
        self._shape = None

    def _configure(self, latents: torch.Tensor) -> None:
        if self._shape == tuple(latents.shape):
            return

        n = self.config.n_device_per_batch
        _, _, height, width = latents.shape
        assert height % n == 0, "latent height %d is not divisible by %d devices" % (height, n)
        local_h = height // n

        k_h, k_w = self.k_h_req, self.k_w_req
        while k_h > 1 and local_h % k_h != 0:
            k_h //= 2
        while k_w > 1 and width % k_w != 0:
            k_w //= 2
        assert local_h % k_h == 0 and width % k_w == 0

        self.k_h, self.k_w = k_h, k_w
        self.K = k_h * k_w
        self.block_h = local_h // k_h
        self.block_w = width // k_w
        self.k_transmit = max(1, min(self.k_transmit_req, self.K))

        self.unvisited = torch.ones(self.K, dtype=torch.bool, device=latents.device)
        self._shape = tuple(latents.shape)

        if self.verbose and self.config.rank == 0:
            if (k_h, k_w) != (self.k_h_req, self.k_w_req):
                print(
                    "[otil] grid %dx%d does not divide a %dx%d local patch; using %dx%d"
                    % (self.k_h_req, self.k_w_req, local_h, width, k_h, k_w)
                )
            print(
                "[otil] %d sub-blocks of %dx%d, transmitting %d per step"
                % (self.K, self.block_h, self.block_w, self.k_transmit)
            )

    def _local_slice(self, height: int):
        local_h = height // self.config.n_device_per_batch
        idx = self.config.split_idx()
        return local_h * idx, local_h * (idx + 1)

    # ------------------------------------------------------------- block views --

    def _to_blocks(self, x: torch.Tensor, n_row_blocks: int) -> torch.Tensor:
        """(b, c, n_row_blocks*block_h, W) -> (n_row_blocks*k_w, b, c, block_h, block_w).

        Block j of row r and column col lands at index r*k_w + col, matching the guide's
        indexing, so a device's local block j sits at global index device*K + j.
        """
        b, c, _, _ = x.shape
        return (
            x.view(b, c, n_row_blocks, self.block_h, self.k_w, self.block_w)
            .permute(2, 4, 0, 1, 3, 5)
            .contiguous()
            .view(n_row_blocks * self.k_w, b, c, self.block_h, self.block_w)
        )

    def _from_blocks(self, blocks: torch.Tensor, n_row_blocks: int) -> torch.Tensor:
        """Inverse of _to_blocks."""
        _, b, c, _, _ = blocks.shape
        return (
            blocks.view(n_row_blocks, self.k_w, b, c, self.block_h, self.block_w)
            .permute(2, 3, 0, 4, 1, 5)
            .contiguous()
            .view(b, c, n_row_blocks * self.block_h, self.k_w * self.block_w)
        )

    # ----------------------------------------------------------------- warmup --

    def update_prev_patch(self, latents: torch.Tensor) -> torch.Tensor:
        """Re-baseline against a latent that is known to be globally exact.

        Called during warmup, and again after every periodic full-sync refresh step --
        in both cases the incoming latent is correct on every rank, so it should become
        the new stale memory rather than being folded into the previous approximation.
        """
        if self.config.n_device_per_batch <= 1:
            return latents
        self._configure(latents)
        h_start, h_end = self._local_slice(latents.shape[2])
        self.prev_local_patch = latents[:, :, h_start:h_end, :].clone()
        self.stale_latents = latents.clone()
        return latents

    # ------------------------------------------------------------ the one comm --

    def sync_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """One communication event per denoising step (guide section 2).

        Returns the reconstructed global latent: fresh local patch, received top-k
        sub-blocks from every other device, stale memory everywhere else.
        """
        n = self.config.n_device_per_batch
        if n <= 1:
            return latents

        self._configure(latents)
        height = latents.shape[2]
        h_start, h_end = self._local_slice(height)

        local_patch = latents[:, :, h_start:h_end, :].clone()
        blocks = self._to_blocks(local_patch, self.k_h)

        # 1. Temporal dynamics metric, in fp32 -- the dot products are short (a few
        #    hundred elements) so the cast is free and avoids fp16 accumulation error.
        if self.prev_local_patch is None:
            selected = torch.arange(self.k_transmit, device=latents.device, dtype=torch.long)
        else:
            prev_blocks = self._to_blocks(self.prev_local_patch, self.k_h)
            dissimilarity = 1.0 - F.cosine_similarity(
                blocks.reshape(self.K, -1).float(),
                prev_blocks.reshape(self.K, -1).float(),
                dim=1,
                eps=1e-8,
            )
            # 2. Dynamic polling: unvisited blocks first, then highest dissimilarity.
            priority = dissimilarity + _UNVISITED_BONUS * self.unvisited.to(dissimilarity.dtype)
            selected = torch.topk(priority, self.k_transmit, dim=0).indices

        self.last_selected = selected
        self.unvisited[selected] = False
        # Branchless refill: any() stays on device, so no synchronisation here.
        self.unvisited |= ~self.unvisited.any()

        # 3. Pack and exchange. Indices travel alongside the data because each device
        #    selects a different subset.
        indices = selected.to(torch.long).contiguous()
        payload = blocks.index_select(0, selected).contiguous()

        group = self.config.batch_group
        gathered_indices = [torch.empty_like(indices) for _ in range(n)]
        gathered_payload = [torch.empty_like(payload) for _ in range(n)]
        dist.all_gather(gathered_indices, indices, group=group)
        dist.all_gather(gathered_payload, payload, group=group)

        # 4. Reconstruct (guide section 3.5).
        base = self.stale_latents if self.stale_latents is not None else latents
        full_blocks = self._to_blocks(base, n * self.k_h)

        my_idx = self.config.split_idx()
        own_dst = torch.arange(self.K, device=latents.device, dtype=torch.long) + my_idx * self.K
        full_blocks.index_copy_(0, own_dst, blocks)
        for device_idx in range(n):
            if device_idx == my_idx:
                continue
            dst = gathered_indices[device_idx] + device_idx * self.K
            full_blocks.index_copy_(0, dst, gathered_payload[device_idx])

        full_latents = self._from_blocks(full_blocks, n * self.k_h)

        self.prev_local_patch = local_patch
        self.stale_latents = full_latents
        return full_latents

    # ---------------------------------------------------------------- finalize --

    def finalize(self, latents: torch.Tensor) -> torch.Tensor:
        """Assemble exact patches from every device before VAE decode (guide 4.3).

        Runs regardless of preset. When the noise prediction is gathered normally the
        latent is already exact and this is a redundant 256 KB collective; it is kept as
        the guarantee that nothing approximate ever reaches the decoder.
        """
        n = self.config.n_device_per_batch
        if n <= 1:
            return latents
        h_start, h_end = self._local_slice(latents.shape[2])
        local_patch = latents[:, :, h_start:h_end, :].contiguous()
        patches = [torch.empty_like(local_patch) for _ in range(n)]
        dist.all_gather(patches, local_patch, group=self.config.batch_group)
        return torch.cat(patches, dim=2)
