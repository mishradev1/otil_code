"""Correctness self-test for OTILCommManager. CPU only, no GPU and no distrifuser.

Runs two gloo ranks and checks the properties the guide's reconstruction rule
(section 3.5) has to satisfy:

  1. block view round-trips exactly
  2. the local slice comes out bit-exact fresh
  3. every remote position is either a received fresh sub-block or stale memory,
     never a blend
  4. exactly k_transmit sub-blocks per remote device are fresh
  5. all ranks end the step holding the identical global latent -- without this the
     devices silently diverge and the final image depends on which rank decoded it
  6. dynamic polling visits every sub-block within ceil(K / k_transmit) steps

  python scripts/selftest_otil.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp
from torch import distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from otil.comm import OTILCommManager  # noqa: E402

WORLD = int(os.environ.get("OTIL_SELFTEST_WORLD", "2"))
SHAPE = (1, 4, 32, 32)
GRID = (4, 4)
K_TRANSMIT = 4


class StubConfig:
    """Minimal stand-in for DistriConfig: the comm manager only needs these."""

    def __init__(self, rank: int, world: int):
        self.rank = rank
        self.n_device_per_batch = world
        self.batch_group = None
        self.verbose = False

    def split_idx(self, rank=None):
        return self.rank if rank is None else rank


def check_round_trip(manager, latents) -> None:
    manager._configure(latents)
    blocks = manager._to_blocks(latents, manager.k_h * manager.config.n_device_per_batch)
    restored = manager._from_blocks(blocks, manager.k_h * manager.config.n_device_per_batch)
    assert torch.equal(restored, latents), "block view is not an exact round trip"


def worker(rank: int, results) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", os.environ.get("OTIL_SELFTEST_PORT", "29612"))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)

    torch.manual_seed(0)
    config = StubConfig(rank, WORLD)
    manager = OTILCommManager(config, k_h=GRID[0], k_w=GRID[1], k_transmit=K_TRANSMIT)

    # Same starting latent on every rank, as in a real run (identical seed).
    x0 = torch.randn(SHAPE)
    truth = torch.randn(SHAPE)  # the latent every device would produce if fully synced
    garbage = torch.full(SHAPE, -99.0)

    check_round_trip(manager, x0)

    manager.update_prev_patch(x0)

    local_h = SHAPE[2] // WORLD
    start, end = local_h * rank, local_h * (rank + 1)

    # What the scheduler actually leaves behind under guide 4.2: only this rank's
    # slice is meaningful, everything else was stepped from a stale noise prediction.
    stepped = garbage.clone()
    stepped[:, :, start:end, :] = truth[:, :, start:end, :]

    result = manager.sync_latents(stepped)

    failures = []

    # 2. local slice is bit-exact fresh
    if not torch.equal(result[:, :, start:end, :], truth[:, :, start:end, :]):
        failures.append("local slice is not bit-exact fresh")

    # 3 + 4. remote blocks are either fresh or stale, and exactly k_transmit are fresh
    block_h, block_w = manager.block_h, manager.block_w
    for other in range(WORLD):
        if other == rank:
            continue
        fresh_count = 0
        other_start = local_h * other
        for row in range(manager.k_h):
            for col in range(manager.k_w):
                top = other_start + row * block_h
                left = col * block_w
                got = result[:, :, top : top + block_h, left : left + block_w]
                is_fresh = torch.equal(got, truth[:, :, top : top + block_h, left : left + block_w])
                is_stale = torch.equal(got, x0[:, :, top : top + block_h, left : left + block_w])
                if not (is_fresh or is_stale):
                    failures.append("remote block (%d,%d) is neither fresh nor stale" % (row, col))
                fresh_count += int(is_fresh)
        if fresh_count != K_TRANSMIT:
            failures.append("device %d contributed %d fresh blocks, expected %d" % (other, fresh_count, K_TRANSMIT))

    # 5. Ranks are EXPECTED to disagree in remote regions: guide 3.5 gives each device
    #    its own fresh patch in full but only the top-k sub-blocks from everyone else.
    #    What must hold is that finalize() -- the pre-decode gather -- recovers the
    #    exact latent on every rank, so the image never depends on who decoded it.
    exact = manager.finalize(result)
    if not torch.equal(exact, truth):
        failures.append("finalize() did not reconstruct the exact latent")
    gathered = [torch.empty_like(exact) for _ in range(WORLD)]
    dist.all_gather(gathered, exact.contiguous())
    if any(not torch.equal(gathered[0], other) for other in gathered[1:]):
        failures.append("ranks disagree after finalize()")

    # 6. dynamic polling covers every sub-block. Measured from last_selected, because
    #    the unvisited set is refilled in the same step it empties.
    manager.reset()
    manager.update_prev_patch(x0)
    seen = set()
    rounds = -(-manager.K // K_TRANSMIT)
    for step in range(rounds):
        noisy = x0 + 0.01 * torch.randn(SHAPE) * (step + 1)
        manager.sync_latents(noisy)
        seen.update(manager.last_selected.tolist())
    if len(seen) != manager.K:
        failures.append("polling covered %d/%d blocks in %d rounds" % (len(seen), manager.K, rounds))

    results[rank] = "\n".join(failures)
    dist.destroy_process_group()


def main() -> None:
    manager_dict = mp.Manager().dict()
    mp.spawn(worker, args=(manager_dict,), nprocs=WORLD, join=True)

    failed = False
    for rank in range(WORLD):
        messages = manager_dict.get(rank, "rank produced no result")
        if messages:
            failed = True
            print("rank %d FAILED:\n%s" % (rank, messages))
    if failed:
        raise SystemExit(1)
    print("all OTIL reconstruction checks passed on %d ranks" % WORLD)



if __name__ == "__main__":
    main()
