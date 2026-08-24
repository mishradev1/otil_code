"""Self-test for the OTIL step scheduler. Pure Python, no torch, no GPU.

Simulates the denoising loop exactly as diffusers drives it -- forward reads the
counter, forward increments it, then callback_on_step_end runs -- and asserts the
counter every UNet forward actually observes.

  python scripts/selftest_schedule.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from otil.schedule import FINALIZE, NONE, REBASELINE, SYNC, StepScheduler  # noqa: E402


def simulate(total_steps: int, warmup_steps: int, latent_sync: bool, refresh_every: int):
    scheduler = StepScheduler(warmup_steps, latent_sync, refresh_every)
    scheduler.begin()

    counter = 0  # pipeline.__call__ does unet.set_counter(0)
    seen, actions = [], []
    for step in range(total_steps):
        seen.append(counter)  # what DistriUNetPP.forward branches on
        counter += 1  # forward() increments on the way out

        decision = scheduler.on_step_end(step, total_steps)
        if decision.restore_counter >= 0:
            counter = decision.restore_counter
        actions.append(decision.action)
        if decision.start_refresh:
            counter = 0
    return seen, actions


def check(label, condition, failures):
    if not condition:
        failures.append(label)


def main() -> None:
    failures = []
    total, warmup = 20, 4

    # --- guide preset: no refresh, so the counter must be the plain step index -----
    seen, actions = simulate(total, warmup, latent_sync=True, refresh_every=0)
    check("guide: counter must equal step index", seen == list(range(total)), failures)
    # Guide 4.3 syncs once the UNet has stopped gathering: steps 0..4 baseline, 5+ sync.
    expected = [REBASELINE] * 5 + [SYNC] * 14 + [FINALIZE]
    check("guide: action sequence %s" % actions, actions == expected, failures)

    # --- otil preset: refresh every 8 --------------------------------------------
    seen, actions = simulate(total, warmup, latent_sync=True, refresh_every=8)
    refresh_steps = [i for i, value in enumerate(seen) if value == 0 and i > 0]
    check("otil: refresh must land on steps 8 and 16, got %s" % refresh_steps, refresh_steps == [8, 16], failures)
    check("otil: counter restored after refresh (step 9)", seen[9] == 9, failures)
    check("otil: counter restored after refresh (step 17)", seen[17] == 17, failures)
    check("otil: no step outside warmup sees a warmup counter",
          all(seen[i] > warmup for i in range(warmup + 1, total) if i not in (8, 16)), failures)
    # A refresh step produces an exact latent, so the next callback must re-baseline
    # rather than fold it into the running approximation.
    check("otil: step 8 re-baselines, got %s" % actions[8], actions[8] == REBASELINE, failures)
    check("otil: step 16 re-baselines, got %s" % actions[16], actions[16] == REBASELINE, failures)
    check("otil: step 7 still syncs", actions[7] == SYNC, failures)
    check("otil: last step finalizes", actions[-1] == FINALIZE, failures)

    # --- balanced preset: refresh only, no latent sync ---------------------------
    seen, actions = simulate(total, warmup, latent_sync=False, refresh_every=8)
    check("balanced: refresh still fires", [i for i, v in enumerate(seen) if v == 0 and i > 0] == [8, 16], failures)
    check("balanced: no latent action except the final gather",
          set(actions[:-1]) == {NONE} and actions[-1] == FINALIZE, failures)

    # --- refresh must never collide with warmup ----------------------------------
    seen, _ = simulate(20, 8, latent_sync=True, refresh_every=4)
    check("refresh never scheduled inside warmup",
          all(seen[i] == i for i in range(9)), failures)

    # --- a refresh landing on the final step must still finalize -----------------
    _, actions = simulate(17, 4, latent_sync=True, refresh_every=8)
    check("final step finalizes even when it is a refresh step", actions[-1] == FINALIZE, failures)

    if failures:
        for failure in failures:
            print("FAIL: %s" % failure)
        raise SystemExit(1)
    print("all step scheduler checks passed")


if __name__ == "__main__":
    main()
