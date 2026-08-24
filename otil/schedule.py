"""Per-step decision logic for an OTIL denoising loop.

Kept free of torch and distrifuser imports so it can be tested on its own -- this is
the part with real state in it. Two things interleave here and neither is obvious:

  * The periodic layer-context refresh works by forcing unet.set_counter(0), which
    drives every DistriConv2dPP / DistriSelfAttentionPP / DistriGroupNorm onto its
    warmup branch for one step and re-gathers the halo and KV buffers that would
    otherwise stay frozen at warmup step 4. The counter then has to be put back, or
    every later step would think it was still in warmup.

  * Because the counter is perturbed, the OTIL sync cannot key off unet.counter the
    way the guide's snippet does. The logical step index is used instead; the two
    agree whenever no refresh is in play, so guide semantics are unchanged.

  * The step right after a refresh sees a globally exact latent, so OTIL has to
    re-baseline its stale memory rather than fold the exact latent into the previous
    approximation.
"""

from __future__ import annotations

from dataclasses import dataclass

FINALIZE = "finalize"
SYNC = "sync"
REBASELINE = "rebaseline"
NONE = "none"


@dataclass
class StepDecision:
    # If set, call unet.set_counter(this) before anything else.
    restore_counter: int = -1
    # What OTIL should do with the latent this step.
    action: str = NONE
    # If true, call unet.set_counter(0) so the next step runs fully synchronised.
    start_refresh: bool = False


class StepScheduler:
    def __init__(self, warmup_steps: int, latent_sync: bool, refresh_every: int):
        self.warmup_steps = warmup_steps
        self.latent_sync = latent_sync
        self.refresh_every = refresh_every
        self._pending_restore = False

    def begin(self) -> None:
        self._pending_restore = False

    def on_step_end(self, step: int, total_steps: int) -> StepDecision:
        decision = StepDecision()

        refreshed = self._pending_restore
        if refreshed:
            # The step that just ran had its counter forced to 0. After step i the
            # natural counter is i + 1.
            decision.restore_counter = step + 1
            self._pending_restore = False

        if step >= total_steps - 1:
            decision.action = FINALIZE
            return decision

        if self.latent_sync:
            if refreshed or step + 1 <= self.warmup_steps + 1:
                decision.action = REBASELINE
            else:
                decision.action = SYNC

        upcoming = step + 1
        if self.refresh_every > 0 and upcoming > self.warmup_steps and upcoming % self.refresh_every == 0:
            decision.start_refresh = True
            self._pending_restore = True

        return decision
