"""Runtime behaviour changes applied to an installed, unmodified distrifuser.

Three things the OTIL guide asks for are implemented here without editing upstream
sources, so distrifuser can be pip-installed straight from git:

1. GroupNorm statistics synchronisation while the rest of the layer communication
   stays off (Pitfall 3). Upstream's sync_gn mode also re-enables the conv/attention
   enqueue traffic, which is exactly what OTIL is trying to avoid.
2. Skipping the UNet noise-prediction all_gather (guide 4.2), via a shim installed
   over the module-level dist symbol in distri_sdxl_unet_pp.
3. Repairing the second classifier-free-guidance half of output_buffer, which guide
   4.2 leaves frozen at the last warmup step whenever split_batch is on.

The periodic layer-context refresh needs nothing here: unet.set_counter(0) already
drives every BaseModule onto its warmup / full-sync branch for one step.
"""

from __future__ import annotations

import torch
from torch import distributed as dist
from torch import nn

from distrifuser.models import distri_sdxl_unet_pp as _unet_module
from distrifuser.modules.pp.groupnorm import DistriGroupNorm

_gn_patched = False
_real_dist = None


# --------------------------------------------------------------------- GroupNorm --


def _otil_groupnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Upstream DistriGroupNorm.forward with one extra way into the synchronised path.

    Every branch is byte-identical to distrifuser except the condition marked below,
    which lets a run keep no_sync layer communication while still all_reducing the two
    scalars per group that decide slice brightness and contrast.
    """
    module = self.module
    assert isinstance(module, nn.GroupNorm)
    distri_config = self.distri_config

    if self.comm_manager is not None and self.comm_manager.handles is not None and self.idx is not None:
        if self.comm_manager.handles[self.idx] is not None:
            self.comm_manager.handles[self.idx].wait()
            self.comm_manager.handles[self.idx] = None

    assert x.ndim == 4
    n, c, h, w = x.shape
    num_groups = module.num_groups
    group_size = c // num_groups

    if distri_config.mode in ["stale_gn", "corrected_async_gn"]:
        if self.buffer_list is None:
            if self.comm_manager.buffer_list is None:
                n, c, h, w = x.shape
                self.idx = self.comm_manager.register_tensor(
                    shape=[2, n, num_groups, 1, 1, 1], torch_dtype=x.dtype, layer_type="gn"
                )
            else:
                self.buffer_list = self.comm_manager.get_buffer_list(self.idx)
        x = x.view([n, num_groups, group_size, h, w])
        x_mean = x.mean(dim=[2, 3, 4], keepdim=True)
        x2_mean = (x**2).mean(dim=[2, 3, 4], keepdim=True)
        slice_mean = torch.stack([x_mean, x2_mean], dim=0)

        if self.buffer_list is None:
            full_mean = slice_mean
        elif self.counter <= distri_config.warmup_steps:
            dist.all_gather(self.buffer_list, slice_mean, group=distri_config.batch_group, async_op=False)
            full_mean = sum(self.buffer_list) / distri_config.n_device_per_batch
        else:
            if distri_config.mode == "corrected_async_gn":
                correction = slice_mean - self.buffer_list[distri_config.split_idx()]
                full_mean = sum(self.buffer_list) / distri_config.n_device_per_batch + correction
            else:
                new_buffer_list = [buffer for buffer in self.buffer_list]
                new_buffer_list[distri_config.split_idx()] = slice_mean
                full_mean = sum(new_buffer_list) / distri_config.n_device_per_batch
            self.comm_manager.enqueue(self.idx, slice_mean)

        full_x_mean, full_x2_mean = full_mean[0], full_mean[1]
        var = full_x2_mean - full_x_mean**2
        if distri_config.mode == "corrected_async_gn":
            slice_x_mean, slice_x2_mean = slice_mean[0], slice_mean[1]
            slice_var = slice_x2_mean - slice_x_mean**2
            var = torch.where(var < 0, slice_var, var)

        num_elements = group_size * h * w
        var = var * (num_elements / (num_elements - 1))
        std = (var + module.eps).sqrt()
        output = (x - full_x_mean) / std
        output = output.view([n, c, h, w])
        if module.affine:
            output = output * module.weight.view([1, -1, 1, 1])
            output = output + module.bias.view([1, -1, 1, 1])
    else:
        if (
            self.counter <= distri_config.warmup_steps
            or distri_config.mode in ["sync_gn", "full_sync"]
            # OTIL addition: keep GroupNorm exact even under no_sync.
            or getattr(distri_config, "otil_gn_sync", False)
        ):
            x = x.view([n, num_groups, group_size, h, w])
            x_mean = x.mean(dim=[2, 3, 4], keepdim=True)
            x2_mean = (x**2).mean(dim=[2, 3, 4], keepdim=True)
            mean = torch.stack([x_mean, x2_mean], dim=0)
            dist.all_reduce(mean, op=dist.ReduceOp.SUM, group=distri_config.batch_group)
            mean = mean / distri_config.n_device_per_batch
            x_mean = mean[0]
            x2_mean = mean[1]
            var = x2_mean - x_mean**2
            num_elements = group_size * h * w
            var = var * (num_elements / (num_elements - 1))
            std = (var + module.eps).sqrt()
            output = (x - x_mean) / std
            output = output.view([n, c, h, w])
            if module.affine:
                output = output * module.weight.view([1, -1, 1, 1])
                output = output + module.bias.view([1, -1, 1, 1])
        elif distri_config.mode in ["separate_gn", "no_sync"]:
            output = module(x)
        else:
            raise NotImplementedError
    self.counter += 1
    return output


def patch_groupnorm_sync() -> None:
    """Install the GroupNorm forward above. Idempotent."""
    global _gn_patched
    if _gn_patched:
        return
    DistriGroupNorm.forward = _otil_groupnorm_forward
    _gn_patched = True


# ------------------------------------------------------- noise-prediction gather --


class _NoisePredGatherShim:
    """Stands in for the dist module inside distri_sdxl_unet_pp.

    Guide 4.2: once warmup is over the UNet must not all_gather its noise prediction.
    Writing only the local entry of buffer_list leaves the downstream torch.cat
    reproducing exactly the guide's semantics -- local slice fresh, remote slices
    frozen -- without touching upstream code.

    Everything other than all_gather is forwarded to the real torch.distributed.
    """

    def __init__(self, real_dist, unet, distri_config):
        self._real_dist = real_dist
        self._unet = unet
        self._config = distri_config

    def __getattr__(self, name):
        # Guarded lookup: a bare getattr(self._real_dist, ...) would recurse forever if
        # anything touched an attribute before __init__ finished.
        real = self.__dict__.get("_real_dist")
        if real is None:
            raise AttributeError(name)
        return getattr(real, name)

    def all_gather(self, tensor_list, tensor, group=None, async_op=False):
        config = self._config
        if self._unet.counter <= config.warmup_steps:
            # Warmup, and every periodic refresh step, still need the real collective:
            # they are what initialises and later re-freshens the spatial buffers.
            return self._real_dist.all_gather(tensor_list, tensor, group=group, async_op=async_op)
        # buffer_list is indexed by global rank here (upstream passes no group).
        tensor_list[config.rank].copy_(tensor)
        return None


def install_noise_gather_shim(unet, distri_config) -> None:
    global _real_dist
    if _real_dist is None:
        _real_dist = _unet_module.dist
    _unet_module.dist = _NoisePredGatherShim(_real_dist, unet, distri_config)


def remove_noise_gather_shim() -> None:
    global _real_dist
    if _real_dist is not None:
        _unet_module.dist = _real_dist
        _real_dist = None


# ------------------------------------------------------ classifier-free guidance --


def install_cfg_repair_hook(unet, distri_config):
    """Refresh the other CFG half of output_buffer after each post-warmup forward.

    With split_batch on, DistriConfig gives a 2-way batch split crossed with an
    n-way patch split, and output_buffer holds both the conditional and the
    unconditional noise prediction. Guide 4.2 writes only the local spatial slice of
    the local batch half, so the other half stays at whatever warmup left there and
    the pipeline then computes uncond + scale * (text - uncond) against stale data.

    The two ranks owning the same spatial slice in opposite batch halves are exactly
    distri_config.split_group, so one all_gather of the local slice (about 64 KB)
    repairs both halves. Returns the hook handle, or None if the run does not need it.
    """
    config = distri_config
    if not (config.do_classifier_free_guidance and config.split_batch and config.world_size >= 2):
        return None
    if config.split_group is None:
        return None

    # Pre-allocate rather than allocating on first call. Under CUDA graph capture a
    # lazy allocation would come from the graph's private memory pool, and the second
    # graph would then reuse a buffer owned by the first one. The shape is known up
    # front: one CFG half of this rank's spatial slice of the latent.
    n = config.n_device_per_batch
    slice_shape = (1, unet.config.out_channels, (config.height // 8) // n, config.width // 8)
    dtype = next(unet.parameters()).dtype
    state = {"buffers": [torch.empty(slice_shape, device=config.device, dtype=dtype) for _ in range(2)]}

    def _hook(module, args, output):
        # forward() increments counter on the way out, so the value seen during the
        # forward pass was counter - 1. Skip while that value was still within warmup,
        # since then the real all_gather already filled both halves.
        if module.counter <= config.warmup_steps + 1:
            return output
        buffer = module.output_buffer
        if buffer is None or buffer.shape[0] != 2:
            return output

        n = config.n_device_per_batch
        local_h = buffer.shape[2] // n
        idx = config.split_idx()
        start, end = local_h * idx, local_h * (idx + 1)
        batch_idx = config.batch_idx()

        mine = buffer[batch_idx : batch_idx + 1, :, start:end, :].contiguous()
        if state["buffers"] is None or state["buffers"][0].shape != mine.shape:
            state["buffers"] = [torch.empty_like(mine) for _ in range(2)]
        dist.all_gather(state["buffers"], mine, group=config.split_group)

        # split_group was built as [s, s + world_size // 2]; batch_idx() makes the
        # first of those the unconditional half and the second the conditional half.
        buffer[0:1, :, start:end, :].copy_(state["buffers"][0])
        buffer[1:2, :, start:end, :].copy_(state["buffers"][1])
        return output

    return unet.register_forward_hook(_hook)


# ------------------------------------------------------------------ entry point --


def apply(unet, distri_config, otil_config):
    """Apply everything a given preset needs. Call before DistriSDXLPipeline.prepare()
    so that CUDA graph capture, if enabled, records the final code."""
    setattr(distri_config, "otil_gn_sync", bool(otil_config.gn_sync))
    patch_groupnorm_sync()

    handle = None
    if otil_config.noise_gather == "skip" and distri_config.n_device_per_batch > 1:
        install_noise_gather_shim(unet, distri_config)
        if otil_config.cfg_repair:
            handle = install_cfg_repair_hook(unet, distri_config)
    return handle
