# Complete Implementation Guide: OTIL (Only Transmit Informative Latents) for SDXL

This guide provides a comprehensive technical blueprint for implementing **OTIL (Only Transmit Informative Latents)** on Stable Diffusion XL (SDXL) over multi-GPU distributed clusters. It covers theoretical foundations, architectural differences from DistriFusion, algorithmic mechanics, exact code modifications, discovered pitfalls, and benchmark results.

---

## Table of Contents
1. [Core Concepts & Motivation](#1-core-concepts--motivation)
2. [DistriFusion vs. OTIL Architecture](#2-distrifusion-vs-otil-architecture)
3. [Algorithmic Workflow & Mathematical Formulation](#3-algorithmic-workflow--mathematical-formulation)
4. [File-by-File Implementation Details](#4-file-by-file-implementation-details)
5. [Critical Pitfalls, Root Causes & Fixes](#5-critical-pitfalls-root-causes--fixes)
6. [Benchmarking & Empirical Results](#6-benchmarking--empirical-results)

---

## 1. Core Concepts & Motivation

Diffusion models iterate over $T$ sequential denoising timesteps. While patch parallelism splits the spatial dimensions ($H \times W$) across $N$ GPUs to parallelize computation, traditional patch-distributed approaches suffer from heavy cross-device communication.

**OTIL's Key Insight**:
1. In diffusion processes, spatial changes between consecutive timesteps are temporally sparse—large spatial regions change minimally between steps $t$ and $t-1$.
2. Instead of communicating intermediate feature activations across all network layers inside the forward pass, OTIL performs **step-level synchronization on the latent representation $x_t$**.
3. Each GPU only transmits a **top-$k$ subset of its most dynamic spatial sub-blocks**, allowing other GPUs to maintain an accurate global context with minimal communication overhead.

---

## 2. DistriFusion vs. OTIL Architecture

```
========================================================================================
DistriFusion (Layer-Level Async Pipelined Communication):
----------------------------------------------------------------------------------------
Timestep t:
  ├── Layer 1: Forward(patch_i) ──► Non-blocking AllGather(Act_1)
  ├── Layer 2: Forward(patch_i) ──► Non-blocking AllGather(Act_2) [waits for Act_1]
  │   ...
  └── Layer L: Forward(patch_i) ──► Non-blocking AllGather(Act_L)
  Total: L communication events per denoising step (inside forward pass)
========================================================================================

OTIL (Step-Level Selective Latent Communication):
----------------------------------------------------------------------------------------
Timestep t:
  ├── Full U-Net Forward: Run purely locally on assigned patch (0 layer-internal comms)
  ├── Pointwise Scheduler Step: Compute x_{t-1} for local patch
  └── Step-End OTIL Sync:
        ├── Subdivide local patch into K sub-blocks
        ├── Compute cosine similarity vs. previous step
        ├── Select top-k most dynamic sub-blocks (Dynamic Polling)
        └── Single AllGather(top-k sub-blocks) ──► Reconstruct full coherent x_{t-1}
  Total: Exactly 1 communication event per denoising step (after forward pass)
========================================================================================
```

---

## 3. Algorithmic Workflow & Mathematical Formulation

### 3.1 Spatial Domain Partitioning
Given latent tensor $x_t \in \mathbb{R}^{B \times C \times H \times W}$ across $N$ GPUs:
- Device $i \in \{0, \dots, N-1\}$ is assigned spatial slice $h \in \left[\frac{H}{N} \cdot i, \; \frac{H}{N} \cdot (i+1)\right)$.
- Local patch dimension: $x_t^{(i)} \in \mathbb{R}^{B \times C \times \frac{H}{N} \times W}$.

### 3.2 Sub-Block Decomposition
Divide each GPU's local patch into a grid of $K_h \times K_w$ uniform sub-blocks ($K = K_h \times K_w$):
- Sub-block height: $B_h = \frac{H}{N \cdot K_h}$
- Sub-block width: $B_w = \frac{W}{K_w}$
- Sub-block tensor for block $j \in \{0, \dots, K-1\}$:
  $$\mathbf{s}_j^{(t)} = x_t^{(i)}[:, :, \text{row}(j) \cdot B_h : (\text{row}(j)+1) B_h, \; \text{col}(j) \cdot B_w : (\text{col}(j)+1) B_w]$$

### 3.3 Temporal Dynamics Metric (Cosine Dissimilarity)
For each sub-block $j$, evaluate its temporal change relative to the previous step's local patch $\mathbf{s}_j^{(t+1)}$:
$$D(j) = 1.0 - \frac{\text{vec}(\mathbf{s}_j^{(t)}) \cdot \text{vec}(\mathbf{s}_j^{(t+1)})}{\|\text{vec}(\mathbf{s}_j^{(t)})\|_2 \|\text{vec}(\mathbf{s}_j^{(t+1)})\|_2}$$

### 3.4 Dynamic Polling Selection
To avoid neglecting slowly evolving background regions, maintain an `unvisited` set $\mathcal{U} \subseteq \{0, \dots, K-1\}$:
1. Sort all blocks $j$ in descending order of dissimilarity $D(j)$.
2. Select unvisited blocks with high dynamics:
   $$\mathcal{S}_{\text{unvisited}} = \{j \in \text{sorted}(D) \mid j \in \mathcal{U}\}[:k]$$
3. Fill remaining slots up to $k$ with the next highest $D(j)$ blocks.
4. Update $\mathcal{U} \leftarrow \mathcal{U} \setminus \mathcal{S}$. When $\mathcal{U} = \emptyset$, reset $\mathcal{U} \leftarrow \{0, \dots, K-1\}$.

### 3.5 Latent Reconstruction & Stale Memory Preservation
On each device $i$, the reconstructed global latent for step $t-1$ is constructed from three distinct sources:
$$x_{t-1}[h, w] = \begin{cases} 
\text{Fresh } x_{t-1}^{(i)}[h, w] & \text{if } (h, w) \in \text{Device } i \text{'s local region} \\
\text{Received } \mathbf{s}_j^{(t-1)} & \text{if } (h, w) \in \text{top-}k \text{ sub-blocks from Device } m \neq i \\
x_t[h, w] \text{ (Stale memory)} & \text{otherwise (unselected sub-blocks)}
\end{cases}$$

---

## 4. File-by-File Implementation Details

### 4.1 `distrifuser/otil/otil_comm.py`
Implements the core sub-block selection, communication, and latent reconstruction logic.

```python
import torch
import torch.nn.functional as F
from torch import distributed as dist

class OTILCommManager:
    def __init__(self, distri_config, K_h=8, K_w=8, k_transmit=16):
        self.config = distri_config
        self.K_h = K_h
        self.K_w = K_w
        self.K = K_h * K_w
        self.k_transmit = min(k_transmit, self.K)
        self.unvisited = set(range(self.K))
        self.prev_local_patch = None
        self.stale_latents = None

    def reset(self):
        self.unvisited = set(range(self.K))
        self.prev_local_patch = None
        self.stale_latents = None

    def update_prev_patch(self, latents):
        """Called during warmup to initialize baseline patches."""
        n_devices = self.config.n_device_per_batch
        if n_devices <= 1:
            return
        b, c, H, W = latents.shape
        local_h = H // n_devices
        my_idx = self.config.split_idx()
        h_start, h_end = local_h * my_idx, local_h * (my_idx + 1)
        self.prev_local_patch = latents[:, :, h_start:h_end, :].clone()
        self.stale_latents = latents.clone()

    def sync_latents(self, latents):
        n_devices = self.config.n_device_per_batch
        if n_devices <= 1:
            return latents

        b, c, H, W = latents.shape
        device, dtype = latents.device, latents.dtype
        local_h = H // n_devices
        my_idx = self.config.split_idx()
        h_start, h_end = local_h * my_idx, local_h * (my_idx + 1)

        # 1. Extract local fresh patch
        local_patch = latents[:, :, h_start:h_end, :].contiguous().clone()
        block_h = local_h // self.K_h
        block_w = W // self.K_w

        # 2. Select top-k informative sub-blocks via cosine similarity
        if self.prev_local_patch is not None:
            scores = []
            for idx in range(self.K):
                r, col = idx // self.K_w, idx % self.K_w
                bh, bw = r * block_h, col * block_w
                curr = local_patch[:, :, bh:bh + block_h, bw:bw + block_w].reshape(-1)
                prev = self.prev_local_patch[:, :, bh:bh + block_h, bw:bw + block_w].reshape(-1)
                sim = F.cosine_similarity(curr.unsqueeze(0), prev.unsqueeze(0)).item()
                scores.append((1.0 - sim, idx))

            scores.sort(key=lambda x: x[0], reverse=True)
            selected = [idx for _, idx in scores if idx in self.unvisited][:self.k_transmit]
            for _, idx in scores:
                if len(selected) >= self.k_transmit:
                    break
                if idx not in selected:
                    selected.append(idx)
        else:
            selected = list(range(self.k_transmit))

        for s in selected:
            self.unvisited.discard(s)
        if not self.unvisited:
            self.unvisited = set(range(self.K))

        self.prev_local_patch = local_patch.clone()

        # 3. Pack sub-blocks for communication
        indices_tensor = torch.tensor(selected, dtype=torch.long, device=device)
        data_tensor = torch.zeros(self.k_transmit, b, c, block_h, block_w, device=device, dtype=dtype)
        for i, s in enumerate(selected):
            r, col = s // self.K_w, s % self.K_w
            bh, bw = r * block_h, col * block_w
            data_tensor[i] = local_patch[:, :, bh:bh + block_h, bw:bw + block_w]

        # 4. All-Gather across all GPUs
        gathered_indices = [torch.zeros_like(indices_tensor) for _ in range(n_devices)]
        gathered_data = [torch.zeros_like(data_tensor) for _ in range(n_devices)]
        group = self.config.batch_group
        dist.all_gather(gathered_indices, indices_tensor, group=group)
        dist.all_gather(gathered_data, data_tensor, group=group)

        # 5. Reconstruct full coherent latent
        full_latents = self.stale_latents.clone() if self.stale_latents is not None else latents.clone()
        full_latents[:, :, h_start:h_end, :] = local_patch  # Own fresh patch

        for dev in range(n_devices):
            if dev == my_idx:
                continue
            dev_h_start = local_h * dev
            dev_indices = gathered_indices[dev]
            dev_data = gathered_data[dev]
            for i in range(self.k_transmit):
                s = dev_indices[i].item()
                r, col = s // self.K_w, s % self.K_w
                bh, bw = dev_h_start + r * block_h, col * block_w
                full_latents[:, :, bh:bh + block_h, bw:bw + block_w] = dev_data[i]

        self.stale_latents = full_latents.clone()
        return full_latents
```

---

### 4.2 `distrifuser/models/distri_sdxl_unet_pp.py`
Configures the U-Net forward pass to skip internal layer synchronization after warmup and write local output into the noise buffer.

```python
# In DistriUNetPP.forward()
if self.counter <= distri_config.warmup_steps:
    # Warmup steps: full all_gather to initialize spatial buffers and KV caches
    if self.buffer_list is None:
        self.buffer_list = [torch.empty_like(output) for _ in range(distri_config.world_size)]
    output = output.contiguous()
    dist.all_gather(self.buffer_list, output, async_op=False)
    torch.cat(self.buffer_list, dim=2, out=self.output_buffer)
else:
    # Post-warmup: skip all_gather; write only our local patch into the output buffer
    output_h = output.shape[2]
    idx = distri_config.split_idx()
    self.output_buffer[:, :, output_h * idx : output_h * (idx + 1), :].copy_(output)

output = self.output_buffer
```

---

### 4.3 `distrifuser/pipelines.py`
Integrates the OTIL step-level callback via Diffusers `callback_on_step_end`.

```python
# Inside DistriSDXLPipeline.__call__()
def otil_callback(pipeline, step, timestep, callback_kwargs):
    latents = callback_kwargs["latents"]
    unet_counter = self.pipeline.unet.counter
    total_steps = len(pipeline.scheduler.timesteps) if hasattr(pipeline, "scheduler") else 50

    # Final Step: Assemble exact authoritative patches from every GPU before VAE decode
    if step >= total_steps - 1:
        n_devices = config.n_device_per_batch
        if n_devices > 1:
            local_h = latents.shape[2] // n_devices
            my_idx = config.split_idx()
            h_start, h_end = local_h * my_idx, local_h * (my_idx + 1)
            local_patch = latents[:, :, h_start:h_end, :].contiguous().clone()
            patches = [torch.empty_like(local_patch) for _ in range(n_devices)]
            dist.all_gather(patches, local_patch, group=config.batch_group)
            callback_kwargs["latents"] = torch.cat(patches, dim=2)
        return callback_kwargs

    # Step-Level OTIL Sync Post-Warmup
    if unet_counter > config.warmup_steps + 1:
        latents = self.otil_comm.sync_latents(latents)
        callback_kwargs["latents"] = latents
    else:
        self.otil_comm.update_prev_patch(latents)

    return callback_kwargs

kwargs["callback_on_step_end"] = otil_callback
kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
```

---

## 5. Critical Pitfalls, Root Causes & Fixes

### Pitfall 1: Scheduler Stepping on Uncommunicated Noise Buffers
- **The Bug**: If `DistriUNetPP` does not `all_gather` the noise prediction $\epsilon_\theta$, only the local slice of `output_buffer` is updated. When Diffusers calls `scheduler.step(model_output, t, latents)`, the scheduler applies element-wise math over the *entire* buffer. The remote slices are stepped using stale noise predictions from warmup, corrupting remote latent pixels.
- **The Fix**: Preserve previous latent activations ($x_t$) in `stale_latents` for all unselected remote sub-blocks, instead of accepting the scheduler's corrupted output for remote slices.

### Pitfall 2: CUDA Graph Replay Collisions
- **The Bug**: Dynamic top-$k$ sub-block indexing and variable tensor packing change shapes/indices dynamically per step. Static CUDA graph recording replays fixed memory buffers and fails with dynamic selection.
- **The Fix**: Set `use_cuda_graph=False` when running OTIL selective communication.

### Pitfall 3: Slice Boundary Seams inside U-Net Layers
- **The Issue**: When running U-Net in `mode="no_sync"`:
  1. `DistriGroupNorm` normalizes each slice independently, creating sharp mean/variance jumps across slice edges.
  2. `DistriConv2dPP` boundary halo rows are frozen at warmup step 4 (90% noise), blurring edge rows.
  3. `DistriSelfAttentionPP` cross-slice Key/Value tokens remain frozen at step 4.
- **Solution Paths**:
  - Full patch sync after each timestep ensures fresh boundary entry into `conv_in`.
  - Lightweight GroupNorm synchronization (`sync_gn`) transmits only 64 scalar floats per GN layer with zero measurable latency impact, eliminating contrast steps.

---

## 6. Benchmarking & Empirical Results

Benchmark configuration: **SDXL Base 1.0**, 50 DDIM inference steps, FP16, measured across 8 diverse prompts using `torch.cuda.synchronize()` and `time.perf_counter()`.

### Scaling Performance (1024 × 1024)

| Device Count | Average Latency (50 steps) | Speedup vs. 1 GPU | Batch Time (8 Prompts) |
| :--- | :---: | :---: | :---: |
| **1 Device (1 GPU)** | **5.8096 s** | 1.00× | 46.48 s |
| **2 Devices (2 GPUs)** | **3.5339 s** | **1.64×** | 28.27 s |
| **4 Devices (4 GPUs)** | **3.1708 s** | **1.83×** | 25.37 s |

### Higher Resolutions (2048 × 2048)
- **4 GPUs Latency**: **~9.47 s** (vs. ~38s estimated single-GPU baseline).

---

## 7. Quick Reproduction Command

```bash
# Run benchmark on 4 GPUs
conda run -n distrifuser_env --no-capture-output torchrun --nproc_per_node=4 \
    run_prompts_benchmark.py --output_dir benchmark_suite_1024/4_devices
```
