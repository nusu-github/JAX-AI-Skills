# Low-Level Kernels: `jax.pallas`, NVIDIA CuTe DSL, and `jax.ffi`

Use low-level hardware-direct programming only after **XProf** or **`nsys-jax`** confirms an unfixable bottleneck in XLA/Shardy and no **Tokamax** or **Qwix** drop-in operator fits.

## 1. Choosing the Right Low-Level Layer

| Layer | Target Hardware | Authoring Model | Key Strength | AD & Multi-Device Composition |
| :--- | :--- | :--- | :--- | :--- |
| **`jax.pallas` (TPU)** | TPU TensorCore & SparseCore | Python `Ref` + `BlockSpec` + DMA | Explicit `VMEM`/`SMEM` pipelining + SparseCore irregular gather/scatter | `pl.kernel` + `jax.shard_map`; pair with `@jax.custom_vjp` |
| **`jax.pallas` (GPU)** | NVIDIA Ampere/Hopper/Blackwell | Mosaic GPU (`jax.pallas.mosaic_gpu`) | TMA async copies, warp specialization, 2CTA Blackwell MMA | Composes with `jax.jit` / `jax.shard_map` (Mosaic GPU APIs evolve fast) |
| **Pallas Fuser** | TPU (`jax.pallas.fuser`) | `@fuser.fuse` / `@fuser.fusible` | Folds JAX prologues/epilogues into VMEM tiles with zero HBM round-trips | Forward fusion; wrap fwd+bwd in `@jax.custom_vjp` |
| **NVIDIA CuTe DSL** | NVIDIA SM 8.0+ (CUDA 12.9-13.x) | Python `@cute.kernel` / `@cute.jit` | Full CUTLASS 4.4+ (`nvidia-cutlass-dsl 4.9+`) layouts, TMA/WGMMA, SM100 MMA | `cutlass.jax.cutlass_call` supports `@jax.jit`, `jax.shard_map`, `jax.vmap`, `jax.export` |
| **NVIDIA Warp** | CPU & NVIDIA GPU (`warp-lang 1.20+`) | Python `@wp.kernel` -> `wp.jax_kernel` / `wp.jax_callable` | Differentiable physics, geometry, spatial queries & simulation kernels via `jax.ffi` | Composes with `@jax.jit`, `vmap`, `lax.scan`, `jax.shard_map`, and reverse-mode AD (*never use removed `wp.jax_experimental`*) |
| **`jax.ffi` / `jax.executor`** | CPU, NVIDIA/AMD/Intel GPU, TPU | C++ / CUDA (`xla/ffi/api/ffi.h`) & GPU Thunks | Zero-rewrite integration of C++/CUDA kernels & XLA GPU `ThunkExecutor` splicing | Pair `ffi_call` with `@jax.custom_vjp`/`@jax.custom_jvp` (or experimental `jax.experimental.hijax.HiPrim`) + `jax.shard_map` |

---

## 2. `jax.pallas` (Top-Level in JAX `0.12.1+`; `pallas.triton` Removed in `0.12.2`)

Pallas (`tpu`, `tpu_sc`, `mosaic_gpu`, `fuser`) lives at top-level `jax.pallas` (moved from `jax.experimental.pallas` in `0.12.1`; `jax.experimental.pallas.triton` and `jaxlib.triton` MLIR bindings were removed in `0.12.2`). **`jax.experimental.pallas.ops` stayed under `jax.experimental.pallas`** (`jax.pallas.ops` does **not** exist).

```python
import jax
import jax.numpy as jnp
from jax import pallas as pl
from jax.pallas import tpu as pltpu
from jax.pallas import tpu_sc as plsc
from jax.pallas import mosaic_gpu as plgpu
from jax.pallas import fuser
```

### 2.1 TPU TensorCore Pipelining (`pl.kernel` + `pltpu.emit_pipeline`)

For TensorCore workloads, overlap HBM <-> VMEM DMA transfers with MXU/VPU compute using `pltpu.emit_pipeline`. Prefer explicit `PipelineStep` arguments over deprecated implicit `pl.program_id()` calls in `emit_pipeline`:

```python
def add_pipeline_body(step, x_vmem, y_vmem, out_vmem):
  del step  # PipelineStep carries step.index when index-dependent logic is needed
  out_vmem[...] = x_vmem[...] + y_vmem[...]

@jax.jit
def pallas_add(x: jax.Array, y: jax.Array) -> jax.Array:
  # 128x128 matches TPU MXU lane geometry and fits double-buffered VMEM; smaller wastes MXU, larger risks VMEM OOM (J-DOCUMENTED-MAGIC).
  bm, bn = 128, 128
  grid = (x.shape[0] // bm, x.shape[1] // bn)
  spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))

  def body(x_hbm, y_hbm, out_hbm):
    pltpu.emit_pipeline(
        add_pipeline_body,
        grid=grid,
        in_specs=(spec, spec),
        out_specs=(spec,),
        core_axis_name="core",
        dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL),
        _explicit_indices=True,
    )(x_hbm, y_hbm, out_hbm)

  return pl.kernel(
      body,
      out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
      mesh=pltpu.TensorCoreMesh(axis_name="core"),
  )(x, y)
```

> **Document Hardware-Coupled Constants (`J-DOCUMENTED-MAGIC`)**: Every Pallas `block_shape` / VMEM tile size, `XLA_FLAGS` override (e.g., `--xla_gpu_enable_command_buffer`), and quantization epsilon/scale must carry a brief comment explaining *why* the value matches hardware/numerical limits and *what breaks* (VMEM spill, alignment trap, or underflow) if changed (see [jax-engineering-principles.md](../../jax-advisor/references/jax-engineering-principles.md)).

### 2.2 TPU SparseCore Programming (`jax.pallas.tpu_sc`)

SparseCores (4/chip on `v5p`, 2/chip on `v6e`, 2/chip [4 phys] on `TPU7x`, retained on **`TPU 8t`**, and **retired/replaced by CAE on `TPU 8i`**; 16 independent vector subcores per SparseCore; SIMD lanes; per-subcore `pltpu.VMEM`, shared `pltpu.VMEM_SHARED`, and `pltpu.SMEM`) accelerate workloads that stall TensorCores:
- Irregular **gather / scatter** (`sync_copy(data_hbm.at[indices_vmem], out_vmem)`), sorting, unique, histograms, and ragged reductions.
- Query hardware capabilities dynamically via `sc_info = pltpu.get_tpu_info().sparse_core`.

```python
sc_info = pltpu.get_tpu_info().sparse_core
vector_mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")

@jax.jit
def sc_gather(table: jax.Array, indices: jax.Array) -> jax.Array:
  # indices shaped (1, total_idx) with total_idx divisible by window * num_subcores
  window = 128
  n_idx = indices.shape[1]

  @pl.kernel(
      out_type=jax.ShapeDtypeStruct((n_idx, table.shape[1]), table.dtype),
      mesh=vector_mesh,
  )
  def kernel(table_hbm, idx_hbm, out_hbm):
    def body(step, idx_vmem, out_vmem):
      del step
      pltpu.sync_copy(table_hbm.at[idx_vmem.at[0]], out_vmem)  # Hardware gather

    pltpu.emit_pipeline(
        body,
        grid=(n_idx // window,),
        in_specs=[pl.BlockSpec((1, window), index_map=lambda i: (0, i))],
        out_specs=[pl.BlockSpec((window, table.shape[1]), index_map=lambda i: (i, 0))],
        core_axis_name="subcore",
        dimension_semantics=(pltpu.PARALLEL,),
        _explicit_indices=True,
    )(idx_hbm, out_hbm)

  return kernel(table, indices)
```

**SparseCore Engineering Rules**:
1. **Push vs. Pull Stream Semaphores**: On `VectorSubcoreMesh`, push streams (`VMEM -> HBM / VMEM_SHARED / SMEM`) track only source reads via `src_sem` (`copy.wait_read()`); pass `sem=None` and call `copy.wait_write()` to fence destination writes. Pull streams (`HBM -> VMEM`) track destination writes via `sem` directly.
2. **Zero-Copy Shared VMEM Slicing**: On hardware with `pltpu.VMEM_SHARED` (e.g., Ironwood / `TPU 8t`), DMA into `VMEM_SHARED` (minormost dim = `num_subcores * stripe_size`) and call `plsc.slice_subcore_vmem_from_shared(shared_ref)` flanked by `plsc.subcore_barrier()`. *(Note: `TPU 8i` retired SparseCore in favor of CAE.)*
3. **Overlap TensorCore & SparseCore**: Place TensorCore and SparseCore kernels in the same `@jax.jit` function; XLA schedules them concurrently when data dependencies allow.
4. **High-Level SparseCore Embedding Tables (`jax-ml/jax-tpu-embedding`, `0.2.0+`)**: Before writing raw `tpu_sc` Pallas kernels for DLRM/recommender embedding tables on `v5p`/`v6e`/`TPU7x`/`8t`, check **`pip install jax-tpu-embedding`** (**`SPAX`** SparseCore v2 API + host CSR input preprocessing; inspect `fetch_jax_docs.py --source jax-tpu-embedding-agents` — note its codebase avoids `jax.Array | jax.sharding.Sharding` union annotations and tracks experimental Python `3.14t` compatibility).

### 2.3 Pallas Fuser API (`jax.pallas.fuser`)

By default, Pallas kernels read/write HBM `Ref`s, causing extra HBM traffic for surrounding elementwise ops or norms. The Fuser API folds JAX prologues/epilogues directly into VMEM tiles:
- **User side**: Decorate with `@fuser.fuse` (or `@tokamax.ops.op_fusion.fuse` when wrapping Tokamax ops like `ragged_dot(..., implementation="mosaic_tpu_v2")`). Only **one** fusible kernel is allowed per `@fuser.fuse` block.
- **Kernel side**: Decorate with `@fuser.fusible`; unpack closures with `fuser.get_fusion_values`, pull input `BlockSpec`s backward via `fuser.pull_block_spec`, and transform output specs via `fuser.push_pull_block_spec`.
- **Supported vs. Unsupported**: Pointwise ops, casts, broadcasts, transposes, `concatenate`/`split`, and full-block `reduce_sum` (e.g., RMSNorm) fuse cleanly. `lax.pad`, control flow (`scan`/`while`/`cond`), and `reduce_max`/`reduce_min` do not have default fuser rules—define `@fuser.custom_fusion` if custom block propagation is needed.
- **Gotchas**: Unwrap `@jax.jit` via `inspect.unwrap` on the fusible path (`@jax.jit` rejects `fuser.Fusion` args), unwrap trivial 0-equation closures, and pair forward/backward fused blocks with `@jax.custom_vjp`.

### 2.4 Pallas Mosaic GPU (`pallas.jax.dev`), `interpret=True` CPU Tests, & `jax.executor` Schedule Mode

- **Official Pallas Portal & CPU Testing (`https://pallas.jax.dev`)**: Consult `pallas.jax.dev` for TPU and Mosaic GPU guides. Always unit-test `pl.pallas_call` tiling and `BlockSpec` index maps on CPU CI using **`interpret=True`** inside `with pl.enable_debug_checks(True):` before benchmarking on TPU/GPU hardware (see `jax-testing-debugging`).
- **Mosaic GPU (`jax.pallas.mosaic_gpu`) & Triton Removal (`0.12.2`)**: `jax.pallas.mosaic_gpu` is the active Pallas GPU backend targeting Ampere, Hopper (SM 9.0), and Blackwell (SM 10.0) (`SMEM`, `TMEM`, TMA `copy_gmem_to_smem`, `wgmma`, `tcgen05_mma`, `plgpu.kernel`). `jax.experimental.pallas.triton` and `jaxlib.triton` MLIR bindings were **removed in JAX `0.12.2`** (migrate to `jax.pallas.mosaic_gpu`, CuTe DSL, or standalone `jax-triton`).
- **GPU Schedule Mode (`jax.executor` / `@executor.jit`, Promoted in JAX `0.12.2`)**: Between declarative `@jax.jit` array math and SM-level Pallas/CuTe kernels sits **Schedule Mode** (`import jax.executor as executor`), giving explicit Python control over XLA:GPU's runtime **Thunk** sequence, named CUDA streams, and NCCL collective overlap:
  - **Multi-stream concurrency**: `tok = executor.async_start(fn, stream_id=1)` launches work on a secondary stream after recording a synchronization event; `executor.async_done(tok)` makes the active stream wait on completion.
  - **Splicing & kernels**: Invoke declarative JAX or Pallas Mosaic GPU `plgpu.kernel` functions on `Ref` buffers via `executor.call_jax(fn, *refs)`, raw PTX via `executor.ptx_kernel(...)`, or XLA FFI targets via `executor.custom_call(...)`.
  - **Per-GPU collectives inside `@jax.shard_map`**: `executor` operates per GPU; invoke `@executor.jit(scratch_shapes=...)` inside `@jax.shard_map` and overlap compute with `executor.all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `collective_permute`, and `executor.collective_group(fn)` (which brackets nested transfers in a single `ncclGroupStart`/`ncclGroupEnd`, e.g., bidirectional ring collective matmuls).

```python
import jax
import jax.executor as executor
import jax.numpy as jnp

@executor.jit
def overlapped_dual_stream(a_ref, b_ref, out_a_ref, out_b_ref):
  tok_a = executor.async_start(
      lambda: executor.call_jax(lambda x, o: o.__setitem__(..., jnp.exp(x[...])), a_ref, out_a_ref),
      stream_id=1,
  )
  tok_b = executor.async_start(
      lambda: executor.call_jax(lambda y, o: o.__setitem__(..., jnp.cos(y[...])), b_ref, out_b_ref),
      stream_id=2,
  )
  executor.async_done(tok_a)
  executor.async_done(tok_b)
```

---

## 3. NVIDIA CuTe DSL (`nvidia-cutlass-dsl 4.9+`, CUTLASS 4.4+, CUDA 12.9-13.x)

CuTe DSL lets Python engineers write CUTLASS CUDA kernels using hierarchical `(Shape, Stride)` layouts without dropping to C++ templates.

```bash
# Install for CUDA 13.x (minimum CUDA 12.9, SM 8.0+ Ampere, recommended SM 9.0+ Hopper/Blackwell)
pip install "nvidia-cutlass-dsl[cu13]>=4.9.0"
```

### 3.1 `@cute.kernel` + `@cute.jit` + `cutlass.jax.cutlass_call`

```python
import cutlass
import cutlass.cute as cute
import cutlass.jax as cjax
import cuda.bindings.driver as cuda
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

@cute.kernel
def fused_bias_relu_kernel(x: cute.Tensor, bias: cute.Tensor, out: cute.Tensor, n: int, width: int):
  tidx, _, _ = cute.arch.thread_idx()
  bidx, _, _ = cute.arch.block_idx()
  bdx, _, _ = cute.arch.block_dim()
  idx = bidx * bdx + tidx
  if idx < n:
    val = x[idx] + bias[idx % width]
    out[idx] = cutlass.max(val, cutlass.Float32(0.0))

@cute.jit
def launch_fused_bias_relu(
    stream: cuda.CUstream,
    x: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    *,
    n: int,
    width: int,
):
  block = 256
  grid = (n + block - 1) // block
  fused_bias_relu_kernel(x, bias, out, n, width).launch(
      grid=[grid, 1, 1], block=[block, 1, 1], stream=stream
  )

@jax.jit(static_argnums=(2,))
def jax_fused_bias_relu(x: jax.Array, bias: jax.Array, width: int) -> jax.Array:
  x_flat = x.reshape(-1)
  call = cjax.cutlass_call(
      launch_fused_bias_relu,
      output_shape_dtype=jax.ShapeDtypeStruct.like(x_flat),
      use_static_tensors=True,
      n=x.size,
      width=width,
  )
  return call(x_flat, bias).reshape(x.shape)
```

### 3.2 Multi-GPU Sharding, `vmap`, and `jax.export`

- **Conventions**: `@cute.jit` launchers MUST accept `(stream, *input_tensors, *output_tensors, *, **static_kwargs)`. Positional tensors are managed by XLA; keyword-only args become compile-time scalars.
- **Multi-GPU & Serialization**: Wrap `cjax.cutlass_call` inside `@jax.shard_map` (using `jax.typeof(local_shard)`); CUTLASS 4.x also supports `jax.vmap`, workspace provisioning, PyTree aliasing, and `jax.export`:

```python
jax.set_mesh(jax.make_mesh((4,), ("data",)))

@jax.shard_map(out_specs=P("data"))
def sharded_fused_bias_relu(x_shard: jax.Array, bias: jax.Array) -> jax.Array:
  return jax_fused_bias_relu(x_shard, bias, width=x_shard.shape[-1])

exported = jax.export.export(jax.jit(sharded_fused_bias_relu))(
    jax.ShapeDtypeStruct((64, 512), jnp.float32),
    jax.ShapeDtypeStruct((512,), jnp.float32),
)
```

- **Source Inspection Gotcha**: CuTe DSL uses `inspect.getsourcelines()`; always define `@cute.kernel` / `@cute.jit` functions in `.py` files (never dynamically in a bare REPL).

---

## 4. `jax.ffi` -- Standard C++/CUDA Foreign Function Interface

Always use typed **`jax.ffi`** (`api_version=1`, default; supports FP8 dtypes including `float8_e5m3fnu` in JAX `0.12.2+`) instead of legacy XLA custom calls (`register_custom_call_target` / `api_version=0`).

> **FFI Boundary Discipline (`J-FFI-BOUNDARY`)**: Keep domain, algorithmic, and numerical logic inside JAX or the core C++/CUDA kernel library—`jax.ffi` handlers must **only** validate buffer descriptors/dtypes, bind streams/attributes, invoke the core routine, and translate errors into `ffi::Error`.

### 4.1 C++ / CUDA Handler (`xla/ffi/api/ffi.h`)

Headers ship with `jaxlib` (`jaxlib/include/xla/ffi/api/`). Bind CUDA streams via `.Ctx<ffi::PlatformStream<cudaStream_t>>()` and buffers via `ffi::Buffer<dtype>` (or `ffi::AnyBuffer` for multi-dtype dispatch):

```cpp
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

ffi::Error MyKernelImpl(cudaStream_t stream, float eps,
                        ffi::Buffer<ffi::F32> x,
                        ffi::ResultBuffer<ffi::F32> y) {
  if (x.dimensions() != y->dimensions()) {
    return ffi::Error::InvalidArgument("Input and output buffer shapes must match.");
  }
  // Delegate math to pure CUDA library on `stream` using x.typed_data(), y->typed_data(), and eps
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    MyKernel, MyKernelImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<float>("eps")
        .Arg<ffi::Buffer<ffi::F32>>()
        .Ret<ffi::Buffer<ffi::F32>>()
);
```

### 4.2 Registration, Custom Derivatives (`custom_vjp` vs. Experimental `HiPrim`), and Sharding

Compile to a shared library (or `nanobind` module returning a capsule) and register per platform. **Fusion-barrier & kernel-hygiene rule (`J-PROFILE-FIRST`, `J-FFI-BOUNDARY`)**: Never wrap isolated bandwidth-bound norms/activations (e.g., standalone `RMSNorm` or `Snake1d`) in `jax.ffi` — opaque FFI custom calls break XLA:GPU producer-consumer fusion with neighboring casts and residual adds (empirically regressing model latency by 20–40%+ vs. pure JAX; keep custom kernels off by default unless benchmarks prove an end-to-end win). Inside CUDA FFI handlers, always thread module attributes (`eps=np.float32(self.eps)` -> `.Attr<float>("eps")`) instead of hardcoding constants, clamp 1D/2D launch grids with grid-stride loops (`gridDim.y <= 65535`), and check 64-bit integer multiplications on tensor byte strides. JAX's classic `@jax.custom_vjp` and `@jax.custom_jvp` remain **fully supported** and are often simpler for standard FFI forward/backward pairs; for unified primitive authoring with `vmap`/effect rules, **`from jax.experimental.hijax import HiPrim`** is available as an **experimental** API (expect imports and interfaces to evolve) alongside `jax.shard_map` (replacing deprecated `vmap_method` on `ffi_call`):

```python
import ctypes
import numpy as np
import jax
from jax.experimental.hijax import HiPrim

lib = ctypes.cdll.LoadLibrary("./libmy_kernel.so")
jax.ffi.register_ffi_target("my_kernel_cuda", jax.ffi.pycapsule(lib.MyKernel), platform="CUDA")

class MyKernelOp(HiPrim):
  def __init__(self, aval, eps: float):
    self.in_avals = (aval,)
    self.out_aval = aval
    # 1e-6 floor prevents FP32 normalization division underflow without masking small gradients (J-DOCUMENTED-MAGIC)
    self.params = dict(eps=np.float32(eps))  # Static C scalar via NumPy, not jnp
    super().__init__()

  def expand(self, x):
    body = lambda s: jax.ffi.ffi_call("my_kernel_cuda", jax.typeof(s))(s, eps=self.eps)
    return jax.shard_map(body, out_specs=self.out_aval.sharding.spec)(x)

  def vjp_fwd(self, nzs_in, x):
    ...  # Return primal, residuals (use HiPrim wrappers for fwd/bwd targets if vmap(grad) needed)

  def vjp_bwd_retval(self, res, ct):
    ...  # Return tuple of input cotangents
```

### 4.3 Python GPU/CPU Simulation Kernels via NVIDIA Warp (`warp-lang 1.20+`)

When authoring spatial, mesh/BVH, particle, or differentiable simulation kernels in Python for CPU and NVIDIA GPUs, use **NVIDIA Warp** (`pip install "warp-lang>=1.20.1"`), which lowers directly onto `jax.ffi` without C++ boilerplate.

- **Critical API Migration (`API-023`)**: **`warp.jax_experimental` was deprecated in Warp 1.14 and completely removed in Warp 1.18.0.** Always use top-level **`wp.jax_kernel`**, **`wp.jax_callable`**, **`wp.from_jax`**, and **`wp.to_jax`**:

```python
import jax
import jax.numpy as jnp
import warp as wp

@wp.kernel
def scale_shift_kernel(x: wp.array(dtype=float), out: wp.array(dtype=float)):
  tid = wp.tid()
  out[tid] = 3.0 * x[tid] + 1.0

jax_scale_shift = wp.jax_kernel(scale_shift_kernel)

@jax.jit
def apply_warp(x: jax.Array) -> jax.Array:
  # Zero-copy XLA FFI execution on CPU or CUDA; composes with vmap, shard_map, and grad
  return jax_scale_shift(x)[0]

res = apply_warp(jnp.arange(64, dtype=jnp.float32))
```

- **Note on `nvmath-python`**: `NVIDIA/nvmath-python` (`1.1+`) targets NumPy/CuPy/PyTorch tensors and does **not** currently expose native `@jax.jit` tracing or `jax.ffi` primitives — use **`jax.numpy.fft` / `jax.scipy.linalg`**, **CuTe DSL (`cutlass.jax`)**, **`jax.pallas.mosaic_gpu`**, or **NVIDIA Warp** in JAX programs.
