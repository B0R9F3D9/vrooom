# VROOOM Agent & Contributor Guide

VROOOM (**Vulkan Rust Out-of-Order Machine**) is a pure-Rust software Vulkan 1.4 ICD using a Cranelift wide-wave SIMD JIT (`W = 4 | 16 | 64`), tile-based 2-level super-tile wave scheduling, pull-model barycentric fragment shading, and portable SIMD via `fearless_simd`.

## Workspace Crate Map (9 Crates)

| Crate | Path | Responsibility |
|-------|------|----------------|
| `vrooom-vk` | `crates/vrooom-vk` | Generated Vulkan C FFI bindings (`sys`), format metadata, `GenHandle` / `DispatchableHeader`, `CmdOpcode`, shared `color_math` (`f16` + sRGB LUTs). |
| `vrooom-spirv` | `crates/vrooom-spirv` | Zero-dep SPIR-V decoder, specialization constant evaluator, memoized type layout/size/alignment, and pre-JIT structural validator (`validate_for_jit`). |
| `vrooom-sched` | `crates/vrooom-sched` | Lock-free `BoundedRing`, `SlotPool`, `ConcurrentSlab`, magazine index pools, Morton tile/super-tile math, and adaptive `WorkerPool` / `SuperTileScheduler`. |
| `vrooom-cmd` | `crates/vrooom-cmd` | 64B-aligned 128 KiB `TokenChunk` command streams, POD command payloads, and direct-threaded limited-tail-call command buffer execution. |
| `vrooom-rast` | `crates/vrooom-rast` | Guard-band / plane clipping, triangle setup (`TriangleSetup`), half-space edge evaluation (1×, 4× MSAA, subpixel, conservative super-tile), line/point expansion. |
| `vrooom-rop` | `crates/vrooom-rop` | Zero-WSI, zero-Cranelift color ROP, quad-linear tile caches (`TileU32`/`TileMsaa4`), 16 logic ops, Vulkan blending, depth/stencil (`D16`/`D24S8`/`D32F`/`D32S8`/`S8`), Hi-Z, fast clears, and MSAA4 resolves (`fearless_simd`). |
| `vrooom-tex` | `crates/vrooom-tex` | Zero-Cranelift texture/image sampling ABI (`DescriptorTable`), portable `fearless_simd` wave & quad samplers, shared 64 KiB 2D RO texture tile cache, ETC2/ASTC/YCbCr decoders, and workload histograms. |
| `vrooom-jit` | `crates/vrooom-jit` | Cranelift SIMD4-strip shader compiler (CS/VS/GS/FS), barrier coroutines, double-buffered `JitArenaPool`, `SamplerHelperCache`, BVH2 BLAS/TLAS & RayQuery (`rt.rs`), and hardened BDA/AS registries (`runtime.rs`). |
| `vrooom-icd` | `crates/vrooom-icd` | Vulkan ICD v7 entrypoints (`libvulkan_vrooom.so`), per-device CP thread, descriptor/memory/sync/pipeline pools, graphics execution, WSI (Wayland/X11/Headless/Android HAL+AHB), optional Perfetto tracing & `traced` IPC. |

## Build & Test Commands

```bash
# Fast workspace check with all features & warnings-as-errors (matches CI)
RUSTFLAGS="-D warnings" cargo check --workspace --all-targets --all-features

# Unit tests (default + all features: hardened, perfetto, workload-hist)
RUSTFLAGS="-D warnings" cargo test --release --workspace
RUSTFLAGS="-D warnings" cargo test --release --workspace --all-features

# Debug unit tests (catches alignment/overflow assertions, e.g. from_raw_parts)
cargo test -p vrooom-rop -p vrooom-spirv -p vrooom-vk

# Build release ICD & run 11 local C E2E smoke tests
cargo build --release -p vrooom-icd
./scripts/run_vk_tests.sh --driver vrooom --suite local

# Parallel Vulkan CTS sweep (stride 100 ≈ 10k cases in ~40s)
./scripts/run_cts.sh --driver vrooom --stride 100
```

## Critical Invariants & Rules

1. **SIMD Portability (`fearless_simd`)**:
   - Prefer portable `fearless_simd 1.4` kernels over hand-written `core::arch` intrinsics.
   - **NEON NaN Parity**: Always use `.max_precise()` / `.min_precise()` (emits `vmaxnmq_f32` / `vminnmq_f32` on AArch64) instead of `.max()` / `.min()` when clamping floats against non-NaN bounds.
   - **Unaligned Pointer Safety**: Never call `core::slice::from_raw_parts(_mut)` on `*const/*mut u32` or `*mut u64` derived from external framebuffer/attachment pointers; load/store through `&[u8]` / `&mut [u8]` and `.bitcast::<...>()` instead.
2. **Security Posture (Two Modes)**:
   - **Default**: Optimized for trusted local workloads (games, benchmarks, CI) while keeping structural SPIR-V validation, `tex_scratch_slot` bounds, `OpImageTexelPointer` pointee/bpp checks, and secondary-CB snapshot safety always on.
   - **`--features hardened`**: Enables runtime BDA/AS range validation (`validate_device_addr_range` / `validate_as_ptr`), BVH step/bounds checks, loop fuel (spilled across `OpControlBarrier`), pointer-leak prevention (`OpConvertPtrToU`/`OpBitcast`/`OpPtrDiff`), CP-idle before slab removal, and `vkFreeMemory` binding invalidation.
3. **Perfetto Tracing (`--features perfetto`)**:
   - Compiled out completely by default; enabled via `--features perfetto`.
   - Uses ELF `.fini_array` (not `libc::atexit`) on Linux/Android so `dlclose` never leaves a dangling callback, `MSG_NOSIGNAL` datagram socketpair for wakes, and `F_SEAL_SHRINK` verification on received SMB `memfd`s.
4. **Khronos Conformance Version**:
   - Never report a non-zero `VkConformanceVersion` until formally certified by Khronos (`0.0.0.0` only).
5. **Android / Soong (`Android.bp`)**:
   - Keep root `Android.bp` in sync whenever adding crates, dependencies (note `libfearless_simd_vrooom`), or `rust_test` targets.
