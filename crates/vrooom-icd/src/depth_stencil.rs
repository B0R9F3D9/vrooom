// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Depth / Stencil buffer formats (`D24_UNORM_S8_UINT`, `X8_D24_UNORM_PACK32`,
//! `D32_SFLOAT`, `D32_SFLOAT_S8_UINT`, `D16_UNORM`, `S8_UINT`), full Vulkan
//! stencil test/op evaluation, and per-8×8-tile 32-bit `z_lo` / `z_hi` Hi-Z table.

use core::cell::UnsafeCell;

use vrooom_rast::{PixelRect, SampleLocations, TriangleSetup, Z_ORDER_QUAD_OFFSETS};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_tile_idx, CachePadded, SuperTileSize, MAX_SUPER_TILES,
    MAX_TILES, TILE_GRID_DIM,
};
use vrooom_vk::sys;

use crate::graphics::{ActiveAttachment, FastClearPlane};
use crate::rop::{TileMsaa4, TileMsaa4S8, TileU32};

/// Returns true if `format` is a 32bpp depth/stencil format cached in `SuperTileCache`.
#[inline(always)]
pub const fn is_cached_depth_32_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
    )
}

/// Returns `(quarter_units, tile_bpp)` if `(format, samples)` can live in the unified 4-quarter
/// (`4 × 16 KiB`) super-tile depth/stencil cache:
/// - `samples == 1`:
///   - `S8_UINT` -> `1` quarter (`1` B/px, `64 B/tile`)
///   - `D16_UNORM` -> `1` quarter (`2` B/px, `128 B/tile`)
///   - `D32_SFLOAT` / `D24_UNORM_S8_UINT` / `X8_D24_UNORM_PACK32` -> `1` quarter (`4` B/px, `256 B/tile`)
///   - `D32_SFLOAT_S8_UINT` -> `2` quarters (`8` B/px, `512 B/tile`)
/// - `samples == 4`:
///   - `S8_UINT` -> `1` quarter (`1` B/px `TileMsaa4S8`, `256 B/tile`)
///   - `D32_SFLOAT` / `D24_UNORM_S8_UINT` / `X8_D24_UNORM_PACK32` -> `4` quarters (`4` B/px `TileMsaa4`)
///   - `D32_SFLOAT_S8_UINT` -> `4` quarters (`8` B/px split `TileMsaa4` depth + `TileMsaa4S8` stencil)
#[inline(always)]
pub const fn cached_depth_tile_layout(format: sys::VkFormat, samples: u32) -> Option<(u8, u8)> {
    if samples > 1 {
        if samples == 4 {
            if format == sys::VK_FORMAT_S8_UINT {
                return Some((1, 1));
            }
            if is_cached_depth_32_format(format) {
                return Some((4, 4));
            }
            if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
                return Some((4, 8));
            }
        }
        return None;
    }
    match format {
        sys::VK_FORMAT_S8_UINT => Some((1, 1)),
        sys::VK_FORMAT_D16_UNORM => Some((1, 2)),
        sys::VK_FORMAT_D32_SFLOAT
        | sys::VK_FORMAT_D24_UNORM_S8_UINT
        | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => Some((1, 4)),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => Some((2, 8)),
        _ => None,
    }
}

const D24_MAX: f32 = 16_777_215.0; // (1 << 24) - 1
const D24_INV: f32 = 1.0 / D24_MAX;
const D16_MAX: f32 = 65_535.0;
const D16_INV: f32 = 1.0 / D16_MAX;

/// Per-face Vulkan stencil state (`front` or `back`).
#[derive(Copy, Clone, Debug)]
pub struct StencilFaceState {
    pub fail_op: sys::VkStencilOp,
    pub pass_op: sys::VkStencilOp,
    pub depth_fail_op: sys::VkStencilOp,
    pub compare_op: sys::VkCompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            fail_op: sys::VK_STENCIL_OP_KEEP,
            pass_op: sys::VK_STENCIL_OP_KEEP,
            depth_fail_op: sys::VK_STENCIL_OP_KEEP,
            compare_op: sys::VK_COMPARE_OP_ALWAYS,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        }
    }
}

impl From<&sys::VkStencilOpState> for StencilFaceState {
    fn from(s: &sys::VkStencilOpState) -> Self {
        Self {
            fail_op: s.failOp,
            pass_op: s.passOp,
            depth_fail_op: s.depthFailOp,
            compare_op: s.compareOp,
            compare_mask: s.compareMask,
            write_mask: s.writeMask,
            reference: s.reference,
        }
    }
}

#[inline]
pub fn format_has_depth(fmt: sys::VkFormat) -> bool {
    matches!(
        fmt,
        sys::VK_FORMAT_D16_UNORM
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
            | sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

#[inline]
pub fn format_has_stencil(fmt: sys::VkFormat) -> bool {
    matches!(
        fmt,
        sys::VK_FORMAT_S8_UINT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

/// Storage bytes per pixel for depth/stencil formats (4B aligned for D24S8/D32F, 8B for D32FS8).
#[inline]
pub fn depth_stencil_bpp(fmt: sys::VkFormat) -> Option<u32> {
    match fmt {
        sys::VK_FORMAT_S8_UINT => Some(1),
        sys::VK_FORMAT_D16_UNORM => Some(2),
        sys::VK_FORMAT_D16_UNORM_S8_UINT
        | sys::VK_FORMAT_X8_D24_UNORM_PACK32
        | sys::VK_FORMAT_D24_UNORM_S8_UINT
        | sys::VK_FORMAT_D32_SFLOAT => Some(4),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => Some(8),
        _ => None,
    }
}

#[inline]
pub fn quantize_d24(z: f32) -> u32 {
    (((z.clamp(0.0, 1.0) as f64) * (D24_MAX as f64) + 0.5) as u32).min(0x00FF_FFFF)
}

#[inline]
pub fn quantize_d16(z: f32) -> u16 {
    (((z.clamp(0.0, 1.0) as f64) * (D16_MAX as f64) + 0.5) as u32).min(0xFFFF) as u16
}

/// Convert a fragment depth value to the exact representable depth of `FMT` prior to
/// depth-test comparison and Hi-Z bounds tracking (Vulkan spec §27.10).
#[inline(always)]
fn quantize_depth_const<const FMT: u32>(z: f32) -> f32 {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            (quantize_d24(z) as f32) * D24_INV
        }
        sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            (quantize_d16(z) as f32) * D16_INV
        }
        _ => z,
    }
}

#[inline(always)]
pub fn quantize_depth_for_format(format: sys::VkFormat, z: f32) -> f32 {
    match format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            (quantize_d24(z) as f32) * D24_INV
        }
        sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            (quantize_d16(z) as f32) * D16_INV
        }
        _ => z,
    }
}

/// Update conservative Hi-Z `[z_min, z_max]` with a written depth value `z`,
/// poisoning to `(-inf, +inf)` if `z` is `NaN` so Hi-Z never silently drops NaN writes.
#[inline(always)]
fn accum_z_bounds(z_min: &mut f32, z_max: &mut f32, z: f32) {
    if z.is_nan() {
        *z_min = f32::NEG_INFINITY;
        *z_max = f32::INFINITY;
    } else {
        *z_min = (*z_min).min(z);
        *z_max = (*z_max).max(z);
    }
}

/// Read `(depth_f32, stencil_u8)` at pixel `(ux, uy)` and sample `s` from a depth/stencil attachment.
#[inline]
pub unsafe fn read_depth_stencil_sample(
    att: &ActiveAttachment,
    ux: u32,
    uy: u32,
    s: usize,
) -> (f32, u8) {
    let p = att.ptr.add(
        s * (att.sample_stride as usize)
            + (uy as usize) * (att.row_stride as usize)
            + (ux as usize) * (att.bpp as usize),
    );
    match att.format {
        // Primary packed 24-bit Z + 8-bit Stencil: [23:0] = D24_UNORM, [31:24] = S8_UINT
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0x00FF_FFFF) as f32) * D24_INV, (v >> 24) as u8)
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0x00FF_FFFF) as f32) * D24_INV, 0)
        }
        sys::VK_FORMAT_D32_SFLOAT => (core::ptr::read_unaligned(p as *const f32), 0),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => (core::ptr::read_unaligned(p as *const f32), *p.add(4)),
        sys::VK_FORMAT_D16_UNORM => ((core::ptr::read_unaligned(p as *const u16) as f32) * D16_INV, 0),
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0xFFFF) as f32) * D16_INV, ((v >> 16) & 0xFF) as u8)
        }
        sys::VK_FORMAT_S8_UINT => (1.0, *p),
        _ => (core::ptr::read_unaligned(p as *const f32), 0),
    }
}

/// Read `(depth_f32, stencil_u8)` at pixel `(ux, uy)` (sample 0) from a depth/stencil attachment.
#[cfg(test)]
#[inline]
pub unsafe fn read_depth_stencil(att: &ActiveAttachment, ux: u32, uy: u32) -> (f32, u8) {
    read_depth_stencil_sample(att, ux, uy, 0)
}

/// Write depth and/or stencil at pixel `(ux, uy)` and sample `s` without clobbering the untouched channel.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn write_depth_stencil_sample(
    att: &ActiveAttachment,
    ux: u32,
    uy: u32,
    s: usize,
    write_depth: bool,
    depth: f32,
    write_stencil: bool,
    stencil: u8,
) {
    if !write_depth && !write_stencil {
        return;
    }
    let p = att.ptr.add(
        s * (att.sample_stride as usize)
            + (uy as usize) * (att.row_stride as usize)
            + (ux as usize) * (att.bpp as usize),
    );
    match att.format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth {
                quantize_d24(depth)
            } else {
                cur & 0x00FF_FFFF
            };
            let s_bits = if write_stencil {
                (stencil as u32) << 24
            } else {
                cur & 0xFF00_0000
            };
            core::ptr::write_unaligned(ptr32, d | s_bits);
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut u32, quantize_d24(depth));
            }
        }
        sys::VK_FORMAT_D32_SFLOAT => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
            if write_stencil {
                *p.add(4) = stencil;
            }
        }
        sys::VK_FORMAT_D16_UNORM => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut u16, quantize_d16(depth));
            }
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth {
                quantize_d16(depth) as u32
            } else {
                cur & 0xFFFF
            };
            let s_bits = if write_stencil {
                (stencil as u32) << 16
            } else {
                cur & 0x00FF_0000
            };
            core::ptr::write_unaligned(ptr32, d | s_bits);
        }
        sys::VK_FORMAT_S8_UINT => {
            if write_stencil {
                *p = stencil;
            }
        }
        _ => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
        }
    }
}

/// Write depth and/or stencil at pixel `(ux, uy)` (sample 0) without clobbering the untouched channel.
#[cfg(test)]
#[inline]
pub unsafe fn write_depth_stencil(
    att: &ActiveAttachment,
    ux: u32,
    uy: u32,
    write_depth: bool,
    depth: f32,
    write_stencil: bool,
    stencil: u8,
) {
    write_depth_stencil_sample(att, ux, uy, 0, write_depth, depth, write_stencil, stencil);
}

/// Clear depth and/or stencil channels in `area` for any supported depth/stencil format
/// across all `att.samples.max(1)` sample planes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_d32s8_both_avx2(row: *mut u8, count: usize, word64: u64) {
    use core::arch::x86_64::*;
    let v = _mm256_set1_epi64x(word64 as i64);
    let mut i = 0usize;
    while i + 8 <= count {
        _mm256_storeu_si256(row.add(i * 8) as *mut __m256i, v);
        _mm256_storeu_si256(row.add((i + 4) * 8) as *mut __m256i, v);
        i += 8;
    }
    while i + 4 <= count {
        _mm256_storeu_si256(row.add(i * 8) as *mut __m256i, v);
        i += 4;
    }
    let row64 = row as *mut u64;
    while i < count {
        row64.add(i).write_unaligned(word64);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_d32s8_depth_avx2(row: *mut u8, count: usize, d_bits: u32) {
    use core::arch::x86_64::*;
    let mask = _mm256_set1_epi64x(0xFFFF_FFFF_0000_0000u64 as i64);
    let dval = _mm256_set1_epi64x(d_bits as i64);
    let mut i = 0usize;
    while i + 8 <= count {
        let p0 = row.add(i * 8) as *mut __m256i;
        let p1 = row.add((i + 4) * 8) as *mut __m256i;
        let v0 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(p0), mask), dval);
        let v1 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(p1), mask), dval);
        _mm256_storeu_si256(p0, v0);
        _mm256_storeu_si256(p1, v1);
        i += 8;
    }
    while i + 4 <= count {
        let p0 = row.add(i * 8) as *mut __m256i;
        let v0 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(p0), mask), dval);
        _mm256_storeu_si256(p0, v0);
        i += 4;
    }
    while i < count {
        (row.add(i * 8) as *mut u32).write_unaligned(d_bits);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_d32s8_stencil_avx2(row: *mut u8, count: usize, s8: u8) {
    use core::arch::x86_64::*;
    let mask = _mm256_set1_epi64x(0xFFFF_FF00_FFFF_FFFFu64 as i64);
    let mut i = 0usize;
    if s8 == 0 {
        while i + 8 <= count {
            let p0 = row.add(i * 8) as *mut __m256i;
            let p1 = row.add((i + 4) * 8) as *mut __m256i;
            let v0 = _mm256_and_si256(_mm256_loadu_si256(p0), mask);
            let v1 = _mm256_and_si256(_mm256_loadu_si256(p1), mask);
            _mm256_storeu_si256(p0, v0);
            _mm256_storeu_si256(p1, v1);
            i += 8;
        }
        while i + 4 <= count {
            let p0 = row.add(i * 8) as *mut __m256i;
            let v0 = _mm256_and_si256(_mm256_loadu_si256(p0), mask);
            _mm256_storeu_si256(p0, v0);
            i += 4;
        }
    } else {
        let sval = _mm256_set1_epi64x(((s8 as u64) << 32) as i64);
        while i + 8 <= count {
            let p0 = row.add(i * 8) as *mut __m256i;
            let p1 = row.add((i + 4) * 8) as *mut __m256i;
            let v0 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(p0), mask), sval);
            let v1 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(p1), mask), sval);
            _mm256_storeu_si256(p0, v0);
            _mm256_storeu_si256(p1, v1);
            i += 8;
        }
        while i + 4 <= count {
            let p0 = row.add(i * 8) as *mut __m256i;
            let v0 = _mm256_or_si256(_mm256_and_si256(_mm256_loadu_si256(p0), mask), sval);
            _mm256_storeu_si256(p0, v0);
            i += 4;
        }
    }
    while i < count {
        *row.add(i * 8 + 4) = s8;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn clear_d32s8_both_neon(row: *mut u8, count: usize, word64: u64) {
    use core::arch::aarch64::*;
    let v = vdupq_n_u64(word64);
    let mut i = 0usize;
    while i + 4 <= count {
        vst1q_u64(row.add(i * 8) as *mut u64, v);
        vst1q_u64(row.add((i + 2) * 8) as *mut u64, v);
        i += 4;
    }
    while i + 2 <= count {
        vst1q_u64(row.add(i * 8) as *mut u64, v);
        i += 2;
    }
    let row64 = row as *mut u64;
    while i < count {
        row64.add(i).write_unaligned(word64);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn clear_d32s8_depth_neon(row: *mut u8, count: usize, d_bits: u32) {
    use core::arch::aarch64::*;
    let mask = vdupq_n_u64(0xFFFF_FFFF_0000_0000u64);
    let dval = vdupq_n_u64(d_bits as u64);
    let mut i = 0usize;
    while i + 4 <= count {
        let p0 = row.add(i * 8) as *mut u64;
        let p1 = row.add((i + 2) * 8) as *mut u64;
        vst1q_u64(p0, vorrq_u64(vandq_u64(vld1q_u64(p0), mask), dval));
        vst1q_u64(p1, vorrq_u64(vandq_u64(vld1q_u64(p1), mask), dval));
        i += 4;
    }
    while i + 2 <= count {
        let p0 = row.add(i * 8) as *mut u64;
        vst1q_u64(p0, vorrq_u64(vandq_u64(vld1q_u64(p0), mask), dval));
        i += 2;
    }
    while i < count {
        (row.add(i * 8) as *mut u32).write_unaligned(d_bits);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn clear_d32s8_stencil_neon(row: *mut u8, count: usize, s8: u8) {
    use core::arch::aarch64::*;
    let mask = vdupq_n_u64(0xFFFF_FF00_FFFF_FFFFu64);
    let mut i = 0usize;
    if s8 == 0 {
        while i + 4 <= count {
            let p0 = row.add(i * 8) as *mut u64;
            let p1 = row.add((i + 2) * 8) as *mut u64;
            vst1q_u64(p0, vandq_u64(vld1q_u64(p0), mask));
            vst1q_u64(p1, vandq_u64(vld1q_u64(p1), mask));
            i += 4;
        }
        while i + 2 <= count {
            let p0 = row.add(i * 8) as *mut u64;
            vst1q_u64(p0, vandq_u64(vld1q_u64(p0), mask));
            i += 2;
        }
    } else {
        let sval = vdupq_n_u64((s8 as u64) << 32);
        while i + 4 <= count {
            let p0 = row.add(i * 8) as *mut u64;
            let p1 = row.add((i + 2) * 8) as *mut u64;
            vst1q_u64(p0, vorrq_u64(vandq_u64(vld1q_u64(p0), mask), sval));
            vst1q_u64(p1, vorrq_u64(vandq_u64(vld1q_u64(p1), mask), sval));
            i += 4;
        }
        while i + 2 <= count {
            let p0 = row.add(i * 8) as *mut u64;
            vst1q_u64(p0, vorrq_u64(vandq_u64(vld1q_u64(p0), mask), sval));
            i += 2;
        }
    }
    while i < count {
        *row.add(i * 8 + 4) = s8;
        i += 1;
    }
}

pub fn clear_depth_stencil_attachment(
    att: &ActiveAttachment,
    area: PixelRect,
    clear_depth: bool,
    depth: f32,
    clear_stencil: bool,
    stencil: u32,
) {
    if att.ptr.is_null() || (!clear_depth && !clear_stencil) {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: att.width as i32,
        max_y: att.height as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let do_d = clear_depth && format_has_depth(att.format);
    let do_s = clear_stencil && format_has_stencil(att.format);
    if !do_d && !do_s {
        return;
    }
    let s8 = (stencil & 0xFF) as u8;
    let x0 = bounds.min_x as usize;
    let count = (bounds.max_x - bounds.min_x) as usize;
    let stride = att.row_stride as usize;
    let d_clamped = depth.clamp(0.0, 1.0);
    let sample_count = att.samples.max(1) as usize;
    let sample_stride = att.sample_stride as usize;

    unsafe {
        for sample in 0..sample_count {
            let base_ptr = att.ptr.add(sample * sample_stride);
            match att.format {
                sys::VK_FORMAT_D32_SFLOAT if do_d => {
                    let word = d_clamped.to_bits();
                    if word == 0 {
                        let row_bytes = count * 4;
                        if x0 == 0 && row_bytes == stride {
                            let rows = (bounds.max_y - bounds.min_y) as usize;
                            core::ptr::write_bytes(
                                base_ptr.add((bounds.min_y as usize) * stride),
                                0,
                                rows * stride,
                            );
                        } else {
                            for py in bounds.min_y..bounds.max_y {
                                core::ptr::write_bytes(
                                    base_ptr.add((py as usize) * stride + x0 * 4),
                                    0,
                                    row_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    let pair = (word as u64) | ((word as u64) << 32);
                    let pairs = count >> 1;
                    let rem = count & 1;
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                        for i in 0..pairs {
                            row.add(i).write_unaligned(pair);
                        }
                        if rem != 0 {
                            (row.add(pairs) as *mut u32).write_unaligned(word);
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_D16_UNORM if do_d => {
                    let d16 = quantize_d16(d_clamped);
                    if d16 == 0 {
                        let row_bytes = count * 2;
                        if x0 == 0 && row_bytes == stride {
                            let rows = (bounds.max_y - bounds.min_y) as usize;
                            core::ptr::write_bytes(
                                base_ptr.add((bounds.min_y as usize) * stride),
                                0,
                                rows * stride,
                            );
                        } else {
                            for py in bounds.min_y..bounds.max_y {
                                core::ptr::write_bytes(
                                    base_ptr.add((py as usize) * stride + x0 * 2),
                                    0,
                                    row_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    let w32 = (d16 as u32) | ((d16 as u32) << 16);
                    let pair = (w32 as u64) | ((w32 as u64) << 32);
                    let quads = count >> 2;
                    let rem_start = quads << 2;
                    for py in bounds.min_y..bounds.max_y {
                        let row_b = base_ptr.add((py as usize) * stride + x0 * 2);
                        let row64 = row_b as *mut u64;
                        for i in 0..quads {
                            row64.add(i).write_unaligned(pair);
                        }
                        let row16 = row_b as *mut u16;
                        for i in rem_start..count {
                            row16.add(i).write_unaligned(d16);
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_S8_UINT if do_s => {
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0);
                        core::ptr::write_bytes(row, s8, count);
                    }
                    continue;
                }
                sys::VK_FORMAT_X8_D24_UNORM_PACK32 if do_d => {
                    let d24 = quantize_d24(d_clamped);
                    if d24 == 0 {
                        let row_bytes = count * 4;
                        if x0 == 0 && row_bytes == stride {
                            let rows = (bounds.max_y - bounds.min_y) as usize;
                            core::ptr::write_bytes(
                                base_ptr.add((bounds.min_y as usize) * stride),
                                0,
                                rows * stride,
                            );
                        } else {
                            for py in bounds.min_y..bounds.max_y {
                                core::ptr::write_bytes(
                                    base_ptr.add((py as usize) * stride + x0 * 4),
                                    0,
                                    row_bytes,
                                );
                            }
                        }
                        continue;
                    }
                    let pair = (d24 as u64) | ((d24 as u64) << 32);
                    let pairs = count >> 1;
                    let rem = count & 1;
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                        for i in 0..pairs {
                            row.add(i).write_unaligned(pair);
                        }
                        if rem != 0 {
                            (row.add(pairs) as *mut u32).write_unaligned(d24);
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                    let d24 = quantize_d24(d_clamped);
                    if do_d && do_s {
                        let word = d24 | ((s8 as u32) << 24);
                        if word == 0 {
                            let row_bytes = count * 4;
                            if x0 == 0 && row_bytes == stride {
                                let rows = (bounds.max_y - bounds.min_y) as usize;
                                core::ptr::write_bytes(
                                    base_ptr.add((bounds.min_y as usize) * stride),
                                    0,
                                    rows * stride,
                                );
                            } else {
                                for py in bounds.min_y..bounds.max_y {
                                    core::ptr::write_bytes(
                                        base_ptr.add((py as usize) * stride + x0 * 4),
                                        0,
                                        row_bytes,
                                    );
                                }
                            }
                            continue;
                        }
                        let pair = (word as u64) | ((word as u64) << 32);
                        let pairs = count >> 1;
                        let rem = count & 1;
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                            for i in 0..pairs {
                                row.add(i).write_unaligned(pair);
                            }
                            if rem != 0 {
                                (row.add(pairs) as *mut u32).write_unaligned(word);
                            }
                        }
                    } else if do_d {
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u32;
                            for i in 0..count {
                                let cur = row.add(i).read_unaligned();
                                row.add(i).write_unaligned((cur & 0xFF00_0000) | d24);
                            }
                        }
                    } else if do_s {
                        let s_hi = (s8 as u32) << 24;
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u32;
                            for i in 0..count {
                                let cur = row.add(i).read_unaligned();
                                row.add(i).write_unaligned((cur & 0x00FF_FFFF) | s_hi);
                            }
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                    let d_bits = d_clamped.to_bits();
                    if do_d && do_s {
                        let word64 = (d_bits as u64) | ((s8 as u64) << 32);
                        if word64 == 0 {
                            let row_bytes = count * 8;
                            if x0 == 0 && row_bytes == stride {
                                let rows = (bounds.max_y - bounds.min_y) as usize;
                                core::ptr::write_bytes(
                                    base_ptr.add((bounds.min_y as usize) * stride),
                                    0,
                                    rows * stride,
                                );
                            } else {
                                for py in bounds.min_y..bounds.max_y {
                                    core::ptr::write_bytes(
                                        base_ptr.add((py as usize) * stride + x0 * 8),
                                        0,
                                        row_bytes,
                                    );
                                }
                            }
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if count >= 8 && crate::rop::has_avx2_fma() {
                            for py in bounds.min_y..bounds.max_y {
                                let row = base_ptr.add((py as usize) * stride + x0 * 8);
                                clear_d32s8_both_avx2(row, count, word64);
                            }
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if count >= 4 {
                            for py in bounds.min_y..bounds.max_y {
                                let row = base_ptr.add((py as usize) * stride + x0 * 8);
                                clear_d32s8_both_neon(row, count, word64);
                            }
                            continue;
                        }
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 8) as *mut u64;
                            for i in 0..count {
                                row.add(i).write_unaligned(word64);
                            }
                        }
                    } else if do_d {
                        #[cfg(target_arch = "x86_64")]
                        if count >= 8 && crate::rop::has_avx2_fma() {
                            for py in bounds.min_y..bounds.max_y {
                                let row = base_ptr.add((py as usize) * stride + x0 * 8);
                                clear_d32s8_depth_avx2(row, count, d_bits);
                            }
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if count >= 4 {
                            for py in bounds.min_y..bounds.max_y {
                                let row = base_ptr.add((py as usize) * stride + x0 * 8);
                                clear_d32s8_depth_neon(row, count, d_bits);
                            }
                            continue;
                        }
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 8);
                            for i in 0..count {
                                (row.add(i * 8) as *mut u32).write_unaligned(d_bits);
                            }
                        }
                    } else if do_s {
                        #[cfg(target_arch = "x86_64")]
                        if count >= 8 && crate::rop::has_avx2_fma() {
                            for py in bounds.min_y..bounds.max_y {
                                let row = base_ptr.add((py as usize) * stride + x0 * 8);
                                clear_d32s8_stencil_avx2(row, count, s8);
                            }
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if count >= 4 {
                            for py in bounds.min_y..bounds.max_y {
                                let row = base_ptr.add((py as usize) * stride + x0 * 8);
                                clear_d32s8_stencil_neon(row, count, s8);
                            }
                            continue;
                        }
                        for py in bounds.min_y..bounds.max_y {
                            let row = base_ptr.add((py as usize) * stride + x0 * 8);
                            for i in 0..count {
                                *row.add(i * 8 + 4) = s8;
                            }
                        }
                    }
                    continue;
                }
                _ => {
                    for py in bounds.min_y..bounds.max_y {
                        for px in bounds.min_x..bounds.max_x {
                            write_depth_stencil_sample(
                                att,
                                px as u32,
                                py as u32,
                                sample,
                                do_d,
                                depth,
                                do_s,
                                s8,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub fn depth_compare(op: sys::VkCompareOp, src: f32, dst: f32) -> bool {
    match op {
        sys::VK_COMPARE_OP_NEVER => false,
        sys::VK_COMPARE_OP_LESS => src < dst,
        sys::VK_COMPARE_OP_EQUAL => src == dst,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => src <= dst,
        sys::VK_COMPARE_OP_GREATER => src > dst,
        sys::VK_COMPARE_OP_NOT_EQUAL => src != dst,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => src >= dst,
        sys::VK_COMPARE_OP_ALWAYS => true,
        _ => src < dst,
    }
}

#[inline]
pub fn stencil_compare(op: sys::VkCompareOp, ref_val: u8, dst_val: u8, mask: u8) -> bool {
    let r = ref_val & mask;
    let d = dst_val & mask;
    match op {
        sys::VK_COMPARE_OP_NEVER => false,
        sys::VK_COMPARE_OP_LESS => r < d,
        sys::VK_COMPARE_OP_EQUAL => r == d,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => r <= d,
        sys::VK_COMPARE_OP_GREATER => r > d,
        sys::VK_COMPARE_OP_NOT_EQUAL => r != d,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => r >= d,
        sys::VK_COMPARE_OP_ALWAYS => true,
        _ => true,
    }
}

#[inline]
pub fn apply_stencil_op(op: sys::VkStencilOp, dst: u8, reference: u8) -> u8 {
    match op {
        sys::VK_STENCIL_OP_KEEP => dst,
        sys::VK_STENCIL_OP_ZERO => 0,
        sys::VK_STENCIL_OP_REPLACE => reference,
        sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP => dst.saturating_add(1),
        sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP => dst.saturating_sub(1),
        sys::VK_STENCIL_OP_INVERT => !dst,
        sys::VK_STENCIL_OP_INCREMENT_AND_WRAP => dst.wrapping_add(1),
        sys::VK_STENCIL_OP_DECREMENT_AND_WRAP => dst.wrapping_sub(1),
        _ => dst,
    }
}

#[inline]
pub fn mask_stencil_write(old_s: u8, new_s: u8, write_mask: u8) -> u8 {
    (old_s & !write_mask) | (new_s & write_mask)
}

// ============================================================================
// Const-Generic Wave-Level Depth / Stencil Accessors (Resolved Once Per Draw)
// ============================================================================

/// Summary returned by a wave-level depth/stencil accessor for downstream Color ROP
/// and per-tile Hi-Z updates.
#[derive(Copy, Clone, Debug)]
pub struct DepthTileSummary {
    pub surviving_mask: u64,
    pub wrote_any_depth: bool,
    pub written_z_min: f32,
    pub written_z_max: f32,
    pub written_depth_count: u32,
}

/// Pre-resolved wave-level Early-Z pre-rejection function (`FMT × VkCompareOp`).
pub type EarlyZWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
) -> u64;

/// Pre-resolved wave-level Depth/Stencil test & writeback function.
pub type DsWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_face: &StencilFaceState,
) -> DepthTileSummary;

#[inline(always)]
const fn ds_fmt_bpp<const FMT: u32>() -> usize {
    match FMT {
        sys::VK_FORMAT_S8_UINT => 1,
        sys::VK_FORMAT_D16_UNORM => 2,
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => 8,
        _ => 4,
    }
}

#[inline(always)]
const fn ds_fmt_has_depth<const FMT: u32>() -> bool {
    FMT != sys::VK_FORMAT_S8_UINT
}

#[inline(always)]
const fn ds_fmt_has_stencil<const FMT: u32>() -> bool {
    matches!(
        FMT,
        sys::VK_FORMAT_S8_UINT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

#[inline(always)]
unsafe fn read_depth_const<const FMT: u32>(p: *const u8) -> f32 {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            ((core::ptr::read_unaligned(p as *const u32) & 0x00FF_FFFF) as f32) * D24_INV
        }
        sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            core::ptr::read_unaligned(p as *const f32)
        }
        sys::VK_FORMAT_D16_UNORM => (core::ptr::read_unaligned(p as *const u16) as f32) * D16_INV,
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            ((core::ptr::read_unaligned(p as *const u32) & 0xFFFF) as f32) * D16_INV
        }
        _ => 1.0,
    }
}

#[inline(always)]
unsafe fn write_depth_only_const<const FMT: u32>(p: *mut u8, depth: f32) {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = core::ptr::read_unaligned(ptr32);
            core::ptr::write_unaligned(ptr32, (cur & 0xFF00_0000) | quantize_d24(depth));
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            core::ptr::write_unaligned(p as *mut u32, quantize_d24(depth));
        }
        sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            core::ptr::write_unaligned(p as *mut f32, depth);
        }
        sys::VK_FORMAT_D16_UNORM => {
            core::ptr::write_unaligned(p as *mut u16, quantize_d16(depth));
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = core::ptr::read_unaligned(ptr32);
            core::ptr::write_unaligned(ptr32, (cur & 0xFFFF_0000) | (quantize_d16(depth) as u32));
        }
        _ => {}
    }
}

#[inline(always)]
unsafe fn read_ds_const<const FMT: u32>(p: *const u8) -> (f32, u8) {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0x00FF_FFFF) as f32) * D24_INV, (v >> 24) as u8)
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => (core::ptr::read_unaligned(p as *const f32), *p.add(4)),
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            (((v & 0xFFFF) as f32) * D16_INV, ((v >> 16) & 0xFF) as u8)
        }
        sys::VK_FORMAT_S8_UINT => (1.0, *p),
        _ => (read_depth_const::<FMT>(p), 0),
    }
}

#[inline(always)]
unsafe fn write_ds_const<const FMT: u32>(
    p: *mut u8,
    write_depth: bool,
    depth: f32,
    write_stencil: bool,
    stencil: u8,
) {
    match FMT {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth { quantize_d24(depth) } else { cur & 0x00FF_FFFF };
            let s = if write_stencil { (stencil as u32) << 24 } else { cur & 0xFF00_0000 };
            core::ptr::write_unaligned(ptr32, d | s);
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            if write_depth {
                core::ptr::write_unaligned(p as *mut f32, depth);
            }
            if write_stencil {
                *p.add(4) = stencil;
            }
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            let ptr32 = p as *mut u32;
            let cur = if write_depth && write_stencil {
                0
            } else {
                core::ptr::read_unaligned(ptr32)
            };
            let d = if write_depth { quantize_d16(depth) as u32 } else { cur & 0xFFFF };
            let s = if write_stencil { (stencil as u32) << 16 } else { cur & 0x00FF_0000 };
            core::ptr::write_unaligned(ptr32, d | s);
        }
        sys::VK_FORMAT_S8_UINT => {
            if write_stencil {
                *p = stencil;
            }
        }
        _ => {
            if write_depth {
                write_depth_only_const::<FMT>(p, depth);
            }
        }
    }
}

#[inline(always)]
fn depth_cmp_const<const CMP: u32>(src: f32, dst: f32) -> bool {
    match CMP {
        sys::VK_COMPARE_OP_NEVER => false,
        sys::VK_COMPARE_OP_LESS => src < dst,
        sys::VK_COMPARE_OP_EQUAL => src == dst,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => src <= dst,
        sys::VK_COMPARE_OP_GREATER => src > dst,
        sys::VK_COMPARE_OP_NOT_EQUAL => src != dst,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => src >= dst,
        sys::VK_COMPARE_OP_ALWAYS => true,
        _ => src < dst,
    }
}

unsafe fn early_z_wave_impl<const FMT: u32, const CMP: u32>(
    att: &ActiveAttachment,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
) -> u64 {
    if CMP == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if CMP == sys::VK_COMPARE_OP_NEVER {
        return 0;
    }
    let bpp = ds_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let mut m = live_mask;
    let mut surviving = 0u64;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let z_quad = (quad_base as usize) + (lane >> 2);
        if z_quad >= 16 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[z_quad];
        let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
        if px < 0 || py < 0 {
            continue;
        }
        let (ux, uy) = (px as u32, py as u32);
        if ux < w && uy < h {
            let src_z = quantize_depth_const::<FMT>(tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5));
            let p = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
            let dst_z = read_depth_const::<FMT>(p);
            if depth_cmp_const::<CMP>(src_z, dst_z) {
                surviving |= 1u64 << lane;
            }
        }
    }
    surviving
}

unsafe fn ds_wave_depth_only_impl<const FMT: u32, const CMP: u32, const WRITE_D: bool>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    _out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    _depth_test: bool,
    _depth_write: bool,
    _depth_cmp: sys::VkCompareOp,
    _stencil_face: &StencilFaceState,
) -> DepthTileSummary {
    if hiz_reject || CMP == sys::VK_COMPARE_OP_NEVER {
        return DepthTileSummary {
            surviving_mask: 0,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        };
    }
    let bpp = ds_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;

    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;

    // Fast full-8×8-tile SSE2 path for D32_SFLOAT when Hi-Z / Early-Z already passed all 64 pixels.
    #[cfg(target_arch = "x86_64")]
    if FMT == sys::VK_FORMAT_D32_SFLOAT
        && (early_z_passed || CMP == sys::VK_COMPARE_OP_ALWAYS)
        && live_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
    {
        if !WRITE_D {
            return DepthTileSummary {
                surviving_mask: u64::MAX,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            };
        }
        use core::arch::x86_64::*;
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let z_ptr = out_depth.as_ptr();
        let mut vmin = _mm_set1_ps(f32::INFINITY);
        let mut vmax = _mm_set1_ps(f32::NEG_INFINITY);
        for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let lane = q * 4;
            let zv = _mm_loadu_ps(z_ptr.add(lane));
            vmin = _mm_min_ps(vmin, zv);
            vmax = _mm_max_ps(vmax, zv);
            let zi = _mm_castps_si128(zv);
            let lo = _mm_cvtsi128_si64(zi) as u64;
            let hi = _mm_cvtsi128_si64(_mm_srli_si128(zi, 8)) as u64;
            let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
            let row1 = row0.add(row_stride);
            core::ptr::write_unaligned(row0 as *mut u64, lo);
            core::ptr::write_unaligned(row1 as *mut u64, hi);
        }
        let mut mins = [0.0f32; 4];
        let mut maxs = [0.0f32; 4];
        _mm_storeu_ps(mins.as_mut_ptr(), vmin);
        _mm_storeu_ps(maxs.as_mut_ptr(), vmax);
        let mut z_lo = f32::INFINITY;
        let mut z_hi = f32::NEG_INFINITY;
        for i in 0..4 {
            if mins[i].is_nan() || maxs[i].is_nan() {
                z_lo = f32::NEG_INFINITY;
                z_hi = f32::INFINITY;
                break;
            }
            z_lo = z_lo.min(mins[i]);
            z_hi = z_hi.max(maxs[i]);
        }
        return DepthTileSummary {
            surviving_mask: u64::MAX,
            wrote_any_depth: true,
            written_z_min: z_lo,
            written_z_max: z_hi,
            written_depth_count: 64,
        };
    }

    // Fast full-8×8-tile ARMv8.0-A NEON path for D32_SFLOAT when Hi-Z / Early-Z passed all 64 pixels.
    #[cfg(target_arch = "aarch64")]
    if FMT == sys::VK_FORMAT_D32_SFLOAT
        && (early_z_passed || CMP == sys::VK_COMPARE_OP_ALWAYS)
        && live_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
    {
        if !WRITE_D {
            return DepthTileSummary {
                surviving_mask: u64::MAX,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            };
        }
        use core::arch::aarch64::*;
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let z_ptr = out_depth.as_ptr();
        let mut vmin = vdupq_n_f32(f32::INFINITY);
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let lane = q * 4;
            let zv = vld1q_f32(z_ptr.add(lane));
            vmin = vminq_f32(vmin, zv);
            vmax = vmaxq_f32(vmax, zv);
            let z64 = vreinterpretq_u64_f32(zv);
            let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
            let row1 = row0.add(row_stride);
            core::ptr::write_unaligned(row0 as *mut u64, vgetq_lane_u64::<0>(z64));
            core::ptr::write_unaligned(row1 as *mut u64, vgetq_lane_u64::<1>(z64));
        }
        let (z_lo, z_hi) = hmin_hmax_128_neon(vmin, vmax);
        return DepthTileSummary {
            surviving_mask: u64::MAX,
            wrote_any_depth: true,
            written_z_min: z_lo,
            written_z_max: z_hi,
            written_depth_count: 64,
        };
    }

    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let z_quad = (quad_base as usize) + (lane >> 2);
        if z_quad >= 16 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[z_quad];
        let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
        if px < 0 || py < 0 {
            continue;
        }
        let (ux, uy) = (px as u32, py as u32);
        if ux >= w || uy >= h {
            continue;
        }
        let p = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let src_z = quantize_depth_const::<FMT>(out_depth[lane]);
        let pass = if early_z_passed || CMP == sys::VK_COMPARE_OP_ALWAYS {
            true
        } else {
            let dst_z = read_depth_const::<FMT>(p);
            depth_cmp_const::<CMP>(src_z, dst_z)
        };
        if !pass {
            continue;
        }
        surviving |= 1u64 << lane;
        if WRITE_D {
            write_depth_only_const::<FMT>(p, src_z);
            wrote_any = true;
            accum_z_bounds(&mut z_min, &mut z_max, src_z);
            write_cnt += 1;
        }
    }

    DepthTileSummary {
        surviving_mask: surviving,
        wrote_any_depth: wrote_any,
        written_z_min: z_min,
        written_z_max: z_max,
        written_depth_count: write_cnt,
    }
}

unsafe fn ds_wave_stencil_impl<const FMT: u32>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_face: &StencilFaceState,
) -> DepthTileSummary {
    let bpp = ds_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let has_d = ds_fmt_has_depth::<FMT>();
    let has_s = ds_fmt_has_stencil::<FMT>();
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;

    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;

    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let z_quad = (quad_base as usize) + (lane >> 2);
        if z_quad >= 16 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[z_quad];
        let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
        if px < 0 || py < 0 {
            continue;
        }
        let (ux, uy) = (px as u32, py as u32);
        if ux >= w || uy >= h {
            continue;
        }
        let p = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let (dst_z, dst_s) = read_ds_const::<FMT>(p);
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };

        if has_s && !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
            let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                write_ds_const::<FMT>(p, false, 0.0, true, masked);
            }
            continue;
        }

        let src_z = quantize_depth_const::<FMT>(out_depth[lane]);
        let depth_pass = if depth_test && has_d {
            if early_z_passed {
                true
            } else if hiz_reject {
                false
            } else {
                depth_compare(depth_cmp, src_z, dst_z)
            }
        } else {
            true
        };

        if !depth_pass {
            if has_s {
                let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    write_ds_const::<FMT>(p, false, 0.0, true, masked);
                }
            }
            continue;
        }

        surviving |= 1u64 << lane;
        let mut new_s = dst_s;
        let mut write_s = false;
        if has_s {
            let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                new_s = masked;
                write_s = true;
            }
        }
        let write_d = depth_test && depth_write && has_d;
        if write_d || write_s {
            write_ds_const::<FMT>(p, write_d, src_z, write_s, new_s);
            if write_d {
                wrote_any = true;
                z_min = z_min.min(src_z);
                z_max = z_max.max(src_z);
                write_cnt += 1;
            }
        }
    }

    DepthTileSummary {
        surviving_mask: surviving,
        wrote_any_depth: wrote_any,
        written_z_min: z_min,
        written_z_max: z_max,
        written_depth_count: write_cnt,
    }
}

macro_rules! dispatch_early_z_cmp {
    ($fmt:expr, $cmp:expr) => {
        match $cmp {
            sys::VK_COMPARE_OP_NEVER => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_NEVER }>,
            sys::VK_COMPARE_OP_LESS => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }>,
            sys::VK_COMPARE_OP_EQUAL => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_EQUAL }>,
            sys::VK_COMPARE_OP_LESS_OR_EQUAL => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_LESS_OR_EQUAL }>
            }
            sys::VK_COMPARE_OP_GREATER => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER }>
            }
            sys::VK_COMPARE_OP_NOT_EQUAL => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_NOT_EQUAL }>
            }
            sys::VK_COMPARE_OP_GREATER_OR_EQUAL => {
                early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER_OR_EQUAL }>
            }
            sys::VK_COMPARE_OP_ALWAYS => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_ALWAYS }>,
            _ => early_z_wave_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }>,
        }
    };
}

macro_rules! dispatch_ds_depth_cmp {
    ($fmt:expr, $cmp:expr, $wd:expr) => {
        match ($cmp, $wd) {
            (sys::VK_COMPARE_OP_NEVER, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NEVER }, false>
            }
            (sys::VK_COMPARE_OP_NEVER, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NEVER }, true>
            }
            (sys::VK_COMPARE_OP_LESS, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, false>
            }
            (sys::VK_COMPARE_OP_LESS, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, true>
            }
            (sys::VK_COMPARE_OP_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_LESS_OR_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS_OR_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_LESS_OR_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS_OR_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_GREATER, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER }, false>
            }
            (sys::VK_COMPARE_OP_GREATER, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER }, true>
            }
            (sys::VK_COMPARE_OP_NOT_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NOT_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_NOT_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_NOT_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_GREATER_OR_EQUAL, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER_OR_EQUAL }, false>
            }
            (sys::VK_COMPARE_OP_GREATER_OR_EQUAL, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_GREATER_OR_EQUAL }, true>
            }
            (sys::VK_COMPARE_OP_ALWAYS, false) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_ALWAYS }, false>
            }
            (sys::VK_COMPARE_OP_ALWAYS, true) => {
                ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_ALWAYS }, true>
            }
            (_, false) => ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, false>,
            (_, true) => ds_wave_depth_only_impl::<$fmt, { sys::VK_COMPARE_OP_LESS }, true>,
        }
    };
}

/// Resolve the monomorphized Early-Z wave function once per draw.
pub fn resolve_early_z_fn(format: sys::VkFormat, cmp: sys::VkCompareOp) -> EarlyZWaveFn {
    match format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_D24_UNORM_S8_UINT }, cmp)
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_X8_D24_UNORM_PACK32 }, cmp)
        }
        sys::VK_FORMAT_D32_SFLOAT => dispatch_early_z_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, cmp),
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_D32_SFLOAT_S8_UINT }, cmp)
        }
        sys::VK_FORMAT_D16_UNORM => dispatch_early_z_cmp!({ sys::VK_FORMAT_D16_UNORM }, cmp),
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            dispatch_early_z_cmp!({ sys::VK_FORMAT_D16_UNORM_S8_UINT }, cmp)
        }
        _ => dispatch_early_z_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, cmp),
    }
}

/// Resolve the monomorphized Depth/Stencil wave function once per draw.
/// Returns `None` when neither depth nor stencil testing/writing is active.
pub fn resolve_ds_wave_fn(
    format: sys::VkFormat,
    depth_test: bool,
    depth_write: bool,
    cmp: sys::VkCompareOp,
    stencil_test: bool,
) -> Option<DsWaveFn> {
    let has_d = format_has_depth(format);
    let has_s = format_has_stencil(format);
    if stencil_test && has_s {
        return Some(match format {
            sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                ds_wave_stencil_impl::<{ sys::VK_FORMAT_D24_UNORM_S8_UINT }>
            }
            sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                ds_wave_stencil_impl::<{ sys::VK_FORMAT_D32_SFLOAT_S8_UINT }>
            }
            sys::VK_FORMAT_D16_UNORM_S8_UINT => {
                ds_wave_stencil_impl::<{ sys::VK_FORMAT_D16_UNORM_S8_UINT }>
            }
            sys::VK_FORMAT_S8_UINT => ds_wave_stencil_impl::<{ sys::VK_FORMAT_S8_UINT }>,
            _ => ds_wave_stencil_impl::<{ sys::VK_FORMAT_D24_UNORM_S8_UINT }>,
        });
    }
    if !has_d || (!depth_test && !depth_write) {
        return None;
    }
    let eff_cmp = if depth_test {
        cmp
    } else {
        sys::VK_COMPARE_OP_ALWAYS
    };
    let eff_write = depth_test && depth_write;
    if !depth_test && !eff_write {
        return None;
    }
    Some(match format {
        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D24_UNORM_S8_UINT }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_X8_D24_UNORM_PACK32 }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D32_SFLOAT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D32_SFLOAT_S8_UINT }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D16_UNORM => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D16_UNORM }, eff_cmp, eff_write)
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D16_UNORM_S8_UINT }, eff_cmp, eff_write)
        }
        _ => dispatch_ds_depth_cmp!({ sys::VK_FORMAT_D32_SFLOAT }, eff_cmp, eff_write),
    })
}

// ============================================================================
// Quad-Linear L1-Cached 32bpp Depth/Stencil Wave Paths (AVX2 for D32_SFLOAT)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_cmp_f32(
    src: core::arch::x86_64::__m256,
    dst: core::arch::x86_64::__m256,
    cmp: sys::VkCompareOp,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    match cmp {
        sys::VK_COMPARE_OP_LESS => _mm256_cmp_ps(src, dst, _CMP_LT_OQ),
        sys::VK_COMPARE_OP_EQUAL => _mm256_cmp_ps(src, dst, _CMP_EQ_OQ),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => _mm256_cmp_ps(src, dst, _CMP_LE_OQ),
        sys::VK_COMPARE_OP_GREATER => _mm256_cmp_ps(src, dst, _CMP_GT_OQ),
        sys::VK_COMPARE_OP_NOT_EQUAL => _mm256_cmp_ps(src, dst, _CMP_NEQ_UQ),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => _mm256_cmp_ps(src, dst, _CMP_GE_OQ),
        sys::VK_COMPARE_OP_ALWAYS => _mm256_castsi256_ps(_mm256_set1_epi32(-1)),
        _ => _mm256_setzero_ps(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn early_z_tile_d32f_avx2(
    z_tile: &[f32; 64],
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    use core::arch::x86_64::*;
    let off_x = _mm256_setr_ps(0.5, 1.5, 0.5, 1.5, 2.5, 3.5, 2.5, 3.5);
    let off_y = _mm256_setr_ps(0.5, 0.5, 1.5, 1.5, 0.5, 0.5, 1.5, 1.5);
    let dx0 = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tile_px_x as f32), off_x), _mm256_set1_ps(tri.x0));
    let dy0 = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tile_px_y as f32), off_y), _mm256_set1_ps(tri.y0));
    let db1_dx = _mm256_set1_ps(tri.db1_dx);
    let db1_dy = _mm256_set1_ps(tri.db1_dy);
    let db2_dx = _mm256_set1_ps(tri.db2_dx);
    let db2_dy = _mm256_set1_ps(tri.db2_dy);
    let b1_0 = _mm256_fmadd_ps(dy0, db1_dy, _mm256_mul_ps(dx0, db1_dx));
    let b2_0 = _mm256_fmadd_ps(dy0, db2_dy, _mm256_mul_ps(dx0, db2_dx));
    let z0 = _mm256_set1_ps(tri.z0);
    let dz10 = _mm256_set1_ps(tri.dz10);
    let dz20 = _mm256_set1_ps(tri.dz20);
    let zmin = _mm256_set1_ps(tri.z_clamp_min);
    let zmax = _mm256_set1_ps(tri.z_clamp_max);

    const PAIR_OFFS: [(f32, f32); 8] = [
        (0.0, 0.0),
        (0.0, 2.0),
        (4.0, 0.0),
        (4.0, 2.0),
        (0.0, 4.0),
        (0.0, 6.0),
        (4.0, 4.0),
        (4.0, 6.0),
    ];
    let zp = z_tile.as_ptr();
    let mut pass_mask = 0u64;
    for (i, &(ox, oy)) in PAIR_OFFS.iter().enumerate() {
        let lane = i * 8;
        if ((live_mask >> lane) & 0xFF) == 0 {
            continue;
        }
        let ox_v = _mm256_set1_ps(ox);
        let oy_v = _mm256_set1_ps(oy);
        let b1 = _mm256_fmadd_ps(oy_v, db1_dy, _mm256_fmadd_ps(ox_v, db1_dx, b1_0));
        let b2 = _mm256_fmadd_ps(oy_v, db2_dy, _mm256_fmadd_ps(ox_v, db2_dx, b2_0));
        let z_raw = _mm256_fmadd_ps(b2, dz20, _mm256_fmadd_ps(b1, dz10, z0));
        let src_z = _mm256_min_ps(_mm256_max_ps(z_raw, zmin), zmax);
        let dst_z = _mm256_loadu_ps(zp.add(lane));
        let cm = avx2_cmp_f32(src_z, dst_z, cmp);
        let bits = (_mm256_movemask_ps(cm) as u32 & 0xFF) as u64;
        pass_mask |= bits << lane;
    }
    pass_mask & live_mask
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_cmp_f32(
    src: core::arch::aarch64::float32x4_t,
    dst: core::arch::aarch64::float32x4_t,
    cmp: sys::VkCompareOp,
) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::*;
    match cmp {
        sys::VK_COMPARE_OP_LESS => vcltq_f32(src, dst),
        sys::VK_COMPARE_OP_EQUAL => vceqq_f32(src, dst),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => vcleq_f32(src, dst),
        sys::VK_COMPARE_OP_GREATER => vcgtq_f32(src, dst),
        sys::VK_COMPARE_OP_NOT_EQUAL => vmvnq_u32(vceqq_f32(src, dst)),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => vcgeq_f32(src, dst),
        sys::VK_COMPARE_OP_ALWAYS => vdupq_n_u32(u32::MAX),
        _ => vdupq_n_u32(0),
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn early_z_tile_d32f_neon(
    z_tile: &[f32; 64],
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    use core::arch::aarch64::*;
    const OFF_X: [f32; 4] = [0.5, 1.5, 0.5, 1.5];
    const OFF_Y: [f32; 4] = [0.5, 0.5, 1.5, 1.5];
    const BIT_W: [u32; 4] = [1, 2, 4, 8];
    let off_x = vld1q_f32(OFF_X.as_ptr());
    let off_y = vld1q_f32(OFF_Y.as_ptr());
    let bit_weights = vld1q_u32(BIT_W.as_ptr());
    let dx0 = vsubq_f32(vaddq_f32(vdupq_n_f32(tile_px_x as f32), off_x), vdupq_n_f32(tri.x0));
    let dy0 = vsubq_f32(vaddq_f32(vdupq_n_f32(tile_px_y as f32), off_y), vdupq_n_f32(tri.y0));
    let db1_dx = vdupq_n_f32(tri.db1_dx);
    let db1_dy = vdupq_n_f32(tri.db1_dy);
    let db2_dx = vdupq_n_f32(tri.db2_dx);
    let db2_dy = vdupq_n_f32(tri.db2_dy);
    let b1_0 = vfmaq_f32(vmulq_f32(dx0, db1_dx), dy0, db1_dy);
    let b2_0 = vfmaq_f32(vmulq_f32(dx0, db2_dx), dy0, db2_dy);
    let z0 = vdupq_n_f32(tri.z0);
    let dz10 = vdupq_n_f32(tri.dz10);
    let dz20 = vdupq_n_f32(tri.dz20);
    let zmin = vdupq_n_f32(tri.z_clamp_min);
    let zmax = vdupq_n_f32(tri.z_clamp_max);

    let zp = z_tile.as_ptr();
    let mut pass_mask = 0u64;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let lane = q * 4;
        if ((live_mask >> lane) & 0xF) == 0 {
            continue;
        }
        let ox_v = vdupq_n_f32(qx as f32);
        let oy_v = vdupq_n_f32(qy as f32);
        let b1 = vfmaq_f32(vfmaq_f32(b1_0, ox_v, db1_dx), oy_v, db1_dy);
        let b2 = vfmaq_f32(vfmaq_f32(b2_0, ox_v, db2_dx), oy_v, db2_dy);
        let z_raw = vfmaq_f32(vfmaq_f32(z0, b1, dz10), b2, dz20);
        let src_z = vminnmq_f32(vmaxnmq_f32(z_raw, zmin), zmax);
        let dst_z = vld1q_f32(zp.add(lane));
        let cm = neon_cmp_f32(src_z, dst_z, cmp);
        let bits = vaddvq_u32(vandq_u32(cm, bit_weights)) as u64;
        pass_mask |= bits << lane;
    }
    pass_mask & live_mask
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_cmp_nonneg_i32(
    src: core::arch::x86_64::__m256i,
    dst: core::arch::x86_64::__m256i,
    cmp: sys::VkCompareOp,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let all_ff = _mm256_set1_epi32(-1);
    match cmp {
        sys::VK_COMPARE_OP_NEVER => _mm256_setzero_si256(),
        sys::VK_COMPARE_OP_LESS => _mm256_cmpgt_epi32(dst, src),
        sys::VK_COMPARE_OP_EQUAL => _mm256_cmpeq_epi32(src, dst),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => _mm256_xor_si256(_mm256_cmpgt_epi32(src, dst), all_ff),
        sys::VK_COMPARE_OP_GREATER => _mm256_cmpgt_epi32(src, dst),
        sys::VK_COMPARE_OP_NOT_EQUAL => _mm256_xor_si256(_mm256_cmpeq_epi32(src, dst), all_ff),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => _mm256_xor_si256(_mm256_cmpgt_epi32(dst, src), all_ff),
        _ => all_ff,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_quantize_d24(z: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let zc = _mm256_min_ps(_mm256_max_ps(z, zero), one);
    let q = _mm256_cvtps_epi32(_mm256_mul_ps(zc, _mm256_set1_ps(D24_MAX)));
    _mm256_min_epi32(_mm256_max_epi32(q, _mm256_setzero_si256()), _mm256_set1_epi32(0x00FF_FFFF))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_quantize_d16(z: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let zc = _mm256_min_ps(_mm256_max_ps(z, zero), one);
    let q = _mm256_cvtps_epi32(_mm256_mul_ps(zc, _mm256_set1_ps(D16_MAX)));
    _mm256_min_epi32(_mm256_max_epi32(q, _mm256_setzero_si256()), _mm256_set1_epi32(0xFFFF))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn early_z_tile_d24_avx2(
    z_tile: &[u32; 64],
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    use core::arch::x86_64::*;
    let off_x = _mm256_setr_ps(0.5, 1.5, 0.5, 1.5, 2.5, 3.5, 2.5, 3.5);
    let off_y = _mm256_setr_ps(0.5, 0.5, 1.5, 1.5, 0.5, 0.5, 1.5, 1.5);
    let dx0 = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tile_px_x as f32), off_x), _mm256_set1_ps(tri.x0));
    let dy0 = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tile_px_y as f32), off_y), _mm256_set1_ps(tri.y0));
    let db1_dx = _mm256_set1_ps(tri.db1_dx);
    let db1_dy = _mm256_set1_ps(tri.db1_dy);
    let db2_dx = _mm256_set1_ps(tri.db2_dx);
    let db2_dy = _mm256_set1_ps(tri.db2_dy);
    let b1_0 = _mm256_fmadd_ps(dy0, db1_dy, _mm256_mul_ps(dx0, db1_dx));
    let b2_0 = _mm256_fmadd_ps(dy0, db2_dy, _mm256_mul_ps(dx0, db2_dx));
    let z0 = _mm256_set1_ps(tri.z0);
    let dz10 = _mm256_set1_ps(tri.dz10);
    let dz20 = _mm256_set1_ps(tri.dz20);
    let zmin = _mm256_set1_ps(tri.z_clamp_min);
    let zmax = _mm256_set1_ps(tri.z_clamp_max);
    let d24_mask = _mm256_set1_epi32(0x00FF_FFFF);

    const PAIR_OFFS: [(f32, f32); 8] = [
        (0.0, 0.0), (0.0, 2.0), (4.0, 0.0), (4.0, 2.0),
        (0.0, 4.0), (0.0, 6.0), (4.0, 4.0), (4.0, 6.0),
    ];
    let zp = z_tile.as_ptr();
    let mut pass_mask = 0u64;
    for (i, &(ox, oy)) in PAIR_OFFS.iter().enumerate() {
        let lane = i * 8;
        if ((live_mask >> lane) & 0xFF) == 0 {
            continue;
        }
        let ox_v = _mm256_set1_ps(ox);
        let oy_v = _mm256_set1_ps(oy);
        let b1 = _mm256_fmadd_ps(oy_v, db1_dy, _mm256_fmadd_ps(ox_v, db1_dx, b1_0));
        let b2 = _mm256_fmadd_ps(oy_v, db2_dy, _mm256_fmadd_ps(ox_v, db2_dx, b2_0));
        let z_raw = _mm256_fmadd_ps(b2, dz20, _mm256_fmadd_ps(b1, dz10, z0));
        let src_z = _mm256_min_ps(_mm256_max_ps(z_raw, zmin), zmax);
        let src_q = avx2_quantize_d24(src_z);
        let dst_q = _mm256_and_si256(_mm256_loadu_si256(zp.add(lane) as *const __m256i), d24_mask);
        let cm = avx2_cmp_nonneg_i32(src_q, dst_q, cmp);
        let bits = (_mm256_movemask_ps(_mm256_castsi256_ps(cm)) as u32 & 0xFF) as u64;
        pass_mask |= bits << lane;
    }
    pass_mask & live_mask
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn early_z_tile_d16_avx2(
    z_tile: *const u16,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    use core::arch::x86_64::*;
    let off_x = _mm256_setr_ps(0.5, 1.5, 0.5, 1.5, 2.5, 3.5, 2.5, 3.5);
    let off_y = _mm256_setr_ps(0.5, 0.5, 1.5, 1.5, 0.5, 0.5, 1.5, 1.5);
    let dx0 = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tile_px_x as f32), off_x), _mm256_set1_ps(tri.x0));
    let dy0 = _mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps(tile_px_y as f32), off_y), _mm256_set1_ps(tri.y0));
    let db1_dx = _mm256_set1_ps(tri.db1_dx);
    let db1_dy = _mm256_set1_ps(tri.db1_dy);
    let db2_dx = _mm256_set1_ps(tri.db2_dx);
    let db2_dy = _mm256_set1_ps(tri.db2_dy);
    let b1_0 = _mm256_fmadd_ps(dy0, db1_dy, _mm256_mul_ps(dx0, db1_dx));
    let b2_0 = _mm256_fmadd_ps(dy0, db2_dy, _mm256_mul_ps(dx0, db2_dx));
    let z0 = _mm256_set1_ps(tri.z0);
    let dz10 = _mm256_set1_ps(tri.dz10);
    let dz20 = _mm256_set1_ps(tri.dz20);
    let zmin = _mm256_set1_ps(tri.z_clamp_min);
    let zmax = _mm256_set1_ps(tri.z_clamp_max);

    const PAIR_OFFS: [(f32, f32); 8] = [
        (0.0, 0.0), (0.0, 2.0), (4.0, 0.0), (4.0, 2.0),
        (0.0, 4.0), (0.0, 6.0), (4.0, 4.0), (4.0, 6.0),
    ];
    let mut pass_mask = 0u64;
    for (i, &(ox, oy)) in PAIR_OFFS.iter().enumerate() {
        let lane = i * 8;
        if ((live_mask >> lane) & 0xFF) == 0 {
            continue;
        }
        let ox_v = _mm256_set1_ps(ox);
        let oy_v = _mm256_set1_ps(oy);
        let b1 = _mm256_fmadd_ps(oy_v, db1_dy, _mm256_fmadd_ps(ox_v, db1_dx, b1_0));
        let b2 = _mm256_fmadd_ps(oy_v, db2_dy, _mm256_fmadd_ps(ox_v, db2_dx, b2_0));
        let z_raw = _mm256_fmadd_ps(b2, dz20, _mm256_fmadd_ps(b1, dz10, z0));
        let src_z = _mm256_min_ps(_mm256_max_ps(z_raw, zmin), zmax);
        let src_q = avx2_quantize_d16(src_z);
        let dst_q = _mm256_cvtepu16_epi32(_mm_loadu_si128(z_tile.add(lane) as *const __m128i));
        let cm = avx2_cmp_nonneg_i32(src_q, dst_q, cmp);
        let bits = (_mm256_movemask_ps(_mm256_castsi256_ps(cm)) as u32 & 0xFF) as u64;
        pass_mask |= bits << lane;
    }
    pass_mask & live_mask
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_cmp_u32(
    src: core::arch::aarch64::uint32x4_t,
    dst: core::arch::aarch64::uint32x4_t,
    cmp: sys::VkCompareOp,
) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::*;
    match cmp {
        sys::VK_COMPARE_OP_NEVER => vdupq_n_u32(0),
        sys::VK_COMPARE_OP_LESS => vcltq_u32(src, dst),
        sys::VK_COMPARE_OP_EQUAL => vceqq_u32(src, dst),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => vcleq_u32(src, dst),
        sys::VK_COMPARE_OP_GREATER => vcgtq_u32(src, dst),
        sys::VK_COMPARE_OP_NOT_EQUAL => vmvnq_u32(vceqq_u32(src, dst)),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => vcgeq_u32(src, dst),
        _ => vdupq_n_u32(u32::MAX),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_cmp_u16(
    src: core::arch::aarch64::uint16x8_t,
    dst: core::arch::aarch64::uint16x8_t,
    cmp: sys::VkCompareOp,
) -> core::arch::aarch64::uint16x8_t {
    use core::arch::aarch64::*;
    match cmp {
        sys::VK_COMPARE_OP_NEVER => vdupq_n_u16(0),
        sys::VK_COMPARE_OP_LESS => vcltq_u16(src, dst),
        sys::VK_COMPARE_OP_EQUAL => vceqq_u16(src, dst),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => vcleq_u16(src, dst),
        sys::VK_COMPARE_OP_GREATER => vcgtq_u16(src, dst),
        sys::VK_COMPARE_OP_NOT_EQUAL => vmvnq_u16(vceqq_u16(src, dst)),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => vcgeq_u16(src, dst),
        _ => vdupq_n_u16(u16::MAX),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_quantize_d24(z: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::*;
    let zc = vminnmq_f32(vmaxnmq_f32(z, vdupq_n_f32(0.0)), vdupq_n_f32(1.0));
    vminq_u32(vcvtnq_u32_f32(vmulq_n_f32(zc, D24_MAX)), vdupq_n_u32(0x00FF_FFFF))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_quantize_d16_4(z: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::uint16x4_t {
    use core::arch::aarch64::*;
    let zc = vminnmq_f32(vmaxnmq_f32(z, vdupq_n_f32(0.0)), vdupq_n_f32(1.0));
    vmovn_u32(vminq_u32(vcvtnq_u32_f32(vmulq_n_f32(zc, D16_MAX)), vdupq_n_u32(0xFFFF)))
}

#[cfg(target_arch = "aarch64")]
unsafe fn early_z_tile_d24_neon(
    z_tile: &[u32; 64],
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    use core::arch::aarch64::*;
    const OFF_X: [f32; 4] = [0.5, 1.5, 0.5, 1.5];
    const OFF_Y: [f32; 4] = [0.5, 0.5, 1.5, 1.5];
    const BIT_W: [u32; 4] = [1, 2, 4, 8];
    let off_x = vld1q_f32(OFF_X.as_ptr());
    let off_y = vld1q_f32(OFF_Y.as_ptr());
    let bit_weights = vld1q_u32(BIT_W.as_ptr());
    let dx0 = vsubq_f32(vaddq_f32(vdupq_n_f32(tile_px_x as f32), off_x), vdupq_n_f32(tri.x0));
    let dy0 = vsubq_f32(vaddq_f32(vdupq_n_f32(tile_px_y as f32), off_y), vdupq_n_f32(tri.y0));
    let db1_dx = vdupq_n_f32(tri.db1_dx);
    let db1_dy = vdupq_n_f32(tri.db1_dy);
    let db2_dx = vdupq_n_f32(tri.db2_dx);
    let db2_dy = vdupq_n_f32(tri.db2_dy);
    let b1_0 = vfmaq_f32(vmulq_f32(dx0, db1_dx), dy0, db1_dy);
    let b2_0 = vfmaq_f32(vmulq_f32(dx0, db2_dx), dy0, db2_dy);
    let z0 = vdupq_n_f32(tri.z0);
    let dz10 = vdupq_n_f32(tri.dz10);
    let dz20 = vdupq_n_f32(tri.dz20);
    let zmin = vdupq_n_f32(tri.z_clamp_min);
    let zmax = vdupq_n_f32(tri.z_clamp_max);
    let d24_mask = vdupq_n_u32(0x00FF_FFFF);

    let zp = z_tile.as_ptr();
    let mut pass_mask = 0u64;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let lane = q * 4;
        if ((live_mask >> lane) & 0xF) == 0 {
            continue;
        }
        let ox_v = vdupq_n_f32(qx as f32);
        let oy_v = vdupq_n_f32(qy as f32);
        let b1 = vfmaq_f32(vfmaq_f32(b1_0, ox_v, db1_dx), oy_v, db1_dy);
        let b2 = vfmaq_f32(vfmaq_f32(b2_0, ox_v, db2_dx), oy_v, db2_dy);
        let z_raw = vfmaq_f32(vfmaq_f32(z0, b1, dz10), b2, dz20);
        let src_z = vminnmq_f32(vmaxnmq_f32(z_raw, zmin), zmax);
        let src_q = neon_quantize_d24(src_z);
        let dst_q = vandq_u32(vld1q_u32(zp.add(lane)), d24_mask);
        let cm = neon_cmp_u32(src_q, dst_q, cmp);
        let bits = vaddvq_u32(vandq_u32(cm, bit_weights)) as u64;
        pass_mask |= bits << lane;
    }
    pass_mask & live_mask
}

#[cfg(target_arch = "aarch64")]
unsafe fn early_z_tile_d16_neon(
    z_tile: *const u16,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    live_mask: u64,
) -> u64 {
    use core::arch::aarch64::*;
    const OFF_X: [f32; 4] = [0.5, 1.5, 0.5, 1.5];
    const OFF_Y: [f32; 4] = [0.5, 0.5, 1.5, 1.5];
    const BIT_W8: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    let off_x = vld1q_f32(OFF_X.as_ptr());
    let off_y = vld1q_f32(OFF_Y.as_ptr());
    let bit_w8 = vld1q_u16(BIT_W8.as_ptr());
    let dx0 = vsubq_f32(vaddq_f32(vdupq_n_f32(tile_px_x as f32), off_x), vdupq_n_f32(tri.x0));
    let dy0 = vsubq_f32(vaddq_f32(vdupq_n_f32(tile_px_y as f32), off_y), vdupq_n_f32(tri.y0));
    let db1_dx = vdupq_n_f32(tri.db1_dx);
    let db1_dy = vdupq_n_f32(tri.db1_dy);
    let db2_dx = vdupq_n_f32(tri.db2_dx);
    let db2_dy = vdupq_n_f32(tri.db2_dy);
    let b1_0 = vfmaq_f32(vmulq_f32(dx0, db1_dx), dy0, db1_dy);
    let b2_0 = vfmaq_f32(vmulq_f32(dx0, db2_dx), dy0, db2_dy);
    let z0 = vdupq_n_f32(tri.z0);
    let dz10 = vdupq_n_f32(tri.dz10);
    let dz20 = vdupq_n_f32(tri.dz20);
    let zmin = vdupq_n_f32(tri.z_clamp_min);
    let zmax = vdupq_n_f32(tri.z_clamp_max);

    let mut pass_mask = 0u64;
    let mut q = 0usize;
    while q < 16 {
        let lane = q * 4;
        if ((live_mask >> lane) & 0xFF) != 0 {
            let (qx0, qy0) = Z_ORDER_QUAD_OFFSETS[q];
            let (qx1, qy1) = Z_ORDER_QUAD_OFFSETS[q + 1];
            let b1a = vfmaq_f32(vfmaq_f32(b1_0, vdupq_n_f32(qx0 as f32), db1_dx), vdupq_n_f32(qy0 as f32), db1_dy);
            let b2a = vfmaq_f32(vfmaq_f32(b2_0, vdupq_n_f32(qx0 as f32), db2_dx), vdupq_n_f32(qy0 as f32), db2_dy);
            let za = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(vfmaq_f32(z0, b1a, dz10), b2a, dz20), zmin), zmax);
            let b1b = vfmaq_f32(vfmaq_f32(b1_0, vdupq_n_f32(qx1 as f32), db1_dx), vdupq_n_f32(qy1 as f32), db1_dy);
            let b2b = vfmaq_f32(vfmaq_f32(b2_0, vdupq_n_f32(qx1 as f32), db2_dx), vdupq_n_f32(qy1 as f32), db2_dy);
            let zb = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(vfmaq_f32(z0, b1b, dz10), b2b, dz20), zmin), zmax);
            let src_q = vcombine_u16(neon_quantize_d16_4(za), neon_quantize_d16_4(zb));
            let dst_q = vld1q_u16(z_tile.add(lane));
            let cm = neon_cmp_u16(src_q, dst_q, cmp);
            let bits = vaddvq_u16(vandq_u16(cm, bit_w8)) as u64;
            pass_mask |= bits << lane;
        }
        q += 2;
    }
    pass_mask & live_mask
}

/// Early-Z test directly against an L1-resident quad-linear 8×8 `TileU32` depth tile.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_z_tile_32(
    tile: &TileU32,
    format: sys::VkFormat,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
) -> u64 {
    if cmp == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if cmp == sys::VK_COMPARE_OP_NEVER {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if interior && quad_base == 0 && crate::rop::has_avx2_fma() {
        if format == sys::VK_FORMAT_D32_SFLOAT {
            return early_z_tile_d32f_avx2(tile.as_f32_slice(), cmp, tri, tile_px_x, tile_px_y, live_mask);
        }
        return early_z_tile_d24_avx2(&tile.0, cmp, tri, tile_px_x, tile_px_y, live_mask);
    }
    #[cfg(target_arch = "aarch64")]
    if interior && quad_base == 0 {
        if format == sys::VK_FORMAT_D32_SFLOAT {
            return early_z_tile_d32f_neon(tile.as_f32_slice(), cmp, tri, tile_px_x, tile_px_y, live_mask);
        }
        return early_z_tile_d24_neon(&tile.0, cmp, tri, tile_px_x, tile_px_y, live_mask);
    }

    let base_lane = (quad_base as usize) * 4;
    let mut m = live_mask;
    let mut surviving = 0u64;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let src_z_raw = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5);
        let (src_z, dst_z) = if format == sys::VK_FORMAT_D32_SFLOAT {
            (src_z_raw, f32::from_bits(tile.0[tlane]))
        } else {
            (
                (quantize_d24(src_z_raw) as f32) * D24_INV,
                ((tile.0[tlane] & 0x00FF_FFFF) as f32) * D24_INV,
            )
        };
        if depth_compare(cmp, src_z, dst_z) {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hmin_hmax_256(
    vmin: core::arch::x86_64::__m256,
    vmax: core::arch::x86_64::__m256,
) -> (f32, f32) {
    use core::arch::x86_64::*;
    let mut mins = [0.0f32; 8];
    let mut maxs = [0.0f32; 8];
    _mm256_storeu_ps(mins.as_mut_ptr(), vmin);
    _mm256_storeu_ps(maxs.as_mut_ptr(), vmax);
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..8 {
        if mins[i].is_nan() || maxs[i].is_nan() {
            return (f32::NEG_INFINITY, f32::INFINITY);
        }
        lo = lo.min(mins[i]);
        hi = hi.max(maxs[i]);
    }
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_expand_u8_to_f32_mask(m8: u8) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let mv = _mm256_set1_epi32(m8 as i32);
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(mv, bits), bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ds_tile_d32f_avx2(
    z_tile: &mut [f32; 64],
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    use core::arch::x86_64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let sp = out_depth.as_ptr();
    let dp = z_tile.as_mut_ptr();
    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = _mm256_set1_ps(f32::INFINITY);
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut lane = 0usize;
        if live_mask == u64::MAX {
            while lane < 64 {
                let zv = _mm256_loadu_ps(sp.add(lane));
                vmin = _mm256_min_ps(vmin, zv);
                vmax = _mm256_max_ps(vmax, zv);
                _mm256_storeu_ps(dp.add(lane), zv);
                lane += 8;
            }
        } else {
            while lane < 64 {
                let m8 = ((live_mask >> lane) & 0xFF) as u8;
                if m8 == 0xFF {
                    let zv = _mm256_loadu_ps(sp.add(lane));
                    vmin = _mm256_min_ps(vmin, zv);
                    vmax = _mm256_max_ps(vmax, zv);
                    _mm256_storeu_ps(dp.add(lane), zv);
                } else if m8 != 0 {
                    let lm = avx2_expand_u8_to_f32_mask(m8);
                    let src = _mm256_loadu_ps(sp.add(lane));
                    let dst = _mm256_loadu_ps(dp.add(lane));
                    _mm256_storeu_ps(dp.add(lane), _mm256_blendv_ps(dst, src, lm));
                    vmin = _mm256_blendv_ps(vmin, _mm256_min_ps(vmin, src), lm);
                    vmax = _mm256_blendv_ps(vmax, _mm256_max_ps(vmax, src), lm);
                }
                lane += 8;
            }
        }
        let write_cnt = live_mask.count_ones();
        let (written_z_min, written_z_max) = hmin_hmax_256(vmin, vmax);
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min,
                written_z_max,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = _mm256_set1_ps(f32::INFINITY);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut lane = 0usize;
    while lane < 64 {
        let m8 = ((live_mask >> lane) & 0xFF) as u8;
        if m8 != 0 {
            let src = _mm256_loadu_ps(sp.add(lane));
            let dst = _mm256_loadu_ps(dp.add(lane));
            let mut cm = avx2_cmp_f32(src, dst, cmp);
            if m8 != 0xFF {
                cm = _mm256_and_ps(cm, avx2_expand_u8_to_f32_mask(m8));
            }
            let bits = (_mm256_movemask_ps(cm) as u32 & 0xFF) as u64;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                let merged = _mm256_blendv_ps(dst, src, cm);
                _mm256_storeu_ps(dp.add(lane), merged);
                vmin = _mm256_blendv_ps(vmin, _mm256_min_ps(vmin, src), cm);
                vmax = _mm256_blendv_ps(vmax, _mm256_max_ps(vmax, src), cm);
            }
        }
        lane += 8;
    }
    let write_cnt = if write_depth {
        surviving.count_ones()
    } else {
        0
    };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        hmin_hmax_256(vmin, vmax)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_expand_u32_to_u8x32(m32: u32) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let v = _mm256_set1_epi32(m32 as i32);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_m = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let bytes = _mm256_shuffle_epi8(v, shuf);
    _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit_m), bit_m)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_stencil_cmp_u8(
    op: sys::VkCompareOp,
    r_v: core::arch::x86_64::__m256i,
    r_s: core::arch::x86_64::__m256i,
    d_v: core::arch::x86_64::__m256i,
    sign_flip: core::arch::x86_64::__m256i,
    all_ff: core::arch::x86_64::__m256i,
    zero: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    match op {
        sys::VK_COMPARE_OP_NEVER => zero,
        sys::VK_COMPARE_OP_LESS => _mm256_cmpgt_epi8(_mm256_xor_si256(d_v, sign_flip), r_s),
        sys::VK_COMPARE_OP_EQUAL => _mm256_cmpeq_epi8(r_v, d_v),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => {
            _mm256_xor_si256(_mm256_cmpgt_epi8(r_s, _mm256_xor_si256(d_v, sign_flip)), all_ff)
        }
        sys::VK_COMPARE_OP_GREATER => _mm256_cmpgt_epi8(r_s, _mm256_xor_si256(d_v, sign_flip)),
        sys::VK_COMPARE_OP_NOT_EQUAL => _mm256_xor_si256(_mm256_cmpeq_epi8(r_v, d_v), all_ff),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => {
            _mm256_xor_si256(_mm256_cmpgt_epi8(_mm256_xor_si256(d_v, sign_flip), r_s), all_ff)
        }
        _ => all_ff,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_stencil_op_u8(
    op: sys::VkStencilOp,
    dst: core::arch::x86_64::__m256i,
    ref_v: core::arch::x86_64::__m256i,
    one: core::arch::x86_64::__m256i,
    all_ff: core::arch::x86_64::__m256i,
    zero: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    match op {
        sys::VK_STENCIL_OP_KEEP => dst,
        sys::VK_STENCIL_OP_ZERO => zero,
        sys::VK_STENCIL_OP_REPLACE => ref_v,
        sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP => _mm256_adds_epu8(dst, one),
        sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP => _mm256_subs_epu8(dst, one),
        sys::VK_STENCIL_OP_INVERT => _mm256_xor_si256(dst, all_ff),
        sys::VK_STENCIL_OP_INCREMENT_AND_WRAP => _mm256_add_epi8(dst, one),
        sys::VK_STENCIL_OP_DECREMENT_AND_WRAP => _mm256_sub_epi8(dst, one),
        _ => dst,
    }
}

/// 32-wide AVX2 stencil test & op directly over a 64-byte quad-linear `S8_UINT` tile.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn ds_tile_s8_avx2(
    tile_ptr: *mut u8,
    live_mask: u64,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    use core::arch::x86_64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let cmp_op = stencil_face.compare_op;
    let fail_op = stencil_face.fail_op;
    let pass_op = stencil_face.pass_op;
    let read_only = wr_mask == 0
        || (fail_op == sys::VK_STENCIL_OP_KEEP && pass_op == sys::VK_STENCIL_OP_KEEP);

    if read_only {
        if cmp_op == sys::VK_COMPARE_OP_ALWAYS {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if cmp_op == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let zero = _mm256_setzero_si256();
        let all_ff = _mm256_set1_epi8(-1);
        let sign_flip = _mm256_set1_epi8(-128i8);
        let cmp_m_v = _mm256_set1_epi8(cmp_mask as i8);
        let r_v = _mm256_set1_epi8((ref_u8 & cmp_mask) as i8);
        let r_s = _mm256_xor_si256(r_v, sign_flip);
        let mut surviving = 0u64;
        for k in 0..2usize {
            let m32 = ((live_mask >> (k * 32)) & 0xFFFF_FFFF) as u32;
            if m32 == 0 {
                continue;
            }
            let dst = _mm256_loadu_si256(tile_ptr.add(k * 32) as *const __m256i);
            let d_v = _mm256_and_si256(dst, cmp_m_v);
            let pass_v = avx2_stencil_cmp_u8(cmp_op, r_v, r_s, d_v, sign_flip, all_ff, zero);
            let bits = (_mm256_movemask_epi8(pass_v) as u32) & m32;
            surviving |= (bits as u64) << (k * 32);
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let all_ff = _mm256_set1_epi8(-1);
    let sign_flip = _mm256_set1_epi8(-128i8);
    let ref_v = _mm256_set1_epi8(ref_u8 as i8);
    let cmp_m_v = _mm256_set1_epi8(cmp_mask as i8);
    let wr_m_v = _mm256_set1_epi8(wr_mask as i8);
    let r_v = _mm256_set1_epi8((ref_u8 & cmp_mask) as i8);
    let r_s = _mm256_xor_si256(r_v, sign_flip);
    let mut surviving = 0u64;
    let mut diff_acc = zero;
    for k in 0..2usize {
        let m32 = ((live_mask >> (k * 32)) & 0xFFFF_FFFF) as u32;
        if m32 == 0 {
            continue;
        }
        let ptr = tile_ptr.add(k * 32) as *mut __m256i;
        let dst = _mm256_loadu_si256(ptr);
        let d_v = _mm256_and_si256(dst, cmp_m_v);
        let pass_v = avx2_stencil_cmp_u8(cmp_op, r_v, r_s, d_v, sign_flip, all_ff, zero);
        let bits = (_mm256_movemask_epi8(pass_v) as u32) & m32;
        surviving |= (bits as u64) << (k * 32);

        let pass_val = avx2_stencil_op_u8(pass_op, dst, ref_v, one, all_ff, zero);
        let fail_val = avx2_stencil_op_u8(fail_op, dst, ref_v, one, all_ff, zero);
        let op_val = _mm256_blendv_epi8(fail_val, pass_val, pass_v);
        let live_v = if m32 == u32::MAX {
            all_ff
        } else {
            avx2_expand_u32_to_u8x32(m32)
        };
        let eff_wr = _mm256_and_si256(live_v, wr_m_v);
        let new_s = _mm256_or_si256(_mm256_and_si256(op_val, eff_wr), _mm256_andnot_si256(eff_wr, dst));
        diff_acc = _mm256_or_si256(diff_acc, _mm256_xor_si256(new_s, dst));
        _mm256_storeu_si256(ptr, new_s);
    }
    let dirty = _mm256_testz_si256(diff_acc, diff_acc) == 0;
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        },
        dirty,
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn hmin_hmax_128_neon(
    vmin: core::arch::aarch64::float32x4_t,
    vmax: core::arch::aarch64::float32x4_t,
) -> (f32, f32) {
    use core::arch::aarch64::*;
    let mut mins = [0.0f32; 4];
    let mut maxs = [0.0f32; 4];
    vst1q_f32(mins.as_mut_ptr(), vmin);
    vst1q_f32(maxs.as_mut_ptr(), vmax);
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..4 {
        if mins[i].is_nan() || maxs[i].is_nan() {
            return (f32::NEG_INFINITY, f32::INFINITY);
        }
        lo = lo.min(mins[i]);
        hi = hi.max(maxs[i]);
    }
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_expand_u4_to_u32x4(
    m4: u32,
    bit_weights: core::arch::aarch64::uint32x4_t,
) -> core::arch::aarch64::uint32x4_t {
    use core::arch::aarch64::*;
    vtstq_u32(vdupq_n_u32(m4), bit_weights)
}

#[cfg(target_arch = "aarch64")]
unsafe fn ds_tile_d32f_neon(
    z_tile: &mut [f32; 64],
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    use core::arch::aarch64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    const BIT_W: [u32; 4] = [1, 2, 4, 8];
    let bit_weights = vld1q_u32(BIT_W.as_ptr());
    let sp = out_depth.as_ptr();
    let dp = z_tile.as_mut_ptr();
    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = vdupq_n_f32(f32::INFINITY);
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut lane = 0usize;
        if live_mask == u64::MAX {
            while lane < 64 {
                let zv = vld1q_f32(sp.add(lane));
                vmin = vminq_f32(vmin, zv);
                vmax = vmaxq_f32(vmax, zv);
                vst1q_f32(dp.add(lane), zv);
                lane += 4;
            }
        } else {
            while lane < 64 {
                let m4 = ((live_mask >> lane) & 0xF) as u32;
                if m4 == 0xF {
                    let zv = vld1q_f32(sp.add(lane));
                    vmin = vminq_f32(vmin, zv);
                    vmax = vmaxq_f32(vmax, zv);
                    vst1q_f32(dp.add(lane), zv);
                } else if m4 != 0 {
                    let lm = neon_expand_u4_to_u32x4(m4, bit_weights);
                    let src = vld1q_f32(sp.add(lane));
                    let dst = vld1q_f32(dp.add(lane));
                    vst1q_f32(dp.add(lane), vbslq_f32(lm, src, dst));
                    vmin = vbslq_f32(lm, vminq_f32(vmin, src), vmin);
                    vmax = vbslq_f32(lm, vmaxq_f32(vmax, src), vmax);
                }
                lane += 4;
            }
        }
        let write_cnt = live_mask.count_ones();
        let (written_z_min, written_z_max) = hmin_hmax_128_neon(vmin, vmax);
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min,
                written_z_max,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = vdupq_n_f32(f32::INFINITY);
    let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
    let mut lane = 0usize;
    while lane < 64 {
        let m4 = ((live_mask >> lane) & 0xF) as u32;
        if m4 != 0 {
            let src = vld1q_f32(sp.add(lane));
            let dst = vld1q_f32(dp.add(lane));
            let mut cm = neon_cmp_f32(src, dst, cmp);
            if m4 != 0xF {
                cm = vandq_u32(cm, neon_expand_u4_to_u32x4(m4, bit_weights));
            }
            let bits = vaddvq_u32(vandq_u32(cm, bit_weights)) as u64;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                vst1q_f32(dp.add(lane), vbslq_f32(cm, src, dst));
                vmin = vbslq_f32(cm, vminq_f32(vmin, src), vmin);
                vmax = vbslq_f32(cm, vmaxq_f32(vmax, src), vmax);
            }
        }
        lane += 4;
    }
    let write_cnt = if write_depth {
        surviving.count_ones()
    } else {
        0
    };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        hmin_hmax_128_neon(vmin, vmax)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_movemask_u8(
    mask: core::arch::aarch64::uint8x16_t,
    bit_m: core::arch::aarch64::uint8x16_t,
) -> u64 {
    use core::arch::aarch64::*;
    let bits = vandq_u8(mask, bit_m);
    let lo = vaddv_u8(vget_low_u8(bits)) as u64;
    let hi = vaddv_u8(vget_high_u8(bits)) as u64;
    lo | (hi << 8)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_expand_u16_to_u8x16(
    m16: u16,
    bit_m: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
    use core::arch::aarch64::*;
    let mb = vcombine_u8(vdup_n_u8(m16 as u8), vdup_n_u8((m16 >> 8) as u8));
    vtstq_u8(mb, bit_m)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_stencil_cmp_u8(
    op: sys::VkCompareOp,
    r_v: core::arch::aarch64::uint8x16_t,
    d_v: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
    use core::arch::aarch64::*;
    match op {
        sys::VK_COMPARE_OP_NEVER => vdupq_n_u8(0),
        sys::VK_COMPARE_OP_LESS => vcltq_u8(r_v, d_v),
        sys::VK_COMPARE_OP_EQUAL => vceqq_u8(r_v, d_v),
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => vcleq_u8(r_v, d_v),
        sys::VK_COMPARE_OP_GREATER => vcgtq_u8(r_v, d_v),
        sys::VK_COMPARE_OP_NOT_EQUAL => vmvnq_u8(vceqq_u8(r_v, d_v)),
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => vcgeq_u8(r_v, d_v),
        _ => vdupq_n_u8(0xFF),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_stencil_op_u8(
    op: sys::VkStencilOp,
    dst: core::arch::aarch64::uint8x16_t,
    ref_v: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
    use core::arch::aarch64::*;
    match op {
        sys::VK_STENCIL_OP_KEEP => dst,
        sys::VK_STENCIL_OP_ZERO => vdupq_n_u8(0),
        sys::VK_STENCIL_OP_REPLACE => ref_v,
        sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP => vqaddq_u8(dst, vdupq_n_u8(1)),
        sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP => vqsubq_u8(dst, vdupq_n_u8(1)),
        sys::VK_STENCIL_OP_INVERT => vmvnq_u8(dst),
        sys::VK_STENCIL_OP_INCREMENT_AND_WRAP => vaddq_u8(dst, vdupq_n_u8(1)),
        sys::VK_STENCIL_OP_DECREMENT_AND_WRAP => vsubq_u8(dst, vdupq_n_u8(1)),
        _ => dst,
    }
}

/// 16-wide ARM64 NEON stencil test & op directly over a 64-byte quad-linear `S8_UINT` tile.
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn ds_tile_s8_neon(
    tile_ptr: *mut u8,
    live_mask: u64,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    use core::arch::aarch64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    const BIT_M: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_m = vld1q_u8(BIT_M.as_ptr());
    let ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let cmp_op = stencil_face.compare_op;
    let fail_op = stencil_face.fail_op;
    let pass_op = stencil_face.pass_op;
    let read_only = wr_mask == 0
        || (fail_op == sys::VK_STENCIL_OP_KEEP && pass_op == sys::VK_STENCIL_OP_KEEP);

    if read_only {
        if cmp_op == sys::VK_COMPARE_OP_ALWAYS {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if cmp_op == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let cmp_m_v = vdupq_n_u8(cmp_mask);
        let r_v = vdupq_n_u8(ref_u8 & cmp_mask);
        let mut surviving = 0u64;
        for k in 0..4usize {
            let m16 = ((live_mask >> (k * 16)) & 0xFFFF) as u16;
            if m16 == 0 {
                continue;
            }
            let dst = vld1q_u8(tile_ptr.add(k * 16));
            let pass_v = neon_stencil_cmp_u8(cmp_op, r_v, vandq_u8(dst, cmp_m_v));
            let bits = neon_movemask_u8(pass_v, bit_m) & (m16 as u64);
            surviving |= bits << (k * 16);
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let ref_v = vdupq_n_u8(ref_u8);
    let cmp_m_v = vdupq_n_u8(cmp_mask);
    let wr_m_v = vdupq_n_u8(wr_mask);
    let r_v = vdupq_n_u8(ref_u8 & cmp_mask);
    let all_ff = vdupq_n_u8(0xFF);
    let mut surviving = 0u64;
    let mut diff_acc = vdupq_n_u8(0);
    for k in 0..4usize {
        let m16 = ((live_mask >> (k * 16)) & 0xFFFF) as u16;
        if m16 == 0 {
            continue;
        }
        let ptr = tile_ptr.add(k * 16);
        let dst = vld1q_u8(ptr);
        let pass_v = neon_stencil_cmp_u8(cmp_op, r_v, vandq_u8(dst, cmp_m_v));
        let bits = neon_movemask_u8(pass_v, bit_m) & (m16 as u64);
        surviving |= bits << (k * 16);

        let pass_val = neon_stencil_op_u8(pass_op, dst, ref_v);
        let fail_val = neon_stencil_op_u8(fail_op, dst, ref_v);
        let op_val = vbslq_u8(pass_v, pass_val, fail_val);
        let live_v = if m16 == 0xFFFF {
            all_ff
        } else {
            neon_expand_u16_to_u8x16(m16, bit_m)
        };
        let eff_wr = vandq_u8(live_v, wr_m_v);
        let new_s = vbslq_u8(eff_wr, op_val, dst);
        diff_acc = vorrq_u8(diff_acc, veorq_u8(new_s, dst));
        vst1q_u8(ptr, new_s);
    }
    let dirty = vmaxvq_u8(diff_acc) != 0;
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        },
        dirty,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hmin_hmax_256_i32(
    vmin: core::arch::x86_64::__m256i,
    vmax: core::arch::x86_64::__m256i,
) -> (i32, i32) {
    use core::arch::x86_64::*;
    let mut mins = [0i32; 8];
    let mut maxs = [0i32; 8];
    _mm256_storeu_si256(mins.as_mut_ptr() as *mut __m256i, vmin);
    _mm256_storeu_si256(maxs.as_mut_ptr() as *mut __m256i, vmax);
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for i in 0..8 {
        lo = lo.min(mins[i]);
        hi = hi.max(maxs[i]);
    }
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ds_tile_d24_avx2<const PRESERVE_STENCIL: bool>(
    z_tile: &mut [u32; 64],
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    use core::arch::x86_64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let sp = out_depth.as_ptr();
    let dp = z_tile.as_mut_ptr();
    let d24_mask = _mm256_set1_epi32(0x00FF_FFFF);
    let s8_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);

    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = _mm256_set1_epi32(i32::MAX);
        let mut vmax = _mm256_set1_epi32(0);
        let mut lane = 0usize;
        while lane < 64 {
            let m8 = ((live_mask >> lane) & 0xFF) as u8;
            if m8 != 0 {
                let src_q = avx2_quantize_d24(_mm256_loadu_ps(sp.add(lane)));
                let dst_w = _mm256_loadu_si256(dp.add(lane) as *const __m256i);
                let new_w = if PRESERVE_STENCIL {
                    _mm256_or_si256(_mm256_and_si256(dst_w, s8_mask), src_q)
                } else {
                    src_q
                };
                if m8 == 0xFF {
                    _mm256_storeu_si256(dp.add(lane) as *mut __m256i, new_w);
                    vmin = _mm256_min_epi32(vmin, src_q);
                    vmax = _mm256_max_epi32(vmax, src_q);
                } else {
                    let lm = _mm256_castps_si256(avx2_expand_u8_to_f32_mask(m8));
                    _mm256_storeu_si256(dp.add(lane) as *mut __m256i, _mm256_blendv_epi8(dst_w, new_w, lm));
                    vmin = _mm256_blendv_epi8(vmin, _mm256_min_epi32(vmin, src_q), lm);
                    vmax = _mm256_blendv_epi8(vmax, _mm256_max_epi32(vmax, src_q), lm);
                }
            }
            lane += 8;
        }
        let write_cnt = live_mask.count_ones();
        let (lo, hi) = hmin_hmax_256_i32(vmin, vmax);
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: (lo as f32) * D24_INV,
                written_z_max: (hi as f32) * D24_INV,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = _mm256_set1_epi32(i32::MAX);
    let mut vmax = _mm256_set1_epi32(0);
    let mut lane = 0usize;
    while lane < 64 {
        let m8 = ((live_mask >> lane) & 0xFF) as u8;
        if m8 != 0 {
            let src_q = avx2_quantize_d24(_mm256_loadu_ps(sp.add(lane)));
            let dst_w = _mm256_loadu_si256(dp.add(lane) as *const __m256i);
            let dst_q = _mm256_and_si256(dst_w, d24_mask);
            let mut cm = avx2_cmp_nonneg_i32(src_q, dst_q, cmp);
            if m8 != 0xFF {
                cm = _mm256_and_si256(cm, _mm256_castps_si256(avx2_expand_u8_to_f32_mask(m8)));
            }
            let bits = (_mm256_movemask_ps(_mm256_castsi256_ps(cm)) as u32 & 0xFF) as u64;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                let new_w = if PRESERVE_STENCIL {
                    _mm256_or_si256(_mm256_and_si256(dst_w, s8_mask), src_q)
                } else {
                    src_q
                };
                _mm256_storeu_si256(dp.add(lane) as *mut __m256i, _mm256_blendv_epi8(dst_w, new_w, cm));
                vmin = _mm256_blendv_epi8(vmin, _mm256_min_epi32(vmin, src_q), cm);
                vmax = _mm256_blendv_epi8(vmax, _mm256_max_epi32(vmax, src_q), cm);
            }
        }
        lane += 8;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        let (lo, hi) = hmin_hmax_256_i32(vmin, vmax);
        ((lo as f32) * D24_INV, (hi as f32) * D24_INV)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ds_tile_d16_avx2(
    z_tile: *mut u16,
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    use core::arch::x86_64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let sp = out_depth.as_ptr();
    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = _mm256_set1_epi32(i32::MAX);
        let mut vmax = _mm256_set1_epi32(0);
        let mut lane = 0usize;
        while lane < 64 {
            let m8 = ((live_mask >> lane) & 0xFF) as u8;
            if m8 != 0 {
                let src_q = avx2_quantize_d16(_mm256_loadu_ps(sp.add(lane)));
                let out_q = if m8 == 0xFF {
                    vmin = _mm256_min_epi32(vmin, src_q);
                    vmax = _mm256_max_epi32(vmax, src_q);
                    src_q
                } else {
                    let dst_q = _mm256_cvtepu16_epi32(_mm_loadu_si128(z_tile.add(lane) as *const __m128i));
                    let lm = _mm256_castps_si256(avx2_expand_u8_to_f32_mask(m8));
                    vmin = _mm256_blendv_epi8(vmin, _mm256_min_epi32(vmin, src_q), lm);
                    vmax = _mm256_blendv_epi8(vmax, _mm256_max_epi32(vmax, src_q), lm);
                    _mm256_blendv_epi8(dst_q, src_q, lm)
                };
                let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(out_q, out_q));
                _mm_storeu_si128(z_tile.add(lane) as *mut __m128i, _mm256_castsi256_si128(packed));
            }
            lane += 8;
        }
        let write_cnt = live_mask.count_ones();
        let (lo, hi) = hmin_hmax_256_i32(vmin, vmax);
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: (lo as f32) * D16_INV,
                written_z_max: (hi as f32) * D16_INV,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = _mm256_set1_epi32(i32::MAX);
    let mut vmax = _mm256_set1_epi32(0);
    let mut lane = 0usize;
    while lane < 64 {
        let m8 = ((live_mask >> lane) & 0xFF) as u8;
        if m8 != 0 {
            let src_q = avx2_quantize_d16(_mm256_loadu_ps(sp.add(lane)));
            let dst_q = _mm256_cvtepu16_epi32(_mm_loadu_si128(z_tile.add(lane) as *const __m128i));
            let mut cm = avx2_cmp_nonneg_i32(src_q, dst_q, cmp);
            if m8 != 0xFF {
                cm = _mm256_and_si256(cm, _mm256_castps_si256(avx2_expand_u8_to_f32_mask(m8)));
            }
            let bits = (_mm256_movemask_ps(_mm256_castsi256_ps(cm)) as u32 & 0xFF) as u64;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                let merged = _mm256_blendv_epi8(dst_q, src_q, cm);
                let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(merged, merged));
                _mm_storeu_si128(z_tile.add(lane) as *mut __m128i, _mm256_castsi256_si128(packed));
                vmin = _mm256_blendv_epi8(vmin, _mm256_min_epi32(vmin, src_q), cm);
                vmax = _mm256_blendv_epi8(vmax, _mm256_max_epi32(vmax, src_q), cm);
            }
        }
        lane += 8;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        let (lo, hi) = hmin_hmax_256_i32(vmin, vmax);
        ((lo as f32) * D16_INV, (hi as f32) * D16_INV)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[cfg(target_arch = "aarch64")]
unsafe fn ds_tile_d24_neon<const PRESERVE_STENCIL: bool>(
    z_tile: &mut [u32; 64],
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    use core::arch::aarch64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    const BIT_W: [u32; 4] = [1, 2, 4, 8];
    let bit_weights = vld1q_u32(BIT_W.as_ptr());
    let sp = out_depth.as_ptr();
    let dp = z_tile.as_mut_ptr();
    let d24_mask = vdupq_n_u32(0x00FF_FFFF);
    let s8_mask = vdupq_n_u32(0xFF00_0000);

    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = vdupq_n_u32(u32::MAX);
        let mut vmax = vdupq_n_u32(0);
        let mut lane = 0usize;
        while lane < 64 {
            let m4 = ((live_mask >> lane) & 0xF) as u32;
            if m4 != 0 {
                let src_q = neon_quantize_d24(vld1q_f32(sp.add(lane)));
                let dst_w = vld1q_u32(dp.add(lane));
                let new_w = if PRESERVE_STENCIL {
                    vorrq_u32(vandq_u32(dst_w, s8_mask), src_q)
                } else {
                    src_q
                };
                if m4 == 0xF {
                    vst1q_u32(dp.add(lane), new_w);
                    vmin = vminq_u32(vmin, src_q);
                    vmax = vmaxq_u32(vmax, src_q);
                } else {
                    let lm = neon_expand_u4_to_u32x4(m4, bit_weights);
                    vst1q_u32(dp.add(lane), vbslq_u32(lm, new_w, dst_w));
                    vmin = vbslq_u32(lm, vminq_u32(vmin, src_q), vmin);
                    vmax = vbslq_u32(lm, vmaxq_u32(vmax, src_q), vmax);
                }
            }
            lane += 4;
        }
        let write_cnt = live_mask.count_ones();
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: (vminvq_u32(vmin) as f32) * D24_INV,
                written_z_max: (vmaxvq_u32(vmax) as f32) * D24_INV,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = vdupq_n_u32(u32::MAX);
    let mut vmax = vdupq_n_u32(0);
    let mut lane = 0usize;
    while lane < 64 {
        let m4 = ((live_mask >> lane) & 0xF) as u32;
        if m4 != 0 {
            let src_q = neon_quantize_d24(vld1q_f32(sp.add(lane)));
            let dst_w = vld1q_u32(dp.add(lane));
            let dst_q = vandq_u32(dst_w, d24_mask);
            let mut cm = neon_cmp_u32(src_q, dst_q, cmp);
            if m4 != 0xF {
                cm = vandq_u32(cm, neon_expand_u4_to_u32x4(m4, bit_weights));
            }
            let bits = vaddvq_u32(vandq_u32(cm, bit_weights)) as u64;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                let new_w = if PRESERVE_STENCIL {
                    vorrq_u32(vandq_u32(dst_w, s8_mask), src_q)
                } else {
                    src_q
                };
                vst1q_u32(dp.add(lane), vbslq_u32(cm, new_w, dst_w));
                vmin = vbslq_u32(cm, vminq_u32(vmin, src_q), vmin);
                vmax = vbslq_u32(cm, vmaxq_u32(vmax, src_q), vmax);
            }
        }
        lane += 4;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        ((vminvq_u32(vmin) as f32) * D24_INV, (vmaxvq_u32(vmax) as f32) * D24_INV)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

#[cfg(target_arch = "aarch64")]
unsafe fn ds_tile_d16_neon(
    z_tile: *mut u16,
    out_depth: &[f32; 64],
    live_mask: u64,
    early_z_passed: bool,
    write_depth: bool,
    cmp: sys::VkCompareOp,
) -> (DepthTileSummary, bool) {
    use core::arch::aarch64::*;
    if live_mask == 0 {
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    const BIT_W8: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    let bit_w8 = vld1q_u16(BIT_W8.as_ptr());
    let sp = out_depth.as_ptr();

    if early_z_passed || cmp == sys::VK_COMPARE_OP_ALWAYS {
        if !write_depth {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        let mut vmin = vdupq_n_u16(u16::MAX);
        let mut vmax = vdupq_n_u16(0);
        let mut lane = 0usize;
        if live_mask == u64::MAX {
            while lane < 64 {
                let src_q = vcombine_u16(
                    neon_quantize_d16_4(vld1q_f32(sp.add(lane))),
                    neon_quantize_d16_4(vld1q_f32(sp.add(lane + 4))),
                );
                vmin = vminq_u16(vmin, src_q);
                vmax = vmaxq_u16(vmax, src_q);
                vst1q_u16(z_tile.add(lane), src_q);
                lane += 8;
            }
        } else {
            while lane < 64 {
                let m8 = ((live_mask >> lane) & 0xFF) as u16;
                if m8 != 0 {
                    let src_q = vcombine_u16(
                        neon_quantize_d16_4(vld1q_f32(sp.add(lane))),
                        neon_quantize_d16_4(vld1q_f32(sp.add(lane + 4))),
                    );
                    if m8 == 0xFF {
                        vmin = vminq_u16(vmin, src_q);
                        vmax = vmaxq_u16(vmax, src_q);
                        vst1q_u16(z_tile.add(lane), src_q);
                    } else {
                        let lm = vtstq_u16(vdupq_n_u16(m8), bit_w8);
                        let dst_q = vld1q_u16(z_tile.add(lane));
                        vst1q_u16(z_tile.add(lane), vbslq_u16(lm, src_q, dst_q));
                        vmin = vbslq_u16(lm, vminq_u16(vmin, src_q), vmin);
                        vmax = vbslq_u16(lm, vmaxq_u16(vmax, src_q), vmax);
                    }
                }
                lane += 8;
            }
        }
        let write_cnt = live_mask.count_ones();
        return (
            DepthTileSummary {
                surviving_mask: live_mask,
                wrote_any_depth: true,
                written_z_min: (vminvq_u16(vmin) as f32) * D16_INV,
                written_z_max: (vmaxvq_u16(vmax) as f32) * D16_INV,
                written_depth_count: write_cnt,
            },
            true,
        );
    }

    let mut surviving = 0u64;
    let mut vmin = vdupq_n_u16(u16::MAX);
    let mut vmax = vdupq_n_u16(0);
    let mut lane = 0usize;
    while lane < 64 {
        let m8 = ((live_mask >> lane) & 0xFF) as u16;
        if m8 != 0 {
            let src_q = vcombine_u16(
                neon_quantize_d16_4(vld1q_f32(sp.add(lane))),
                neon_quantize_d16_4(vld1q_f32(sp.add(lane + 4))),
            );
            let dst_q = vld1q_u16(z_tile.add(lane));
            let mut cm = neon_cmp_u16(src_q, dst_q, cmp);
            if m8 != 0xFF {
                cm = vandq_u16(cm, vtstq_u16(vdupq_n_u16(m8), bit_w8));
            }
            let bits = vaddvq_u16(vandq_u16(cm, bit_w8)) as u64;
            surviving |= bits << lane;
            if write_depth && bits != 0 {
                vst1q_u16(z_tile.add(lane), vbslq_u16(cm, src_q, dst_q));
                vmin = vbslq_u16(cm, vminq_u16(vmin, src_q), vmin);
                vmax = vbslq_u16(cm, vmaxq_u16(vmax, src_q), vmax);
            }
        }
        lane += 8;
    }
    let write_cnt = if write_depth { surviving.count_ones() } else { 0 };
    let (written_z_min, written_z_max) = if write_cnt > 0 {
        ((vminvq_u16(vmin) as f32) * D16_INV, (vmaxvq_u16(vmax) as f32) * D16_INV)
    } else {
        (f32::INFINITY, f32::NEG_INFINITY)
    };
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: write_cnt > 0,
            written_z_min,
            written_z_max,
            written_depth_count: write_cnt,
        },
        write_cnt > 0,
    )
}

/// Depth/stencil test & writeback directly against an L1-resident quad-linear 8×8 `TileU32`.
/// Returns `(summary, tile_modified)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    let has_s = format == sys::VK_FORMAT_D24_UNORM_S8_UINT;
    if !(stencil_test && has_s) {
        let eff_cmp = if depth_test {
            depth_cmp
        } else {
            sys::VK_COMPARE_OP_ALWAYS
        };
        let eff_write = depth_test && depth_write;
        if hiz_reject || eff_cmp == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        #[cfg(target_arch = "x86_64")]
        if interior && quad_base == 0 && crate::rop::has_avx2_fma() {
            if format == sys::VK_FORMAT_D32_SFLOAT {
                return ds_tile_d32f_avx2(
                    tile.as_f32_slice_mut(),
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                return ds_tile_d24_avx2::<true>(
                    &mut tile.0,
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            return ds_tile_d24_avx2::<false>(
                &mut tile.0,
                out_depth,
                live_mask,
                early_z_passed,
                eff_write,
                eff_cmp,
            );
        }
        #[cfg(target_arch = "aarch64")]
        if interior && quad_base == 0 {
            if format == sys::VK_FORMAT_D32_SFLOAT {
                return ds_tile_d32f_neon(
                    tile.as_f32_slice_mut(),
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                return ds_tile_d24_neon::<true>(
                    &mut tile.0,
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            return ds_tile_d24_neon::<false>(
                &mut tile.0,
                out_depth,
                live_mask,
                early_z_passed,
                eff_write,
                eff_cmp,
            );
        }

        let base_lane = (quad_base as usize) * 4;
        let is_d32 = format == sys::VK_FORMAT_D32_SFLOAT;
        let mut surviving = 0u64;
        let mut wrote_any = false;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut write_cnt = 0u32;
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane >= 64 {
                continue;
            }
            if !interior {
                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
                let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
                let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
                if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                    continue;
                }
            }
            let src_z_raw = out_depth[lane];
            let src_z = if is_d32 {
                src_z_raw
            } else {
                (quantize_d24(src_z_raw) as f32) * D24_INV
            };
            let slot = &mut tile.0[tlane];
            let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                true
            } else {
                let dst_z = if is_d32 {
                    f32::from_bits(*slot)
                } else {
                    ((*slot & 0x00FF_FFFF) as f32) * D24_INV
                };
                depth_compare(eff_cmp, src_z, dst_z)
            };
            if !pass {
                continue;
            }
            surviving |= 1u64 << lane;
            if eff_write {
                if is_d32 {
                    *slot = src_z.to_bits();
                } else if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                    *slot = (*slot & 0xFF00_0000) | quantize_d24(src_z_raw);
                } else {
                    *slot = quantize_d24(src_z_raw);
                }
                wrote_any = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: wrote_any,
                written_z_min: z_min,
                written_z_max: z_max,
                written_depth_count: write_cnt,
            },
            wrote_any,
        );
    }

    // Stencil-enabled D24_UNORM_S8_UINT directly in the quad-linear tile cache.
    if !depth_test && interior && quad_base == 0 && out_stencil_ref.is_none() {
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let mut s_buf = [0u8; 64];
            let p_u8 = tile.0.as_mut_ptr() as *mut u8;
            for k in 0..4usize {
                let lanes = vld4q_u8(p_u8.add(k * 64));
                vst1q_u8(s_buf.as_mut_ptr().add(k * 16), lanes.3);
            }
            let (summary, dirty) = ds_tile_s8_neon(s_buf.as_mut_ptr(), live_mask, stencil_face);
            if dirty {
                for k in 0..4usize {
                    let mut lanes = vld4q_u8(p_u8.add(k * 64));
                    lanes.3 = vld1q_u8(s_buf.as_ptr().add(k * 16));
                    vst4q_u8(p_u8.add(k * 64), lanes);
                }
            }
            return (summary, dirty);
        }
        #[cfg(target_arch = "x86_64")]
        if crate::rop::has_avx2_fma() {
            let mut s_buf = [0u8; 64];
            for i in 0..64 {
                s_buf[i] = (tile.0[i] >> 24) as u8;
            }
            let (summary, dirty) = ds_tile_s8_avx2(s_buf.as_mut_ptr(), live_mask, stencil_face);
            if dirty {
                for i in 0..64 {
                    tile.0[i] = (tile.0[i] & 0x00FF_FFFF) | ((s_buf[i] as u32) << 24);
                }
            }
            return (summary, dirty);
        }
    }
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut dirty = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let slot = &mut tile.0[tlane];
        let v = *slot;
        let dst_z = ((v & 0x00FF_FFFF) as f32) * D24_INV;
        let dst_s = (v >> 24) as u8;
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
            let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *slot = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                dirty = true;
            }
            continue;
        }
        let src_z_raw = out_depth[lane];
        let src_z_d24 = quantize_d24(src_z_raw);
        let src_z = (src_z_d24 as f32) * D24_INV;
        let depth_pass = if depth_test {
            if early_z_passed {
                true
            } else if hiz_reject {
                false
            } else {
                depth_compare(depth_cmp, src_z, dst_z)
            }
        } else {
            true
        };
        if !depth_pass {
            let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *slot = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                dirty = true;
            }
            continue;
        }
        surviving |= 1u64 << lane;
        let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
        let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
        let write_s = new_s != dst_s;
        let write_d = depth_test && depth_write;
        if write_d || write_s {
            let d_bits = if write_d {
                src_z_d24
            } else {
                v & 0x00FF_FFFF
            };
            let s_bits = if write_s {
                (new_s as u32) << 24
            } else {
                v & 0xFF00_0000
            };
            *slot = d_bits | s_bits;
            dirty = true;
            if write_d {
                wrote_any = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: wrote_any,
            written_z_min: z_min,
            written_z_max: z_max,
            written_depth_count: write_cnt,
        },
        dirty,
    )
}

/// Early-Z test against any cached 1× quad-linear depth tile (`D16`, `D32F`, `D24S8`, `X8D24`, `D32F_S8`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_z_tile_1x(
    tile_ptr: *const u8,
    format: sys::VkFormat,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
) -> u64 {
    if is_cached_depth_32_format(format) {
        return early_z_tile_32(
            &*(tile_ptr as *const TileU32),
            format,
            cmp,
            tri,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            live_mask,
        );
    }
    if cmp == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if cmp == sys::VK_COMPARE_OP_NEVER {
        return 0;
    }
    let is_d16 = format == sys::VK_FORMAT_D16_UNORM;
    if is_d16 && interior && quad_base == 0 {
        #[cfg(target_arch = "aarch64")]
        {
            return early_z_tile_d16_neon(
                tile_ptr as *const u16,
                cmp,
                tri,
                tile_px_x,
                tile_px_y,
                live_mask,
            );
        }
        #[cfg(target_arch = "x86_64")]
        if crate::rop::has_avx2_fma() {
            return early_z_tile_d16_avx2(
                tile_ptr as *const u16,
                cmp,
                tri,
                tile_px_x,
                tile_px_y,
                live_mask,
            );
        }
    }
    let base_lane = (quad_base as usize) * 4;
    let mut m = live_mask;
    let mut surviving = 0u64;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let src_z_raw = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5);
        let (src_z, dst_z) = if is_d16 {
            (
                (quantize_d16(src_z_raw) as f32) * D16_INV,
                (*(tile_ptr.add(tlane * 2) as *const u16) as f32) * D16_INV,
            )
        } else {
            // D32_SFLOAT_S8_UINT: 8B/px, bytes 0..4 = f32 depth
            (src_z_raw, *(tile_ptr.add(tlane * 8) as *const f32))
        };
        if depth_compare(cmp, src_z, dst_z) {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

/// Depth/stencil test & writeback against any cached 1× quad-linear depth tile (`D16`, `D32F`,
/// `D24S8`, `X8D24`, `D32F_S8`). Returns `(summary, tile_modified)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_1x(
    tile_ptr: *mut u8,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    if is_cached_depth_32_format(format) {
        return ds_wave_tile_32(
            &mut *(tile_ptr as *mut TileU32),
            format,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            live_mask,
            out_depth,
            out_stencil_ref,
            early_z_passed,
            hiz_reject,
            depth_test,
            depth_write,
            depth_cmp,
            stencil_test,
            stencil_face,
        );
    }

    if format == sys::VK_FORMAT_S8_UINT {
        let base_lane = (quad_base as usize) * 4;
        if !stencil_test {
            return (
                DepthTileSummary {
                    surviving_mask: live_mask,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if interior && quad_base == 0 && out_stencil_ref.is_none() {
            #[cfg(target_arch = "aarch64")]
            {
                return ds_tile_s8_neon(tile_ptr, live_mask, stencil_face);
            }
            #[cfg(target_arch = "x86_64")]
            if crate::rop::has_avx2_fma() {
                return ds_tile_s8_avx2(tile_ptr, live_mask, stencil_face);
            }
        }
        let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
        let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
        let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
        let mut surviving = 0u64;
        let mut dirty = false;
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane >= 64 {
                continue;
            }
            if !interior {
                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
                let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
                let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
                if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                    continue;
                }
            }
            let p = tile_ptr.add(tlane);
            let dst_s = *p;
            let ref_u8 = if let Some(sr) = out_stencil_ref {
                (sr[lane] & 0xFF) as u8
            } else {
                base_ref_u8
            };
            if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
                let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    *p = masked;
                    dirty = true;
                }
                continue;
            }
            surviving |= 1u64 << lane;
            let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
            let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
            if new_s != dst_s {
                *p = new_s;
                dirty = true;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            dirty,
        );
    }

    let is_d16 = format == sys::VK_FORMAT_D16_UNORM;
    let do_stencil = stencil_test && format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut dirty = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;

    if !do_stencil {
        let eff_cmp = if depth_test {
            depth_cmp
        } else {
            sys::VK_COMPARE_OP_ALWAYS
        };
        let eff_write = depth_test && depth_write;
        if hiz_reject || eff_cmp == sys::VK_COMPARE_OP_NEVER {
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }
        if is_d16 && interior && quad_base == 0 {
            #[cfg(target_arch = "aarch64")]
            {
                return ds_tile_d16_neon(
                    tile_ptr as *mut u16,
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
            #[cfg(target_arch = "x86_64")]
            if crate::rop::has_avx2_fma() {
                return ds_tile_d16_avx2(
                    tile_ptr as *mut u16,
                    out_depth,
                    live_mask,
                    early_z_passed,
                    eff_write,
                    eff_cmp,
                );
            }
        }
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane >= 64 {
                continue;
            }
            if !interior {
                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
                let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
                let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
                if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                    continue;
                }
            }
            let src_z_raw = out_depth[lane];
            let src_z = if is_d16 {
                (quantize_d16(src_z_raw) as f32) * D16_INV
            } else {
                src_z_raw
            };
            let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                true
            } else {
                let dst_z = if is_d16 {
                    (*(tile_ptr.add(tlane * 2) as *const u16) as f32) * D16_INV
                } else {
                    *(tile_ptr.add(tlane * 8) as *const f32)
                };
                depth_compare(eff_cmp, src_z, dst_z)
            };
            if !pass {
                continue;
            }
            surviving |= 1u64 << lane;
            if eff_write {
                if is_d16 {
                    *(tile_ptr.add(tlane * 2) as *mut u16) = quantize_d16(src_z_raw);
                } else {
                    *(tile_ptr.add(tlane * 8) as *mut f32) = src_z;
                }
                wrote_any = true;
                dirty = true;
                accum_z_bounds(&mut z_min, &mut z_max, src_z);
                write_cnt += 1;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: wrote_any,
                written_z_min: z_min,
                written_z_max: z_max,
                written_depth_count: write_cnt,
            },
            dirty,
        );
    }

    // Stencil-enabled D32_SFLOAT_S8_UINT directly in the 2-quarter (512B) quad-linear tile cache.
    if !depth_test && interior && quad_base == 0 && out_stencil_ref.is_none() {
        #[cfg(target_arch = "aarch64")]
        {
            let mut s_buf = [0u8; 64];
            for i in 0..64 {
                s_buf[i] = *tile_ptr.add(i * 8 + 4);
            }
            let (summary, dirty) = ds_tile_s8_neon(s_buf.as_mut_ptr(), live_mask, stencil_face);
            if dirty {
                for i in 0..64 {
                    *tile_ptr.add(i * 8 + 4) = s_buf[i];
                }
            }
            return (summary, dirty);
        }
        #[cfg(target_arch = "x86_64")]
        if crate::rop::has_avx2_fma() {
            let mut s_buf = [0u8; 64];
            for i in 0..64 {
                s_buf[i] = *tile_ptr.add(i * 8 + 4);
            }
            let (summary, dirty) = ds_tile_s8_avx2(s_buf.as_mut_ptr(), live_mask, stencil_face);
            if dirty {
                for i in 0..64 {
                    *tile_ptr.add(i * 8 + 4) = s_buf[i];
                }
            }
            return (summary, dirty);
        }
    }
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let p = tile_ptr.add(tlane * 8);
        let dst_z = *(p as *const f32);
        let dst_s = *p.add(4);
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
            let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *p.add(4) = masked;
                dirty = true;
            }
            continue;
        }
        let src_z = out_depth[lane];
        let depth_pass = if depth_test {
            if early_z_passed {
                true
            } else if hiz_reject {
                false
            } else {
                depth_compare(depth_cmp, src_z, dst_z)
            }
        } else {
            true
        };
        if !depth_pass {
            let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
            let masked = mask_stencil_write(dst_s, op_val, wr_mask);
            if masked != dst_s {
                *p.add(4) = masked;
                dirty = true;
            }
            continue;
        }
        surviving |= 1u64 << lane;
        let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
        let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
        let write_s = new_s != dst_s;
        if depth_test && depth_write {
            *(p as *mut f32) = src_z;
            wrote_any = true;
            dirty = true;
            accum_z_bounds(&mut z_min, &mut z_max, src_z);
            z_max = z_max.max(src_z);
            write_cnt += 1;
        }
        if write_s {
            *p.add(4) = new_s;
            dirty = true;
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: wrote_any,
            written_z_min: z_min,
            written_z_max: z_max,
            written_depth_count: write_cnt,
        },
        dirty,
    )
}

// ============================================================================
// 4× MSAA Cached-Tile Early-Z, Depth/Stencil ROP, Generic Fallback, & Resolve
// ============================================================================

/// Returns `true` when a stencil face state has ZERO side effects on depth-test failure and
/// never fails the stencil test itself (`compareOp == ALWAYS && (depthFailOp == KEEP || writeMask == 0)`).
/// Under this condition, coarse Hi-Z rejection and Early-Z pixel rejection are 100% bit-exact valid!
#[inline(always)]
pub const fn stencil_face_allows_early_z_reject(face: &StencilFaceState) -> bool {
    face.compare_op == sys::VK_COMPARE_OP_ALWAYS
        && (face.depth_fail_op == sys::VK_STENCIL_OP_KEEP || (face.write_mask & 0xFF) == 0)
}

/// Precompute per-sample depth delta `dz_s[s] = (sx - 0.5)*dz_dx + (sy - 0.5)*dz_dy`.
#[inline(always)]
fn sample_depth_deltas(tri: &TriangleSetup, samples: &SampleLocations) -> ([f32; 4], bool) {
    let (dz_dx, dz_dy) = tri.depth_gradients();
    let mut dz = [0.0f32; 4];
    for s in 0..4usize {
        let (sx, sy) = samples.offsets_f32[s];
        dz[s] = (sx - 0.5) * dz_dx + (sy - 0.5) * dz_dy;
    }
    let flat_z = dz_dx == 0.0 && dz_dy == 0.0;
    (dz, flat_z)
}

/// Early-Z test directly against an L1-resident quad-cache-line 8×8 4× MSAA `TileMsaa4`.
/// Updates `sample_cov[tlane]` in-place to the surviving sample mask and returns the surviving
/// pixel mask (bit `lane` set iff `sample_cov[tlane] != 0`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_z_tile_msaa4(
    tile: &TileMsaa4,
    packed: u64,
    format: sys::VkFormat,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    samples: &SampleLocations,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
) -> u64 {
    if cmp == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if cmp == sys::VK_COMPARE_OP_NEVER {
        let base_lane = (quad_base as usize) * 4;
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane < 64 {
                sample_cov[tlane] = 0;
            }
        }
        return 0;
    }

    let is_d32 =
        format == sys::VK_FORMAT_D32_SFLOAT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let (dz_s, flat_z) = sample_depth_deltas(tri, samples);
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & 0xF;
        if cov == 0 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                sample_cov[tlane] = 0;
                continue;
            }
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let is_packed = (packed & (1u64 << tlane)) != 0;
        let z_center_raw = tri.eval_depth_unclamped(px as f32 + 0.5, py as f32 + 0.5);
        let z_center_clamped = z_center_raw.clamp(tri.z_clamp_min, tri.z_clamp_max);
        if is_packed && flat_z {
            let (src_z, dst_z) = if is_d32 {
                (z_center_clamped, f32::from_bits(tile.0[s0_idx]))
            } else {
                (
                    (quantize_d24(z_center_clamped) as f32) * D24_INV,
                    ((tile.0[s0_idx] & 0x00FF_FFFF) as f32) * D24_INV,
                )
            };
            if depth_compare(cmp, src_z, dst_z) {
                surviving |= 1u64 << lane;
            } else {
                sample_cov[tlane] = 0;
            }
            continue;
        }
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let src_z_raw = (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max);
            let slot_idx = if is_packed { s0_idx } else { s0_idx + (s << 2) };
            let (src_z, dst_z) = if is_d32 {
                (src_z_raw, f32::from_bits(tile.0[slot_idx]))
            } else {
                (
                    (quantize_d24(src_z_raw) as f32) * D24_INV,
                    ((tile.0[slot_idx] & 0x00FF_FFFF) as f32) * D24_INV,
                )
            };
            if depth_compare(cmp, src_z, dst_z) {
                pass_cov |= 1u8 << s;
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

/// 4× MSAA Depth/Stencil test & writeback directly against an L1-resident `TileMsaa4`
/// with single-sample packed-pixel tracking (`packed: &mut u64`).
///
/// Updates `sample_cov[tlane]` in-place to the surviving sample mask (samples passing both
/// stencil & depth test). Returns `(summary, tile_modified)` where `summary.written_depth_count`
/// counts total written subsamples (`256` = full 8×8×4 tile overwrite for Hi-Z!).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_msaa4(
    tile: &mut TileMsaa4,
    mut stencil_tile: Option<&mut TileMsaa4S8>,
    packed: &mut u64,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    use_out_depth: bool,
    tri: &TriangleSetup,
    samples: &SampleLocations,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    let is_d32 =
        format == sys::VK_FORMAT_D32_SFLOAT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let has_s = format == sys::VK_FORMAT_D24_UNORM_S8_UINT
        || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let base_lane = (quad_base as usize) * 4;
    let (dz_s, tri_flat_z) = if use_out_depth {
        ([0.0f32; 4], true)
    } else {
        sample_depth_deltas(tri, samples)
    };

    if !(stencil_test && has_s) {
        let eff_cmp = if depth_test {
            depth_cmp
        } else {
            sys::VK_COMPARE_OP_ALWAYS
        };
        let eff_write = depth_test && depth_write;
        if hiz_reject || eff_cmp == sys::VK_COMPARE_OP_NEVER {
            let mut m = live_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane < 64 {
                    sample_cov[tlane] = 0;
                }
            }
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }

        let mut surviving = 0u64;
        let mut wrote_any = false;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut write_cnt = 0u32;
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane >= 64 {
                continue;
            }
            let cov = sample_cov[tlane] & 0xF;
            if cov == 0 {
                continue;
            }
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if !interior {
                if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                    sample_cov[tlane] = 0;
                    continue;
                }
            }
            let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
            let bit = 1u64 << tlane;
            let is_packed = (*packed & bit) != 0;
            let (z_center_raw, z_center_clamped) = if use_out_depth {
                let z = out_depth[lane];
                (z, z)
            } else {
                let raw = tri.eval_depth_unclamped(px as f32 + 0.5, py as f32 + 0.5);
                (raw, raw.clamp(tri.z_clamp_min, tri.z_clamp_max))
            };
            let z_center = if is_d32 {
                z_center_clamped
            } else {
                (quantize_d24(z_center_clamped) as f32) * D24_INV
            };

            // Fast packed-Z path for full-coverage flat-Z (or FS-written depth) pixels!
            if cov == 0xF && tri_flat_z && (is_packed || early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS) {
                let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[s0_idx])
                    } else {
                        ((tile.0[s0_idx] & 0x00FF_FFFF) as f32) * D24_INV
                    };
                    depth_compare(eff_cmp, z_center, dst_z)
                };
                if !pass {
                    sample_cov[tlane] = 0;
                    continue;
                }
                surviving |= 1u64 << lane;
                if eff_write {
                    if format == sys::VK_FORMAT_D32_SFLOAT {
                        tile.0[s0_idx] = z_center.to_bits();
                        *packed |= bit;
                    } else if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
                        let z_bits = z_center.to_bits();
                        if is_packed {
                            tile.0[s0_idx] = z_bits;
                        } else {
                            tile.0[s0_idx] = z_bits;
                            tile.0[s0_idx + 4] = z_bits;
                            tile.0[s0_idx + 8] = z_bits;
                            tile.0[s0_idx + 12] = z_bits;
                        }
                    } else if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                        if is_packed {
                            tile.0[s0_idx] = (tile.0[s0_idx] & 0xFF00_0000) | quantize_d24(z_center_clamped);
                        } else {
                            let d24 = quantize_d24(z_center_clamped);
                            for s in 0..4usize {
                                let idx = s0_idx + (s << 2);
                                tile.0[idx] = (tile.0[idx] & 0xFF00_0000) | d24;
                            }
                        }
                    } else {
                        tile.0[s0_idx] = quantize_d24(z_center_clamped);
                        *packed |= bit;
                    }
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, z_center);
                    write_cnt += 4;
                }
                continue;
            }

            // General per-sample Z test & write (exact Z-intersection anti-aliasing!).
            let mut pass_cov = 0u8;
            let mut sample_z = [0.0f32; 4];
            let mut cm = cov;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                let src_z_raw = if use_out_depth {
                    z_center_clamped
                } else {
                    (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
                };
                let src_z = if is_d32 {
                    src_z_raw
                } else {
                    (quantize_d24(src_z_raw) as f32) * D24_INV
                };
                sample_z[s] = src_z;
                let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let idx = if is_packed { s0_idx } else { s0_idx + (s << 2) };
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[idx])
                    } else {
                        ((tile.0[idx] & 0x00FF_FFFF) as f32) * D24_INV
                    };
                    depth_compare(eff_cmp, src_z, dst_z)
                };
                if pass {
                    pass_cov |= 1u8 << s;
                }
            }
            sample_cov[tlane] = pass_cov;
            if pass_cov == 0 {
                continue;
            }
            surviving |= 1u64 << lane;
            if eff_write {
                if is_packed {
                    tile.unpack_pixel(tlane);
                    if let Some(st) = stencil_tile.as_deref_mut() {
                        st.unpack_pixel(tlane);
                    }
                    *packed &= !bit;
                }
                let mut wm = pass_cov;
                while wm != 0 {
                    let s = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    let idx = s0_idx + (s << 2);
                    let sz = sample_z[s];
                    if is_d32 {
                        tile.0[idx] = sz.to_bits();
                    } else if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                        tile.0[idx] = (tile.0[idx] & 0xFF00_0000) | quantize_d24(sz);
                    } else {
                        tile.0[idx] = quantize_d24(sz);
                    }
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, sz);
                    write_cnt += 1;
                }
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: wrote_any,
                written_z_min: z_min,
                written_z_max: z_max,
                written_depth_count: write_cnt,
            },
            wrote_any,
        );
    }

    // Stencil-enabled D24_UNORM_S8_UINT / D32_SFLOAT_S8_UINT per-sample in `TileMsaa4`.
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let ez_safe_stencil = stencil_face_allows_early_z_reject(stencil_face);
    let simple_replace_stencil = ez_safe_stencil
        && out_stencil_ref.is_none()
        && stencil_face.pass_op == sys::VK_STENCIL_OP_REPLACE;
    let simple_replace_bits = base_ref_u8 & wr_mask;
    let simple_keep_mask = !wr_mask;
    let eff_depth_cmp = if depth_test {
        depth_cmp
    } else {
        sys::VK_COMPARE_OP_ALWAYS
    };
    let eff_depth_write = depth_test && depth_write;
    if ez_safe_stencil && (hiz_reject || eff_depth_cmp == sys::VK_COMPARE_OP_NEVER) {
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane < 64 {
                sample_cov[tlane] = 0;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut dirty = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & 0xF;
        if cov == 0 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                sample_cov[tlane] = 0;
                continue;
            }
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let bit = 1u64 << tlane;
        let is_packed = (*packed & bit) != 0;
        let (z_center_raw, z_center_clamped) = if use_out_depth {
            let z = out_depth[lane];
            (z, z)
        } else {
            let raw = tri.eval_depth_unclamped(px as f32 + 0.5, py as f32 + 0.5);
            (raw, raw.clamp(tri.z_clamp_min, tri.z_clamp_max))
        };
        let z_center = if is_d32 {
            z_center_clamped
        } else {
            (quantize_d24(z_center_clamped) as f32) * D24_INV
        };

        // Fast path for depth-fail-preserving stencil writes (`compareOp == ALWAYS`,
        // `depthFailOp == KEEP`, e.g. SSAO entity mask / sky stencil): skip stencil on depth fail,
        // avoid unpacking packed pixels unless a sample actually writes!
        if ez_safe_stencil {
            if cov == 0xF && tri_flat_z && is_packed {
                let pass = if early_z_passed || eff_depth_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[s0_idx])
                    } else {
                        ((tile.0[s0_idx] & 0x00FF_FFFF) as f32) * D24_INV
                    };
                    depth_compare(eff_depth_cmp, z_center, dst_z)
                };
                if !pass {
                    sample_cov[tlane] = 0;
                    continue;
                }
                surviving |= 1u64 << lane;
                let ref_u8 = if let Some(sr) = out_stencil_ref {
                    (sr[lane] & 0xFF) as u8
                } else {
                    base_ref_u8
                };
                let dst_s = if is_d32 {
                    stencil_tile.as_deref().map_or(0, |st| st.0[s0_idx])
                } else {
                    (tile.0[s0_idx] >> 24) as u8
                };
                let new_s = if simple_replace_stencil {
                    (dst_s & simple_keep_mask) | simple_replace_bits
                } else {
                    let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
                    mask_stencil_write(dst_s, op_val, wr_mask)
                };
                let write_s = new_s != dst_s;
                if eff_depth_write || write_s {
                    if is_d32 {
                        if eff_depth_write {
                            tile.0[s0_idx] = z_center.to_bits();
                        }
                        if write_s {
                            if let Some(st) = stencil_tile.as_deref_mut() {
                                st.0[s0_idx] = new_s;
                            }
                        }
                    } else {
                        let d_bits = if eff_depth_write {
                            quantize_d24(z_center)
                        } else {
                            tile.0[s0_idx] & 0x00FF_FFFF
                        };
                        let s_bits = if write_s {
                            (new_s as u32) << 24
                        } else {
                            tile.0[s0_idx] & 0xFF00_0000
                        };
                        tile.0[s0_idx] = d_bits | s_bits;
                    }
                    dirty = true;
                    if eff_depth_write {
                        wrote_any = true;
                        accum_z_bounds(&mut z_min, &mut z_max, z_center);
                        write_cnt += 4;
                    }
                }
                continue;
            }
            let mut pass_cov = 0u8;
            let mut sample_z = [0.0f32; 4];
            let mut cm = cov;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                let src_z_raw = if use_out_depth {
                    z_center_clamped
                } else {
                    (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
                };
                let src_z = if is_d32 {
                    src_z_raw
                } else {
                    (quantize_d24(src_z_raw) as f32) * D24_INV
                };
                sample_z[s] = src_z;
                let pass = if early_z_passed || eff_depth_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let idx = if is_packed { s0_idx } else { s0_idx + (s << 2) };
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[idx])
                    } else {
                        ((tile.0[idx] & 0x00FF_FFFF) as f32) * D24_INV
                    };
                    depth_compare(eff_depth_cmp, src_z, dst_z)
                };
                if pass {
                    pass_cov |= 1u8 << s;
                }
            }
            sample_cov[tlane] = pass_cov;
            if pass_cov == 0 {
                continue;
            }
            surviving |= 1u64 << lane;
            if is_packed && (eff_depth_write || wr_mask != 0) {
                tile.unpack_pixel(tlane);
                if let Some(st) = stencil_tile.as_deref_mut() {
                    st.unpack_pixel(tlane);
                }
                *packed &= !bit;
            }
            let ref_u8 = if let Some(sr) = out_stencil_ref {
                (sr[lane] & 0xFF) as u8
            } else {
                base_ref_u8
            };
            let mut wm = pass_cov;
            while wm != 0 {
                let s = wm.trailing_zeros() as usize;
                wm &= wm - 1;
                let idx = s0_idx + (s << 2);
                let sz = sample_z[s];
                let dst_s = if is_d32 {
                    stencil_tile.as_deref().map_or(0, |st| st.0[idx])
                } else {
                    (tile.0[idx] >> 24) as u8
                };
                let new_s = if simple_replace_stencil {
                    (dst_s & simple_keep_mask) | simple_replace_bits
                } else {
                    let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
                    mask_stencil_write(dst_s, op_val, wr_mask)
                };
                let write_s = new_s != dst_s;
                if eff_depth_write || write_s {
                    if is_d32 {
                        if eff_depth_write {
                            tile.0[idx] = sz.to_bits();
                        }
                        if write_s {
                            if let Some(st) = stencil_tile.as_deref_mut() {
                                st.0[idx] = new_s;
                            }
                        }
                    } else {
                        let v = tile.0[idx];
                        let d_bits = if eff_depth_write {
                            quantize_d24(sz)
                        } else {
                            v & 0x00FF_FFFF
                        };
                        let s_bits = if write_s {
                            (new_s as u32) << 24
                        } else {
                            v & 0xFF00_0000
                        };
                        tile.0[idx] = d_bits | s_bits;
                    }
                    dirty = true;
                    if eff_depth_write {
                        wrote_any = true;
                        accum_z_bounds(&mut z_min, &mut z_max, sz);
                        write_cnt += 1;
                    }
                }
            }
            continue;
        }

        if is_packed {
            tile.unpack_pixel(tlane);
            if let Some(st) = stencil_tile.as_deref_mut() {
                st.unpack_pixel(tlane);
            }
            *packed &= !bit;
        }
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let idx = s0_idx + (s << 2);
            let v = tile.0[idx];
            let (dst_z, dst_s) = if is_d32 {
                (
                    f32::from_bits(v),
                    stencil_tile.as_deref().map_or(0, |st| st.0[idx]),
                )
            } else {
                (((v & 0x00FF_FFFF) as f32) * D24_INV, (v >> 24) as u8)
            };
            if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
                let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    if is_d32 {
                        if let Some(st) = stencil_tile.as_deref_mut() {
                            st.0[idx] = masked;
                        }
                    } else {
                        tile.0[idx] = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                    }
                    dirty = true;
                }
                continue;
            }
            let src_z_raw = if use_out_depth {
                z_center_clamped
            } else {
                (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
            };
            let src_z = if is_d32 {
                src_z_raw
            } else {
                (quantize_d24(src_z_raw) as f32) * D24_INV
            };
            let depth_pass = if depth_test {
                if early_z_passed {
                    true
                } else if hiz_reject {
                    false
                } else {
                    depth_compare(depth_cmp, src_z, dst_z)
                }
            } else {
                true
            };
            if !depth_pass {
                let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    if is_d32 {
                        if let Some(st) = stencil_tile.as_deref_mut() {
                            st.0[idx] = masked;
                        }
                    } else {
                        tile.0[idx] = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                    }
                    dirty = true;
                }
                continue;
            }
            pass_cov |= 1u8 << s;
            let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
            let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
            let write_s = new_s != dst_s;
            if (depth_test && depth_write) || write_s {
                if is_d32 {
                    if depth_test && depth_write {
                        tile.0[idx] = src_z.to_bits();
                    }
                    if write_s {
                        if let Some(st) = stencil_tile.as_deref_mut() {
                            st.0[idx] = new_s;
                        }
                    }
                } else {
                    let d_bits = if depth_test && depth_write {
                        quantize_d24(src_z)
                    } else {
                        v & 0x00FF_FFFF
                    };
                    let s_bits = if write_s {
                        (new_s as u32) << 24
                    } else {
                        v & 0xFF00_0000
                    };
                    tile.0[idx] = d_bits | s_bits;
                }
                dirty = true;
                if depth_test && depth_write {
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, src_z);
                    write_cnt += 1;
                }
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: wrote_any,
            written_z_min: z_min,
            written_z_max: z_max,
            written_depth_count: write_cnt,
        },
        dirty,
    )
}

/// Cached 4× MSAA stencil-only wave evaluation directly in L1 `TileMsaa4S8` (`VK_FORMAT_S8_UINT`,
/// 1 quarter / 256 B per 8×8 tile). Keeps uniform pixels packed (`*packed` bit = 1) on full-coverage
/// updates and on fail-KEEP rejections, and re-packs unpacked pixels when all 4 samples converge
/// (e.g., Skia stencil-and-cover `pass_op = ZERO`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_msaa4_s8(
    tile: &mut TileMsaa4S8,
    packed: &mut u64,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    let base_lane = (quad_base as usize) * 4;
    if !stencil_test {
        let mut surviving = 0u64;
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane >= 64 {
                continue;
            }
            let cov = sample_cov[tlane] & 0xF;
            if cov == 0 {
                continue;
            }
            if !interior {
                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
                let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
                let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
                if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                    sample_cov[tlane] = 0;
                    continue;
                }
            }
            surviving |= 1u64 << lane;
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_op = stencil_face.compare_op;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let fail_op = stencil_face.fail_op;
    let pass_op = stencil_face.pass_op;

    let mut surviving = 0u64;
    let mut dirty = false;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & 0xF;
        if cov == 0 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                sample_cov[tlane] = 0;
                continue;
            }
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let bit = 1u64 << tlane;
        let is_packed = (*packed & bit) != 0;
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };

        if is_packed {
            let dst_s = tile.0[s0_idx];
            if !stencil_compare(cmp_op, ref_u8, dst_s, cmp_mask) {
                sample_cov[tlane] = 0;
                if wr_mask != 0 && fail_op != sys::VK_STENCIL_OP_KEEP {
                    let op_val = apply_stencil_op(fail_op, dst_s, ref_u8);
                    let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                    if new_s != dst_s {
                        if cov == 0xF {
                            tile.0[s0_idx] = new_s;
                        } else {
                            tile.unpack_pixel(tlane);
                            *packed &= !bit;
                            let mut wm = cov;
                            while wm != 0 {
                                let s = wm.trailing_zeros() as usize;
                                wm &= wm - 1;
                                tile.0[s0_idx + (s << 2)] = new_s;
                            }
                        }
                        dirty = true;
                    }
                }
                continue;
            }
            surviving |= 1u64 << lane;
            if wr_mask != 0 && pass_op != sys::VK_STENCIL_OP_KEEP {
                let op_val = apply_stencil_op(pass_op, dst_s, ref_u8);
                let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                if new_s != dst_s {
                    if cov == 0xF {
                        tile.0[s0_idx] = new_s;
                    } else {
                        tile.unpack_pixel(tlane);
                        *packed &= !bit;
                        let mut wm = cov;
                        while wm != 0 {
                            let s = wm.trailing_zeros() as usize;
                            wm &= wm - 1;
                            tile.0[s0_idx + (s << 2)] = new_s;
                        }
                    }
                    dirty = true;
                }
            }
            continue;
        }

        // Unpacked pixel: test and update each covered sample independently.
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let idx = s0_idx + (s << 2);
            let dst_s = tile.0[idx];
            if !stencil_compare(cmp_op, ref_u8, dst_s, cmp_mask) {
                if wr_mask != 0 && fail_op != sys::VK_STENCIL_OP_KEEP {
                    let op_val = apply_stencil_op(fail_op, dst_s, ref_u8);
                    let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                    if new_s != dst_s {
                        tile.0[idx] = new_s;
                        dirty = true;
                    }
                }
                continue;
            }
            pass_cov |= 1u8 << s;
            if wr_mask != 0 && pass_op != sys::VK_STENCIL_OP_KEEP {
                let op_val = apply_stencil_op(pass_op, dst_s, ref_u8);
                let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                if new_s != dst_s {
                    tile.0[idx] = new_s;
                    dirty = true;
                }
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
        // Re-pack pixel if all 4 samples now agree (e.g. cover pass zeroing stencil back to 0).
        let v0 = tile.0[s0_idx];
        if tile.0[s0_idx + 4] == v0 && tile.0[s0_idx + 8] == v0 && tile.0[s0_idx + 12] == v0 {
            *packed |= bit;
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        },
        dirty,
    )
}

/// Generic 4× MSAA Depth/Stencil evaluation for non-cached formats (`D16`, `D16_S8`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_attachment_msaa4_generic(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    use_out_depth: bool,
    tri: &TriangleSetup,
    samples: &SampleLocations,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> DepthTileSummary {
    if att.ptr.is_null() {
        return DepthTileSummary {
            surviving_mask: live_mask,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        };
    }
    let has_d = format_has_depth(att.format);
    let has_s = format_has_stencil(att.format);
    let do_stencil = stencil_test && has_s;
    let do_depth = depth_test && has_d;
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let (dz_s, _) = if use_out_depth {
        ([0.0f32; 4], true)
    } else {
        sample_depth_deltas(tri, samples)
    };
    let base_lane = (quad_base as usize) * 4;
    let max_samples = att.samples.clamp(1, 4) as usize;
    let sample_mask_max = (1u8 << max_samples) - 1;

    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & sample_mask_max;
        if cov == 0 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if px < 0 || py < 0 || (px as u32) >= att.width || (py as u32) >= att.height {
            continue;
        }
        let ux = px as u32;
        let uy = py as u32;
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        let (z_center_raw, z_center_clamped) = if use_out_depth {
            let z = out_depth[lane];
            (z, z)
        } else {
            let raw = tri.eval_depth_unclamped(px as f32 + 0.5, py as f32 + 0.5);
            (raw, raw.clamp(tri.z_clamp_min, tri.z_clamp_max))
        };
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let (dst_z, dst_s) = read_depth_stencil_sample(att, ux, uy, s);
            if do_stencil && !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
                let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
                let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                if new_s != dst_s {
                    write_depth_stencil_sample(att, ux, uy, s, false, 0.0, true, new_s);
                }
                continue;
            }
            let src_z_raw = if use_out_depth {
                z_center_clamped
            } else {
                (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
            };
            let src_z = quantize_depth_for_format(att.format, src_z_raw);
            let depth_pass = if do_depth {
                if early_z_passed {
                    true
                } else if hiz_reject {
                    false
                } else {
                    depth_compare(depth_cmp, src_z, dst_z)
                }
            } else {
                true
            };
            if !depth_pass {
                if do_stencil {
                    let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
                    let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                    if new_s != dst_s {
                        write_depth_stencil_sample(att, ux, uy, s, false, 0.0, true, new_s);
                    }
                }
                continue;
            }
            pass_cov |= 1u8 << s;
            let write_d = do_depth && depth_write;
            let (write_s, new_s) = if do_stencil {
                let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
                let ns = mask_stencil_write(dst_s, op_val, wr_mask);
                (ns != dst_s, ns)
            } else {
                (false, dst_s)
            };
            if write_d || write_s {
                write_depth_stencil_sample(att, ux, uy, s, write_d, src_z, write_s, new_s);
                if write_d {
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, src_z);
                    write_cnt += 1;
                }
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    DepthTileSummary {
        surviving_mask: surviving,
        wrote_any_depth: wrote_any,
        written_z_min: z_min,
        written_z_max: z_max,
        written_depth_count: write_cnt,
    }
}

/// Resolve a 4× MSAA depth/stencil attachment (`src`) into a 1× depth/stencil attachment (`dst`)
/// over `area`, supporting independent Vulkan 1.2 depth & stencil resolve modes
/// (`SAMPLE_ZERO`, `AVERAGE`, `MIN`, `MAX`, `NONE`).
pub unsafe fn resolve_depth_stencil_attachment_msaa4(
    src: &ActiveAttachment,
    dst: &ActiveAttachment,
    area: PixelRect,
    depth_mode: sys::VkResolveModeFlagBits,
    stencil_mode: sys::VkResolveModeFlagBits,
    fast_clear: Option<&FastClearPlane>,
) {
    if src.ptr.is_null() || dst.ptr.is_null() {
        return;
    }
    let do_d = depth_mode != sys::VK_RESOLVE_MODE_NONE
        && format_has_depth(src.format)
        && format_has_depth(dst.format);
    let do_s = stencil_mode != sys::VK_RESOLVE_MODE_NONE
        && format_has_stencil(src.format)
        && format_has_stencil(dst.format);
    if !do_d && !do_s {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: src.width.min(dst.width) as i32,
        max_y: src.height.min(dst.height) as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let n_samples = src.samples.clamp(1, 4) as usize;
    for py in bounds.min_y..bounds.max_y {
        for px in bounds.min_x..bounds.max_x {
            let ux = px as u32;
            let uy = py as u32;
            if let Some(fc) = fast_clear {
                if let Some((word, s8)) = fc.lookup_tile_ds(ux >> 3, uy >> 3, src) {
                    let (cd, cs) = match src.format {
                        sys::VK_FORMAT_D32_SFLOAT => (f32::from_bits(word), 0u8),
                        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => (f32::from_bits(word), s8),
                        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                            (((word & 0x00FF_FFFF) as f32) * D24_INV, (word >> 24) as u8)
                        }
                        sys::VK_FORMAT_S8_UINT => (1.0, s8),
                        sys::VK_FORMAT_D16_UNORM => (((word & 0xFFFF) as f32) * D16_INV, 0u8),
                        sys::VK_FORMAT_D16_UNORM_S8_UINT => (
                            ((word & 0xFFFF) as f32) * D16_INV,
                            ((word >> 16) & 0xFF) as u8,
                        ),
                        _ => (((word & 0x00FF_FFFF) as f32) * D24_INV, 0u8),
                    };
                    write_depth_stencil_sample(dst, ux, uy, 0, do_d, cd, do_s, cs);
                    continue;
                }
            }
            let (d0, s0) = read_depth_stencil_sample(src, ux, uy, 0);
            let mut out_d = d0;
            let mut out_s = s0;
            if n_samples > 1 {
                if do_d && depth_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                    let mut sum = d0;
                    let mut mn = d0;
                    let mut mx = d0;
                    for s in 1..n_samples {
                        let (ds, _) = read_depth_stencil_sample(src, ux, uy, s);
                        sum += ds;
                        mn = mn.min(ds);
                        mx = mx.max(ds);
                    }
                    out_d = match depth_mode {
                        sys::VK_RESOLVE_MODE_AVERAGE_BIT => sum / (n_samples as f32),
                        sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                        sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                        _ => d0,
                    };
                }
                if do_s && stencil_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                    let mut mn = s0;
                    let mut mx = s0;
                    for s in 1..n_samples {
                        let (_, ss) = read_depth_stencil_sample(src, ux, uy, s);
                        mn = mn.min(ss);
                        mx = mx.max(ss);
                    }
                    out_s = match stencil_mode {
                        sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                        sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                        _ => s0,
                    };
                }
            }
            write_depth_stencil_sample(dst, ux, uy, 0, do_d, out_d, do_s, out_s);
        }
    }
}

// ============================================================================
// Per-8×8-Tile 32-bit Hi-Z (`z_lo`, `z_hi`) for Trivial Tile Accept / Reject
// ============================================================================

/// 8-byte per-tile conservative depth range (`f32` accommodates both D24S8 and D32F).
/// `z_lo` is stored XORed with `(-inf).to_bits()` and `z_hi` XORed with `(+inf).to_bits()` so
/// all-zero OS demand-paged memory represents the truly conservative default `(-inf, +inf)`
/// (safe for unrestricted depth ranges and NaN/unbounded shader depth writes).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct HiZTile {
    z_lo_xor: u32,
    z_hi_xor: u32,
}

impl HiZTile {
    const NEG_INF_BITS: u32 = f32::NEG_INFINITY.to_bits();
    const POS_INF_BITS: u32 = f32::INFINITY.to_bits();

    #[inline(always)]
    pub const fn new(z_lo: f32, z_hi: f32) -> Self {
        Self {
            z_lo_xor: z_lo.to_bits() ^ Self::NEG_INF_BITS,
            z_hi_xor: z_hi.to_bits() ^ Self::POS_INF_BITS,
        }
    }

    #[inline(always)]
    pub const fn z_lo(self) -> f32 {
        f32::from_bits(self.z_lo_xor ^ Self::NEG_INF_BITS)
    }

    #[inline(always)]
    pub const fn z_hi(self) -> f32 {
        f32::from_bits(self.z_hi_xor ^ Self::POS_INF_BITS)
    }

    #[inline(always)]
    pub fn set_z_lo(&mut self, z_lo: f32) {
        self.z_lo_xor = z_lo.to_bits() ^ Self::NEG_INF_BITS;
    }

    #[inline(always)]
    pub fn set_z_hi(&mut self, z_hi: f32) {
        self.z_hi_xor = z_hi.to_bits() ^ Self::POS_INF_BITS;
    }
}

impl Default for HiZTile {
    fn default() -> Self {
        Self {
            z_lo_xor: 0,
            z_hi_xor: 0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HiZResult {
    /// Every pixel in the tile is guaranteed to fail the depth test (skip FS + ROP!).
    TrivialReject,
    /// Every pixel in the tile is guaranteed to pass the depth test (skip per-pixel Z compare!).
    TrivialAccept,
    /// Depth ranges overlap; fall back to per-pixel depth test.
    Indeterminate,
}

/// Demand-zeroed Hi-Z table covering all 1,048,576 8×8 tiles (`8K × 8K`) + coarse 64×64
/// super-tile Hi-Z table (`16,384` super-tiles) indexed by Morton `tile_idx` / `st_idx`.
///
/// Exclusive ownership in `SuperTileScheduler` guarantees race-free read/write of both
/// `super_tiles[st_idx]` and all 64 inner `tiles[(st_idx << 6)..((st_idx + 1) << 6)]`
/// with zero atomics or locks.
/// Identity + valid area of the attachment currently tracked by `HiZTable` / `MsaaPackedTable`,
/// allowing safe persistence across `VK_ATTACHMENT_LOAD_OP_LOAD` render passes on the same target.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AttachmentTrackKey {
    pub epoch: u64,
    pub ptr: usize,
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    pub samples: u32,
    pub row_stride: u32,
    pub sample_stride: u64,
    pub valid_min_x: i32,
    pub valid_min_y: i32,
    pub valid_max_x: i32,
    pub valid_max_y: i32,
}

impl AttachmentTrackKey {
    #[inline]
    pub fn from_attachment(att: &ActiveAttachment, area: PixelRect, epoch: u64) -> Self {
        Self {
            epoch,
            ptr: att.ptr as usize,
            width: att.width,
            height: att.height,
            format: att.format,
            samples: att.samples,
            row_stride: att.row_stride,
            sample_stride: att.sample_stride,
            valid_min_x: area.min_x,
            valid_min_y: area.min_y,
            valid_max_x: area.max_x,
            valid_max_y: area.max_y,
        }
    }

    #[inline]
    pub fn covers(&self, att: &ActiveAttachment, area: PixelRect, epoch: u64) -> bool {
        self.ptr != 0
            && self.epoch == epoch
            && self.ptr == att.ptr as usize
            && self.width == att.width
            && self.height == att.height
            && self.format == att.format
            && self.samples == att.samples
            && self.row_stride == att.row_stride
            && self.sample_stride == att.sample_stride
            && area.min_x >= self.valid_min_x
            && area.min_y >= self.valid_min_y
            && area.max_x <= self.valid_max_x
            && area.max_y <= self.valid_max_y
    }
}

pub struct HiZTable {
    tiles: Box<[UnsafeCell<HiZTile>; MAX_TILES]>,
    super_tiles: Box<[CachePadded<UnsafeCell<HiZTile>>; MAX_SUPER_TILES]>,
    owner: UnsafeCell<AttachmentTrackKey>,
    st_size: SuperTileSize,
}

unsafe impl Send for HiZTable {}
unsafe impl Sync for HiZTable {}

#[inline(always)]
fn eval_hiz_bounds(t: HiZTile, op: sys::VkCompareOp, tri_z_min: f32, tri_z_max: f32) -> HiZResult {
    match op {
        sys::VK_COMPARE_OP_NEVER => return HiZResult::TrivialReject,
        sys::VK_COMPARE_OP_ALWAYS => return HiZResult::TrivialAccept,
        _ => {}
    }
    let t_z_lo = t.z_lo();
    let t_z_hi = t.z_hi();
    if !t_z_lo.is_finite() || !t_z_hi.is_finite() || !tri_z_min.is_finite() || !tri_z_max.is_finite()
    {
        return HiZResult::Indeterminate;
    }
    match op {
        sys::VK_COMPARE_OP_LESS => {
            if tri_z_min >= t_z_hi {
                HiZResult::TrivialReject
            } else if tri_z_max < t_z_lo {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => {
            if tri_z_min > t_z_hi {
                HiZResult::TrivialReject
            } else if tri_z_max <= t_z_lo {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_GREATER => {
            if tri_z_max <= t_z_lo {
                HiZResult::TrivialReject
            } else if tri_z_min > t_z_hi {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => {
            if tri_z_max < t_z_lo {
                HiZResult::TrivialReject
            } else if tri_z_min >= t_z_hi {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_EQUAL => {
            if tri_z_max < t_z_lo || tri_z_min > t_z_hi {
                HiZResult::TrivialReject
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_NOT_EQUAL => {
            if tri_z_max < t_z_lo || tri_z_min > t_z_hi {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        _ => HiZResult::Indeterminate,
    }
}

impl HiZTable {
    #[cfg(test)]
    pub fn new_boxed() -> Self {
        Self::new_boxed_with_size(SuperTileSize::S64)
    }

    pub fn new_boxed_with_size(st_size: SuperTileSize) -> Self {
        Self {
            tiles: unsafe { box_zeroed_array::<UnsafeCell<HiZTile>, MAX_TILES>() },
            super_tiles: unsafe {
                box_zeroed_array::<CachePadded<UnsafeCell<HiZTile>>, MAX_SUPER_TILES>()
            },
            owner: UnsafeCell::new(AttachmentTrackKey::default()),
            st_size,
        }
    }

    #[inline]
    pub fn matches_owner(&self, att: &ActiveAttachment, area: PixelRect, epoch: u64) -> bool {
        unsafe { (*self.owner.get()).covers(att, area, epoch) }
    }

    #[inline]
    pub fn set_owner(&self, att: &ActiveAttachment, area: PixelRect, epoch: u64) {
        unsafe {
            *self.owner.get() = AttachmentTrackKey::from_attachment(att, area, epoch);
        }
    }

    #[inline]
    pub fn owner_ptr(&self) -> usize {
        unsafe { (*self.owner.get()).ptr }
    }

    #[inline]
    pub fn invalidate_all(&self) {
        unsafe {
            *self.owner.get() = AttachmentTrackKey::default();
        }
    }

    #[inline]
    pub fn invalidate_ptr(&self, ptr: *const u8) {
        if ptr.is_null() {
            return;
        }
        unsafe {
            if (*self.owner.get()).ptr == ptr as usize {
                *self.owner.get() = AttachmentTrackKey::default();
            }
        }
    }

    /// Initialize Hi-Z bounds for all 8×8 tiles and 64×64 super-tiles overlapping `area` on pass
    /// begin (called on CP thread while tiles are idle).
    pub fn reset_area(&self, area: PixelRect, z_lo: f32, z_hi: f32) {
        let (tx0, ty0, tx1, ty1) = area.tile_bounds();
        let tx0 = tx0.clamp(0, TILE_GRID_DIM as i32);
        let ty0 = ty0.clamp(0, TILE_GRID_DIM as i32);
        let tx1 = tx1.clamp(0, TILE_GRID_DIM as i32);
        let ty1 = ty1.clamp(0, TILE_GRID_DIM as i32);
        let val = HiZTile::new(z_lo, z_hi);
        let conservative = HiZTile::default();
        for ty in ty0..ty1 {
            let py0 = ty * 8;
            let py1 = py0 + 8;
            let y_full = py0 >= area.min_y && py1 <= area.max_y;
            for tx in tx0..tx1 {
                let px0 = tx * 8;
                let px1 = px0 + 8;
                let full_tile = y_full && px0 >= area.min_x && px1 <= area.max_x;
                let idx = morton_tile_idx(tx as u32, ty as u32);
                unsafe {
                    *self.tiles[idx].get() = if full_tile { val } else { conservative };
                }
            }
        }

        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let stx0 = (area.min_x >> st_shift).clamp(0, st_grid);
        let sty0 = (area.min_y >> st_shift).clamp(0, st_grid);
        let stx1 = ((area.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid);
        let sty1 = ((area.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid);
        for sty in sty0..sty1 {
            let py0 = sty * st_px;
            let py1 = py0 + st_px;
            let y_full = py0 >= area.min_y && py1 <= area.max_y;
            for stx in stx0..stx1 {
                let px0 = stx * st_px;
                let px1 = px0 + st_px;
                let full_st = y_full && px0 >= area.min_x && px1 <= area.max_x;
                let st_idx = morton_st_idx(stx as u32, sty as u32);
                unsafe {
                    *self.super_tiles[st_idx].get() = if full_st { val } else { conservative };
                }
            }
        }
    }

    /// Test a triangle's tile-clamped `[tri_z_min, tri_z_max]` against `tiles[tile_idx]`.
    ///
    /// # Safety
    /// Caller must hold exclusive tile/super-tile ownership of `tile_idx`.
    #[inline]
    pub unsafe fn test_tile(
        &self,
        tile_idx: usize,
        op: sys::VkCompareOp,
        tri_z_min: f32,
        tri_z_max: f32,
    ) -> HiZResult {
        eval_hiz_bounds(*self.tiles[tile_idx].get(), op, tri_z_min, tri_z_max)
    }

    /// Test a triangle's super-tile-clamped `[tri_z_min, tri_z_max]` against `super_tiles[st_idx]`.
    ///
    /// # Safety
    /// Caller must hold exclusive super-tile ownership of `st_idx`.
    #[inline]
    pub unsafe fn test_supertile(
        &self,
        st_idx: usize,
        op: sys::VkCompareOp,
        tri_z_min: f32,
        tri_z_max: f32,
    ) -> HiZResult {
        eval_hiz_bounds(*self.super_tiles[st_idx].get(), op, tri_z_min, tri_z_max)
    }

    /// Conservatively expand (or replace on full-tile opaque overwrite) 8×8 tile Hi-Z bounds.
    ///
    /// # Safety
    /// Caller must hold exclusive tile/super-tile ownership of `tile_idx`.
    #[inline]
    pub unsafe fn update_tile(
        &self,
        tile_idx: usize,
        written_min: f32,
        written_max: f32,
        full_tile_overwrite: bool,
    ) {
        let cell = &mut *self.tiles[tile_idx].get();
        if !written_min.is_finite() || !written_max.is_finite() {
            *cell = HiZTile::default();
        } else if full_tile_overwrite {
            cell.set_z_lo(written_min);
            cell.set_z_hi(written_max);
        } else {
            cell.set_z_lo(cell.z_lo().min(written_min));
            cell.set_z_hi(cell.z_hi().max(written_max));
        }
    }

    /// Conservatively expand (or replace when all 64 inner 8×8 tiles were fully overwritten)
    /// 64×64 super-tile Hi-Z bounds.
    ///
    /// # Safety
    /// Caller must hold exclusive super-tile ownership of `st_idx`.
    #[inline]
    pub unsafe fn update_supertile(
        &self,
        st_idx: usize,
        written_min: f32,
        written_max: f32,
        full_supertile_overwrite: bool,
    ) {
        let cell = &mut *self.super_tiles[st_idx].get();
        if !written_min.is_finite() || !written_max.is_finite() {
            *cell = HiZTile::default();
        } else if full_supertile_overwrite {
            cell.set_z_lo(written_min);
            cell.set_z_hi(written_max);
        } else {
            cell.set_z_lo(cell.z_lo().min(written_min));
            cell.set_z_hi(cell.z_hi().max(written_max));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d24s8_pack_unpack_preserves_both_channels_independently() {
        let mut buf = [0u8; 64 * 4];
        let att = ActiveAttachment {
            ptr: buf.as_mut_ptr(),
            width: 8,
            height: 8,
            row_stride: 32,
            bpp: 4,
            format: sys::VK_FORMAT_D24_UNORM_S8_UINT,
            ..ActiveAttachment::default()
        };
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 8,
            max_y: 8,
        };
        clear_depth_stencil_attachment(&att, area, true, 0.75, true, 0xA5);

        let (d0, s0) = unsafe { read_depth_stencil(&att, 3, 4) };
        assert!((d0 - 0.75).abs() < 1e-6);
        assert_eq!(s0, 0xA5);

        // Update depth ONLY; stencil must remain 0xA5.
        unsafe { write_depth_stencil(&att, 3, 4, true, 0.25, false, 0x00) };
        let (d1, s1) = unsafe { read_depth_stencil(&att, 3, 4) };
        assert!((d1 - 0.25).abs() < 1e-6);
        assert_eq!(s1, 0xA5);

        // Verify boundary depth values 0.0 and 1.0 never wrap around!
        assert_eq!(quantize_d24(0.0), 0);
        assert_eq!(quantize_d24(1.0), 0x00FF_FFFF);
        assert_eq!(quantize_d16(0.0), 0);
        assert_eq!(quantize_d16(1.0), 0xFFFF);

        // Update stencil ONLY; depth must remain 0.25.
        unsafe { write_depth_stencil(&att, 3, 4, false, 0.99, true, 0x3C) };
        let (d2, s2) = unsafe { read_depth_stencil(&att, 3, 4) };
        assert!((d2 - 0.25).abs() < 1e-6);
        assert_eq!(s2, 0x3C);

        // Clear to 1.0 and read back exact 1.0!
        clear_depth_stencil_attachment(&att, area, true, 1.0, true, 0x00);
        let (d3, s3) = unsafe { read_depth_stencil(&att, 0, 0) };
        assert!((d3 - 1.0).abs() < 1e-6);
        assert_eq!(s3, 0);
    }

    #[test]
    fn hiz_trivial_accept_and_reject_32bit() {
        let hiz = HiZTable::new_boxed();
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 16,
            max_y: 16,
        };
        hiz.reset_area(area, 0.5, 0.5);
        let tile0 = morton_tile_idx(0, 0);

        unsafe {
            assert_eq!(
                hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS, 0.6, 0.9),
                HiZResult::TrivialReject
            );
            assert_eq!(
                hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS, 0.1, 0.4),
                HiZResult::TrivialAccept
            );
            assert_eq!(
                hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS, 0.4, 0.6),
                HiZResult::Indeterminate
            );
            hiz.update_tile(tile0, 0.2, 0.3, true);
            assert_eq!(
                hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS_OR_EQUAL, 0.35, 0.8),
                HiZResult::TrivialReject
            );
        }
    }

    #[test]
    fn s8_uint_cached_tile_1x_and_msaa4_match_generic() {
        use crate::rop::{fetch_tile_msaa4_u8, flush_tile_msaa4_u8};

        assert_eq!(
            cached_depth_tile_layout(sys::VK_FORMAT_S8_UINT, 1),
            Some((1, 1))
        );
        assert_eq!(
            cached_depth_tile_layout(sys::VK_FORMAT_S8_UINT, 4),
            Some((1, 1))
        );

        // 4× MSAA S8_UINT: run a Skia-like sequence (clear=0 -> partial-cov INCR_WRAP ->
        // full-cov INVERT -> cover NOTEQUAL 0 + pass ZERO -> fail REPLACE) and compare cached
        // `ds_wave_tile_msaa4_s8` against `ds_wave_attachment_msaa4_generic` bit-for-bit.
        let w = 8u32;
        let h = 8u32;
        let stride = 8u32;
        let s_stride = 64u64;
        let mut ref_buf = vec![0u8; 4 * 64];
        let mut cached_buf = vec![0u8; 4 * 64];
        let ref_att = ActiveAttachment {
            ptr: ref_buf.as_mut_ptr(),
            width: w,
            height: h,
            row_stride: stride,
            bpp: 1,
            format: sys::VK_FORMAT_S8_UINT,
            samples: 4,
            sample_stride: s_stride,
            ..ActiveAttachment::default()
        };
        let cached_att = ActiveAttachment {
            ptr: cached_buf.as_mut_ptr(),
            ..ref_att
        };

        let mut tile = TileMsaa4S8([0u8; 256]);
        tile.fill_s0_packed(0);
        let mut packed = u64::MAX;

        let tri = TriangleSetup::default();
        let samples = SampleLocations::default();
        let out_depth = [0.5f32; 64];

        let passes = [
            // Pass 1: Stencil fill (partial + full cov, INCR_WRAP)
            (
                StencilFaceState {
                    fail_op: sys::VK_STENCIL_OP_KEEP,
                    pass_op: sys::VK_STENCIL_OP_INCREMENT_AND_WRAP,
                    depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                    compare_op: sys::VK_COMPARE_OP_ALWAYS,
                    compare_mask: 0xFF,
                    write_mask: 0xFF,
                    reference: 0,
                },
                0xFFFF_FFFF_FFFF_FFFFu64,
                [0u8; 64],
                1u8,
            ),
            // Pass 2: Overlapping edge pass (DECR_WRAP with partial mask)
            (
                StencilFaceState {
                    fail_op: sys::VK_STENCIL_OP_KEEP,
                    pass_op: sys::VK_STENCIL_OP_DECREMENT_AND_WRAP,
                    depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                    compare_op: sys::VK_COMPARE_OP_ALWAYS,
                    compare_mask: 0xFF,
                    write_mask: 0x7F,
                    reference: 0,
                },
                0xAAAA_5555_FFFF_00FFu64,
                [0u8; 64],
                2u8,
            ),
            // Pass 3: Skia Cover pass (NOTEQUAL 0, pass ZERO, fail KEEP -> should re-pack!)
            (
                StencilFaceState {
                    fail_op: sys::VK_STENCIL_OP_KEEP,
                    pass_op: sys::VK_STENCIL_OP_ZERO,
                    depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                    compare_op: sys::VK_COMPARE_OP_NOT_EQUAL,
                    compare_mask: 0xFF,
                    write_mask: 0xFF,
                    reference: 0,
                },
                u64::MAX,
                [0u8; 64],
                3u8,
            ),
            // Pass 4: Fail-write test (EQUAL 5 -> fails on 0, fail_op REPLACE with 0x3C)
            (
                StencilFaceState {
                    fail_op: sys::VK_STENCIL_OP_REPLACE,
                    pass_op: sys::VK_STENCIL_OP_KEEP,
                    depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                    compare_op: sys::VK_COMPARE_OP_EQUAL,
                    compare_mask: 0xFF,
                    write_mask: 0xFF,
                    reference: 0x3C,
                },
                0x00FF_00FF_00FF_00FFu64,
                [0u8; 64],
                4u8,
            ),
        ];

        for (step, (face, live, _, mode)) in passes.iter().enumerate() {
            let mut cov_ref = [0u8; 64];
            for i in 0..64usize {
                cov_ref[i] = match mode {
                    1 => ((i as u8).wrapping_mul(3) & 0xF).max(if (i & 3) == 0 { 0xF } else { 0 }),
                    2 => if (i & 1) == 0 { 0x5 } else { 0xF },
                    3 => 0xF,
                    _ => if (i % 3) == 0 { 0xF } else { 0xA },
                };
            }
            let mut cov_cached = cov_ref;
            let s_ref = unsafe {
                ds_wave_attachment_msaa4_generic(
                    &ref_att,
                    0,
                    0,
                    0,
                    *live,
                    &mut cov_ref,
                    &out_depth,
                    None,
                    true,
                    &tri,
                    &samples,
                    false,
                    false,
                    false,
                    false,
                    sys::VK_COMPARE_OP_ALWAYS,
                    true,
                    face,
                )
            };
            let (s_cached, _dirty) = unsafe {
                ds_wave_tile_msaa4_s8(
                    &mut tile,
                    &mut packed,
                    0,
                    0,
                    w,
                    h,
                    true,
                    0,
                    *live,
                    &mut cov_cached,
                    None,
                    true,
                    face,
                )
            };
            assert_eq!(s_cached.surviving_mask, s_ref.surviving_mask, "step {step} mask");
            assert_eq!(cov_cached, cov_ref, "step {step} sample_cov");
            if step == 2 {
                // After Pass 3 (full-cov NOTEQUAL 0 -> ZERO), every pixel must have re-packed!
                assert_eq!(packed, u64::MAX, "step 2 should re-pack all cleared pixels");
            }
        }
        unsafe {
            flush_tile_msaa4_u8(&cached_att, 0, 0, true, packed, true, &tile);
        }
        assert_eq!(cached_buf, ref_buf, "flushed 4x MSAA S8 buffer mismatch");

        // Round-trip fetch from flushed buffer preserves exact packed/unpacked state.
        let mut tile2 = TileMsaa4S8([0xEEu8; 256]);
        unsafe {
            fetch_tile_msaa4_u8(&cached_att, 0, 0, true, packed, &mut tile2);
            let mut rt_buf = vec![0u8; 4 * 64];
            let rt_att = ActiveAttachment {
                ptr: rt_buf.as_mut_ptr(),
                ..cached_att
            };
            flush_tile_msaa4_u8(&rt_att, 0, 0, true, packed, true, &tile2);
            assert_eq!(rt_buf, ref_buf, "fetch+flush round-trip mismatch");
        }

        // 1× S8_UINT cached tile check.
        let mut s1_tile = [0u8; 64];
        let face_inc = StencilFaceState {
            fail_op: sys::VK_STENCIL_OP_KEEP,
            pass_op: sys::VK_STENCIL_OP_INCREMENT_AND_WRAP,
            depth_fail_op: sys::VK_STENCIL_OP_KEEP,
            compare_op: sys::VK_COMPARE_OP_ALWAYS,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        };
        let (sum1, dirty1) = unsafe {
            ds_wave_tile_1x(
                s1_tile.as_mut_ptr(),
                sys::VK_FORMAT_S8_UINT,
                0,
                0,
                8,
                8,
                true,
                0,
                0x0F0F_0F0F_0F0F_0F0Fu64,
                &out_depth,
                None,
                false,
                false,
                false,
                false,
                sys::VK_COMPARE_OP_ALWAYS,
                true,
                &face_inc,
            )
        };
        assert!(dirty1);
        assert_eq!(sum1.surviving_mask, 0x0F0F_0F0F_0F0F_0F0Fu64);
        assert_eq!(s1_tile[0], 1);
        assert_eq!(s1_tile[4], 0);
    }

    #[test]
    fn hiz_conservative_default_border_nan_and_s8_fast_clear_resolve() {
        // 1. Default zero-paged HiZTile must decode to conservative (-inf, +inf).
        let def = HiZTile::default();
        assert_eq!(def.z_lo(), f32::NEG_INFINITY);
        assert_eq!(def.z_hi(), f32::INFINITY);

        // 2. Partial 8x8 border tile in reset_area must stay conservative (Indeterminate),
        //    and NaN depth updates must poison tile bounds to (-inf, +inf).
        let hiz = HiZTable::new_boxed();
        hiz.reset_area(
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: 12,
                max_y: 12,
            },
            0.5,
            0.5,
        );
        let full_t = morton_tile_idx(0, 0);
        let border_t = morton_tile_idx(1, 0);
        unsafe {
            assert_eq!(
                hiz.test_tile(full_t, sys::VK_COMPARE_OP_LESS, 0.8, 0.9),
                HiZResult::TrivialReject
            );
            assert_eq!(
                hiz.test_tile(border_t, sys::VK_COMPARE_OP_LESS, 0.8, 0.9),
                HiZResult::Indeterminate,
                "partial border 8x8 tile must be conservative"
            );
            hiz.update_tile(full_t, f32::NAN, f32::NAN, false);
            assert_eq!(
                hiz.test_tile(full_t, sys::VK_COMPARE_OP_LESS, 0.8, 0.9),
                HiZResult::Indeterminate,
                "NaN depth write must poison Hi-Z to conservative"
            );
        }

        // 3. Armed fast-clear S8_UINT MSAA4 resolve must output the clear stencil (not 0).
        let mut src_buf = vec![0u8; 4 * 64];
        let mut dst_buf = vec![0u8; 64];
        let src_att = ActiveAttachment {
            ptr: src_buf.as_mut_ptr(),
            width: 8,
            height: 8,
            row_stride: 8,
            bpp: 1,
            format: sys::VK_FORMAT_S8_UINT,
            samples: 4,
            sample_stride: 64,
            ..ActiveAttachment::default()
        };
        let dst_att = ActiveAttachment {
            ptr: dst_buf.as_mut_ptr(),
            samples: 1,
            sample_stride: 0,
            ..src_att
        };
        let fc = crate::graphics::FastClearTable::new_boxed();
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 8,
            max_y: 8,
        };
        unsafe {
            assert!(fc.try_arm_depth(&src_att, area, false, 1.0, true, 0x5A));
            resolve_depth_stencil_attachment_msaa4(
                &src_att,
                &dst_att,
                area,
                sys::VK_RESOLVE_MODE_NONE,
                sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
                Some(&fc.depth),
            );
        }
        assert!(
            dst_buf.iter().all(|&b| b == 0x5A),
            "S8_UINT MSAA4 fast-clear resolve wrote wrong stencil byte: {:?}",
            &dst_buf[..8]
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_d32f_early_z_ds_tile_and_d32s8_clear_match_scalar() {
        // 1. D32S8 clear both / depth-only / stencil-only
        let mut row = vec![0u8; 17 * 8];
        let w64 = (0.75f32.to_bits() as u64) | (0xA5u64 << 32);
        unsafe { clear_d32s8_both_neon(row.as_mut_ptr(), 17, w64) };
        for i in 0..17 {
            let got = unsafe { (row.as_ptr().add(i * 8) as *const u64).read_unaligned() };
            assert_eq!(got, w64, "clear_d32s8_both_neon mismatch at {i}");
        }
        let new_d = 0.25f32.to_bits();
        unsafe { clear_d32s8_depth_neon(row.as_mut_ptr(), 17, new_d) };
        for i in 0..17 {
            let d = unsafe { (row.as_ptr().add(i * 8) as *const u32).read_unaligned() };
            assert_eq!(d, new_d);
            assert_eq!(row[i * 8 + 4], 0xA5);
        }
        unsafe { clear_d32s8_stencil_neon(row.as_mut_ptr(), 17, 0x3C) };
        for i in 0..17 {
            let d = unsafe { (row.as_ptr().add(i * 8) as *const u32).read_unaligned() };
            assert_eq!(d, new_d);
            assert_eq!(row[i * 8 + 4], 0x3C);
        }

        // 2. ds_tile_d32f_full_neon across all 8 Vulkan compare ops + NaN poisoning
        let mut dst_init = [0.0f32; 64];
        let mut src_z = [0.0f32; 64];
        for i in 0..64 {
            dst_init[i] = (i as f32) * 0.015;
            src_z[i] = ((63 - i) as f32) * 0.015;
        }
        src_z[10] = dst_init[10]; // exact tie
        for cmp in [
            sys::VK_COMPARE_OP_NEVER,
            sys::VK_COMPARE_OP_LESS,
            sys::VK_COMPARE_OP_EQUAL,
            sys::VK_COMPARE_OP_LESS_OR_EQUAL,
            sys::VK_COMPARE_OP_GREATER,
            sys::VK_COMPARE_OP_NOT_EQUAL,
            sys::VK_COMPARE_OP_GREATER_OR_EQUAL,
            sys::VK_COMPARE_OP_ALWAYS,
        ] {
            let mut z_neon = dst_init;
            let (sum, modified) =
                unsafe { ds_tile_d32f_neon(&mut z_neon, &src_z, u64::MAX, false, true, cmp) };
            let mut exp_mask = 0u64;
            let mut z_ref = dst_init;
            let mut exp_min = f32::INFINITY;
            let mut exp_max = f32::NEG_INFINITY;
            for i in 0..64 {
                if depth_compare(cmp, src_z[i], dst_init[i]) {
                    exp_mask |= 1u64 << i;
                    z_ref[i] = src_z[i];
                    exp_min = exp_min.min(src_z[i]);
                    exp_max = exp_max.max(src_z[i]);
                }
            }
            assert_eq!(sum.surviving_mask, exp_mask, "cmp={cmp} mask mismatch");
            assert_eq!(modified, exp_mask != 0, "cmp={cmp} modified mismatch");
            assert_eq!(z_neon, z_ref, "cmp={cmp} tile contents mismatch");
            if exp_mask != 0 {
                assert_eq!(sum.written_z_min, exp_min);
                assert_eq!(sum.written_z_max, exp_max);
            }
        }
    }

    #[test]
    fn simd_s8_d24s8_d32s8_and_d32f_partial_mask_match_scalar() {
        let cmp_ops = [
            sys::VK_COMPARE_OP_NEVER,
            sys::VK_COMPARE_OP_LESS,
            sys::VK_COMPARE_OP_EQUAL,
            sys::VK_COMPARE_OP_LESS_OR_EQUAL,
            sys::VK_COMPARE_OP_GREATER,
            sys::VK_COMPARE_OP_NOT_EQUAL,
            sys::VK_COMPARE_OP_GREATER_OR_EQUAL,
            sys::VK_COMPARE_OP_ALWAYS,
        ];
        let stencil_ops = [
            sys::VK_STENCIL_OP_KEEP,
            sys::VK_STENCIL_OP_ZERO,
            sys::VK_STENCIL_OP_REPLACE,
            sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP,
            sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP,
            sys::VK_STENCIL_OP_INVERT,
            sys::VK_STENCIL_OP_INCREMENT_AND_WRAP,
            sys::VK_STENCIL_OP_DECREMENT_AND_WRAP,
        ];
        let live_masks = [
            0u64,
            u64::MAX,
            1u64 << 63,
            0x0000_FFFF_0000_FFFF,
            0xA5A5_00FF_1234_5678,
        ];
        let init_s: [u8; 64] = core::array::from_fn(|i| match i {
            0 => 0,
            1 => 1,
            2 => 127,
            3 => 128,
            4 => 254,
            5 => 255,
            _ => ((i * 37 + 13) & 0xFF) as u8,
        });
        let dummy_depth = [0.5f32; 64];

        // 1. Exhaustive S8_UINT, D24_UNORM_S8_UINT (!depth_test), and D32_SFLOAT_S8_UINT (!depth_test)
        for &cmp_op in &cmp_ops {
            for &fail_op in &stencil_ops {
                for &pass_op in &stencil_ops {
                    for &(reference, cmp_mask, wr_mask) in &[
                        (0x80u32, 0xFFu32, 0xFFu32),
                        (0x01, 0xFF, 0x00), // read-only clip test
                        (0x5A, 0x0F, 0xF0), // partial compare & write masks
                    ] {
                        let face = StencilFaceState {
                            fail_op,
                            pass_op,
                            depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                            compare_op: cmp_op,
                            compare_mask: cmp_mask,
                            write_mask: wr_mask,
                            reference,
                        };
                        for &live_mask in &live_masks {
                            // Scalar oracle
                            let mut ref_s = init_s;
                            let mut exp_surv = 0u64;
                            let mut exp_dirty = false;
                            let r_u8 = (reference & 0xFF) as u8;
                            let cm_u8 = (cmp_mask & 0xFF) as u8;
                            let wm_u8 = (wr_mask & 0xFF) as u8;
                            for lane in 0..64usize {
                                if ((live_mask >> lane) & 1) == 0 {
                                    continue;
                                }
                                let dst = ref_s[lane];
                                let op = if stencil_compare(cmp_op, r_u8, dst, cm_u8) {
                                    exp_surv |= 1u64 << lane;
                                    pass_op
                                } else {
                                    fail_op
                                };
                                let next = mask_stencil_write(dst, apply_stencil_op(op, dst, r_u8), wm_u8);
                                if next != dst {
                                    ref_s[lane] = next;
                                    exp_dirty = true;
                                }
                            }

                            // S8_UINT via ds_wave_tile_1x
                            let mut s8_tile = init_s;
                            let (sum, dirty) = unsafe {
                                ds_wave_tile_1x(
                                    s8_tile.as_mut_ptr(),
                                    sys::VK_FORMAT_S8_UINT,
                                    0,
                                    0,
                                    64,
                                    64,
                                    true,
                                    0,
                                    live_mask,
                                    &dummy_depth,
                                    None,
                                    false,
                                    false,
                                    false,
                                    false,
                                    sys::VK_COMPARE_OP_ALWAYS,
                                    true,
                                    &face,
                                )
                            };
                            assert_eq!(sum.surviving_mask, exp_surv, "S8 surv mismatch cmp={cmp_op} f={fail_op} p={pass_op}");
                            assert_eq!(dirty, exp_dirty, "S8 dirty mismatch cmp={cmp_op} f={fail_op} p={pass_op}");
                            assert_eq!(s8_tile, ref_s, "S8 bytes mismatch cmp={cmp_op} f={fail_op} p={pass_op}");

                            // D24_UNORM_S8_UINT stencil-only (depth bits must stay untouched)
                            let mut d24s8 = TileU32(core::array::from_fn(|i| {
                                ((init_s[i] as u32) << 24) | (0x0012_3400 + i as u32)
                            }));
                            let (sum24, dirty24) = unsafe {
                                ds_wave_tile_32(
                                    &mut d24s8,
                                    sys::VK_FORMAT_D24_UNORM_S8_UINT,
                                    0,
                                    0,
                                    64,
                                    64,
                                    true,
                                    0,
                                    live_mask,
                                    &dummy_depth,
                                    None,
                                    false,
                                    false,
                                    false,
                                    false,
                                    sys::VK_COMPARE_OP_ALWAYS,
                                    true,
                                    &face,
                                )
                            };
                            assert_eq!(sum24.surviving_mask, exp_surv);
                            assert_eq!(dirty24, exp_dirty);
                            for i in 0..64 {
                                assert_eq!((d24s8.0[i] >> 24) as u8, ref_s[i]);
                                assert_eq!(d24s8.0[i] & 0x00FF_FFFF, 0x0012_3400 + i as u32);
                            }

                            // D32_SFLOAT_S8_UINT stencil-only (depth bytes must stay untouched)
                            let mut d32s8 = [0u8; 64 * 8];
                            for i in 0..64 {
                                let z_bits = (0.25f32 + i as f32 * 0.01).to_bits().to_le_bytes();
                                d32s8[i * 8..i * 8 + 4].copy_from_slice(&z_bits);
                                d32s8[i * 8 + 4] = init_s[i];
                            }
                            let (sum32, dirty32) = unsafe {
                                ds_wave_tile_1x(
                                    d32s8.as_mut_ptr(),
                                    sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
                                    0,
                                    0,
                                    64,
                                    64,
                                    true,
                                    0,
                                    live_mask,
                                    &dummy_depth,
                                    None,
                                    false,
                                    false,
                                    false,
                                    false,
                                    sys::VK_COMPARE_OP_ALWAYS,
                                    true,
                                    &face,
                                )
                            };
                            assert_eq!(sum32.surviving_mask, exp_surv);
                            assert_eq!(dirty32, exp_dirty);
                            for i in 0..64 {
                                assert_eq!(d32s8[i * 8 + 4], ref_s[i]);
                                let z_bits = (0.25f32 + i as f32 * 0.01).to_bits().to_le_bytes();
                                assert_eq!(&d32s8[i * 8..i * 8 + 4], &z_bits);
                            }
                        }
                    }
                }
            }
        }

        // 2. D32_SFLOAT partial live_mask across all 8 compare ops × write_depth × early_z
        let mut dst_z = [0.0f32; 64];
        let mut src_z = [0.0f32; 64];
        for i in 0..64 {
            dst_z[i] = (i as f32) * 0.015;
            src_z[i] = ((63 - i) as f32) * 0.015;
        }
        src_z[10] = dst_z[10];
        let default_face = StencilFaceState::default();
        for &cmp in &cmp_ops {
            for write_depth in [false, true] {
                for early_z in [false, true] {
                    for &live_mask in &live_masks {
                        let mut tile = TileU32(core::array::from_fn(|i| dst_z[i].to_bits()));
                        let (sum, dirty) = unsafe {
                            ds_wave_tile_32(
                                &mut tile,
                                sys::VK_FORMAT_D32_SFLOAT,
                                0,
                                0,
                                64,
                                64,
                                true,
                                0,
                                live_mask,
                                &src_z,
                                None,
                                early_z,
                                false,
                                true,
                                write_depth,
                                cmp,
                                false,
                                &default_face,
                            )
                        };
                        let mut exp_surv = 0u64;
                        let mut exp_z = dst_z;
                        let mut exp_min = f32::INFINITY;
                        let mut exp_max = f32::NEG_INFINITY;
                        let mut exp_cnt = 0u32;
                        for i in 0..64 {
                            if ((live_mask >> i) & 1) == 0 {
                                continue;
                            }
                            let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                                false
                            } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                                true
                            } else {
                                depth_compare(cmp, src_z[i], dst_z[i])
                            };
                            if pass {
                                exp_surv |= 1u64 << i;
                                if write_depth {
                                    exp_z[i] = src_z[i];
                                    exp_min = exp_min.min(src_z[i]);
                                    exp_max = exp_max.max(src_z[i]);
                                    exp_cnt += 1;
                                }
                            }
                        }
                        assert_eq!(sum.surviving_mask, exp_surv, "D32F surv cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}");
                        assert_eq!(dirty, exp_cnt > 0);
                        assert_eq!(sum.written_depth_count, exp_cnt);
                        for i in 0..64 {
                            assert_eq!(tile.0[i], exp_z[i].to_bits());
                        }
                        if exp_cnt > 0 {
                            assert_eq!(sum.written_z_min, exp_min);
                            assert_eq!(sum.written_z_max, exp_max);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_d16_and_d24_depth_and_early_z_match_scalar() {
        let cmp_ops = [
            sys::VK_COMPARE_OP_NEVER,
            sys::VK_COMPARE_OP_LESS,
            sys::VK_COMPARE_OP_EQUAL,
            sys::VK_COMPARE_OP_LESS_OR_EQUAL,
            sys::VK_COMPARE_OP_GREATER,
            sys::VK_COMPARE_OP_NOT_EQUAL,
            sys::VK_COMPARE_OP_GREATER_OR_EQUAL,
            sys::VK_COMPARE_OP_ALWAYS,
        ];
        let live_masks = [
            0u64,
            u64::MAX,
            1u64 << 63,
            0x0000_FFFF_0000_FFFF,
            0xA5A5_00FF_1234_5678,
        ];
        let default_face = StencilFaceState::default();

        // Use exact representable D16/D24 fractions + boundary values (-0.1, 0.0, 1.0, 1.5, NaN)
        // so round-to-nearest-even matches scalar quantize bit-for-bit.
        let mut src_z = [0.0f32; 64];
        let mut init_d16 = [0u16; 64];
        let mut init_d24s8 = [0u32; 64];
        for i in 0..64usize {
            let k16 = ((i * 997) % 65536) as u16;
            init_d16[i] = k16;
            let k24 = ((i * 250_007) % 0x0100_0000) as u32;
            let st = ((i * 17 + 5) & 0xFF) as u32;
            init_d24s8[i] = (st << 24) | k24;
            src_z[i] = match i {
                0 => 0.0,
                1 => 1.0,
                2 => -0.25,
                3 => 1.5,
                4 => f32::NAN,
                5 => (k16 as f32) * D16_INV, // exact tie for D16
                6 => (k24 as f32) * D24_INV, // exact tie for D24
                _ => (((63 - i) * 1000) as f32) * D16_INV,
            };
        }

        // 1. D16_UNORM ds_wave_tile_1x
        for &cmp in &cmp_ops {
            for write_depth in [false, true] {
                for early_z in [false, true] {
                    for &live_mask in &live_masks {
                        let mut tile = init_d16;
                        let (sum, dirty) = unsafe {
                            ds_wave_tile_1x(
                                tile.as_mut_ptr() as *mut u8,
                                sys::VK_FORMAT_D16_UNORM,
                                0,
                                0,
                                64,
                                64,
                                true,
                                0,
                                live_mask,
                                &src_z,
                                None,
                                early_z,
                                false,
                                true,
                                write_depth,
                                cmp,
                                false,
                                &default_face,
                            )
                        };
                        let mut exp_surv = 0u64;
                        let mut exp_tile = init_d16;
                        let mut exp_min = u16::MAX;
                        let mut exp_max = 0u16;
                        let mut exp_cnt = 0u32;
                        for i in 0..64 {
                            if ((live_mask >> i) & 1) == 0 {
                                continue;
                            }
                            let sq = if src_z[i].is_nan() { 0 } else { quantize_d16(src_z[i]) };
                            let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                                false
                            } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                                true
                            } else {
                                depth_compare(cmp, (sq as f32) * D16_INV, (init_d16[i] as f32) * D16_INV)
                            };
                            if pass {
                                exp_surv |= 1u64 << i;
                                if write_depth {
                                    exp_tile[i] = sq;
                                    exp_min = exp_min.min(sq);
                                    exp_max = exp_max.max(sq);
                                    exp_cnt += 1;
                                }
                            }
                        }
                        assert_eq!(sum.surviving_mask, exp_surv, "D16 surv cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}");
                        assert_eq!(dirty, exp_cnt > 0);
                        assert_eq!(sum.written_depth_count, exp_cnt);
                        assert_eq!(tile, exp_tile, "D16 tile cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}");
                        if exp_cnt > 0 {
                            assert_eq!(sum.written_z_min, (exp_min as f32) * D16_INV);
                            assert_eq!(sum.written_z_max, (exp_max as f32) * D16_INV);
                        }
                    }
                }
            }
        }

        // 2. D24_UNORM_S8_UINT & X8_D24_UNORM_PACK32 ds_wave_tile_32 (stencil byte preserved!)
        for fmt in [sys::VK_FORMAT_D24_UNORM_S8_UINT, sys::VK_FORMAT_X8_D24_UNORM_PACK32] {
            for &cmp in &cmp_ops {
                for write_depth in [false, true] {
                    for early_z in [false, true] {
                        for &live_mask in &live_masks {
                            let mut tile = TileU32(init_d24s8);
                            let (sum, dirty) = unsafe {
                                ds_wave_tile_32(
                                    &mut tile,
                                    fmt,
                                    0,
                                    0,
                                    64,
                                    64,
                                    true,
                                    0,
                                    live_mask,
                                    &src_z,
                                    None,
                                    early_z,
                                    false,
                                    true,
                                    write_depth,
                                    cmp,
                                    false,
                                    &default_face,
                                )
                            };
                            let mut exp_surv = 0u64;
                            let mut exp_tile = init_d24s8;
                            let mut exp_min = u32::MAX;
                            let mut exp_max = 0u32;
                            let mut exp_cnt = 0u32;
                            for i in 0..64 {
                                if ((live_mask >> i) & 1) == 0 {
                                    continue;
                                }
                                let sq = if src_z[i].is_nan() {
                                    0
                                } else {
                                    ((src_z[i].clamp(0.0, 1.0) * D24_MAX).round_ties_even() as u32)
                                        .min(0x00FF_FFFF)
                                };
                                let dq = init_d24s8[i] & 0x00FF_FFFF;
                                let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                                    false
                                } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                                    true
                                } else {
                                    depth_compare(cmp, (sq as f32) * D24_INV, (dq as f32) * D24_INV)
                                };
                                if pass {
                                    exp_surv |= 1u64 << i;
                                    if write_depth {
                                        exp_tile[i] = if fmt == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                                            (init_d24s8[i] & 0xFF00_0000) | sq
                                        } else {
                                            sq
                                        };
                                        exp_min = exp_min.min(sq);
                                        exp_max = exp_max.max(sq);
                                        exp_cnt += 1;
                                    }
                                }
                            }
                            assert_eq!(sum.surviving_mask, exp_surv, "D24 surv fmt={fmt} cmp={cmp} wd={write_depth} ez={early_z}");
                            assert_eq!(dirty, exp_cnt > 0);
                            assert_eq!(sum.written_depth_count, exp_cnt);
                            assert_eq!(tile.0, exp_tile, "D24 tile fmt={fmt} cmp={cmp} wd={write_depth} ez={early_z}");
                            if exp_cnt > 0 {
                                assert_eq!(sum.written_z_min, (exp_min as f32) * D24_INV);
                                assert_eq!(sum.written_z_max, (exp_max as f32) * D24_INV);
                            }
                        }
                    }
                }
            }
        }

        // 3. early_z_tile_1x (D16) & early_z_tile_32 (D24S8) vs scalar TriangleSetup::eval_depth_at
        let mut v0 = vrooom_rast::ClipVertex::default();
        v0.pos = [-1.0, -1.0, 0.2, 1.0];
        let mut v1 = vrooom_rast::ClipVertex::default();
        v1.pos = [1.0, -1.0, 0.8, 1.0];
        let mut v2 = vrooom_rast::ClipVertex::default();
        v2.pos = [-1.0, 1.0, 0.5, 1.0];
        let vp = vrooom_rast::Viewport::new(64, 64);
        let mut tri = TriangleSetup::default();
        assert!(tri.build(
            &v0,
            &v1,
            &v2,
            &vp,
            vp.pixel_rect(),
            vrooom_rast::CullMode::None,
            vrooom_rast::FrontFace::CounterClockwise,
            0,
        ));
        let tile_d24 = TileU32(init_d24s8);
        for &cmp in &cmp_ops {
            for &live_mask in &live_masks {
                let got_d16 = unsafe {
                    early_z_tile_1x(
                        init_d16.as_ptr() as *const u8,
                        sys::VK_FORMAT_D16_UNORM,
                        cmp,
                        &tri,
                        0,
                        0,
                        64,
                        64,
                        true,
                        0,
                        live_mask,
                    )
                };
                let got_d24 = unsafe {
                    early_z_tile_32(
                        &tile_d24,
                        sys::VK_FORMAT_D24_UNORM_S8_UINT,
                        cmp,
                        &tri,
                        0,
                        0,
                        64,
                        64,
                        true,
                        0,
                        live_mask,
                    )
                };
                let mut exp_d16 = 0u64;
                let mut exp_d24 = 0u64;
                for lane in 0..64usize {
                    if ((live_mask >> lane) & 1) == 0 {
                        continue;
                    }
                    let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                    let px = (qx as i32) + ((lane & 1) as i32);
                    let py = (qy as i32) + (((lane >> 1) & 1) as i32);
                    let z = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5).clamp(0.0, 1.0);
                    let q16 = (z * D16_MAX).round_ties_even() as u16;
                    if depth_compare(cmp, (q16 as f32) * D16_INV, (init_d16[lane] as f32) * D16_INV) {
                        exp_d16 |= 1u64 << lane;
                    }
                    let q24 = ((z * D24_MAX).round_ties_even() as u32).min(0x00FF_FFFF);
                    if depth_compare(cmp, (q24 as f32) * D24_INV, ((init_d24s8[lane] & 0x00FF_FFFF) as f32) * D24_INV) {
                        exp_d24 |= 1u64 << lane;
                    }
                }
                assert_eq!(got_d16, exp_d16, "early_z D16 cmp={cmp} mask={live_mask:#x}");
                assert_eq!(got_d24, exp_d24, "early_z D24 cmp={cmp} mask={live_mask:#x}");
            }
        }
    }
}
