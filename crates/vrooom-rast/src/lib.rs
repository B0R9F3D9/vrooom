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

//! Software clipping, pull-model `TriangleSetup` (`P0/P10/P20`), fixed-size
//! `TriangleSetupPool`, 8×8 tile binning, and Z-order 2×2 quad rasterization.

use core::cell::UnsafeCell;
#[cfg(target_arch = "x86_64")]
use core::sync::atomic::AtomicU8;
use core::sync::atomic::{AtomicU32, Ordering};
use vrooom_sched::MagazineIndexPool;

pub const TILE_SIZE: i32 = 8;
pub const TILE_SHIFT: u32 = 3;
pub const QUADS_PER_TILE: usize = 16;

/// Maximum user varying `vec4` locations supported between VS and FS (32 × 4 = 128 scalars).
pub const MAX_VARYING_LOCATIONS: usize = 32;
pub const MAX_USER_VARYING_SCALARS: usize = MAX_VARYING_LOCATIONS * 4;
pub const MAX_CLIP_DISTANCES: usize = 8;
pub const MAX_CULL_DISTANCES: usize = 8;
/// Varying scalar base slots reserved for perspective-correct fragment reads of
/// `gl_ClipDistance[0..8]` and `gl_CullDistance[0..8]`.
pub const CLIP_DIST_VARYING_BASE: usize = MAX_USER_VARYING_SCALARS;
pub const CULL_DIST_VARYING_BASE: usize = CLIP_DIST_VARYING_BASE + MAX_CLIP_DISTANCES;
pub const MAX_VARYING_SCALARS: usize =
    MAX_USER_VARYING_SCALARS + MAX_CLIP_DISTANCES + MAX_CULL_DISTANCES;

/// 2D Morton (Z-order) offsets `(px, py)` for the 16 2×2 quads inside an 8×8 tile.
/// Each entry gives the top-left pixel offset `(0|2|4|6, 0|2|4|6)` of the quad.
pub const Z_ORDER_QUAD_OFFSETS: [(u8, u8); QUADS_PER_TILE] = [
    (0, 0), (2, 0), (0, 2), (2, 2),
    (4, 0), (6, 0), (4, 2), (6, 2),
    (0, 4), (2, 4), (0, 6), (2, 6),
    (4, 4), (6, 4), (4, 6), (6, 6),
];

/// Integer pixel-space rectangle `[min_x, max_x) × [min_y, max_y)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PixelRect {
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
}

impl PixelRect {
    pub fn intersect(self, other: Self) -> Self {
        let min_x = self.min_x.max(other.min_x);
        let min_y = self.min_y.max(other.min_y);
        let max_x = self.max_x.min(other.max_x);
        let max_y = self.max_y.min(other.max_y);
        if min_x >= max_x || min_y >= max_y {
            Self::default()
        } else {
            Self {
                min_x,
                min_y,
                max_x,
                max_y,
            }
        }
    }

    pub fn is_empty(self) -> bool {
        self.min_x >= self.max_x || self.min_y >= self.max_y
    }

    #[inline]
    pub fn contains_pixel(self, x: i32, y: i32) -> bool {
        x >= self.min_x && x < self.max_x && y >= self.min_y && y < self.max_y
    }

    /// Inclusive-exclusive 8×8 tile range `(tx0, ty0, tx1, ty1)` overlapping this pixel rectangle.
    pub fn tile_bounds(self) -> (i32, i32, i32, i32) {
        if self.is_empty() {
            return (0, 0, 0, 0);
        }
        let tx0 = self.min_x >> TILE_SHIFT;
        let ty0 = self.min_y >> TILE_SHIFT;
        let tx1 = (self.max_x + TILE_SIZE - 1) >> TILE_SHIFT;
        let ty1 = (self.max_y + TILE_SIZE - 1) >> TILE_SHIFT;
        (tx0, ty0, tx1, ty1)
    }
}

/// Vulkan viewport parameters.
#[derive(Copy, Clone, Debug)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
    /// `VK_EXT_depth_clip_control`: when true, clip-space Z is `[-w, w]` and NDC Z `[-1, 1]`
    /// maps to `[min_depth, max_depth]` via `min_depth + (ndc_z * 0.5 + 0.5) * (max_depth - min_depth)`.
    pub negative_one_to_one: bool,
}

impl Viewport {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        }
    }

    /// Returns `(z_bias, z_scale)` such that `z_window = z_bias + ndc_z * z_scale`.
    #[inline(always)]
    pub fn ndc_z_bias_scale(&self) -> (f32, f32) {
        let d_span = self.max_depth - self.min_depth;
        if self.negative_one_to_one {
            (self.min_depth + 0.5 * d_span, 0.5 * d_span)
        } else {
            (self.min_depth, d_span)
        }
    }

    pub fn pixel_rect(&self) -> PixelRect {
        let x0 = self.x.min(self.x + self.width).floor() as i32;
        let y0 = self.y.min(self.y + self.height).floor() as i32;
        let x1 = self.x.max(self.x + self.width).ceil() as i32;
        let y1 = self.y.max(self.y + self.height).ceil() as i32;
        PixelRect {
            min_x: x0.max(0),
            min_y: y0.max(0),
            max_x: x1.max(0),
            max_y: y1.max(0),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CullMode {
    None,
    Front,
    Back,
    FrontAndBack,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FrontFace {
    CounterClockwise,
    Clockwise,
}

/// 24.8 fixed-point screen vertex for watertight top-left rasterization with 8-bit subpixel
/// precision (`subPixelPrecisionBits = 8`, required by Android & `VK_EXT_sample_locations`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Fixed24_8(pub i32);

/// Backwards-compatible alias for `Fixed24_8`.
pub type Fixed28_4 = Fixed24_8;

impl Fixed24_8 {
    pub const SUBPIXEL_BITS: i32 = 8;
    pub const SUBPIXEL_SCALE: i32 = 1 << Self::SUBPIXEL_BITS;
    pub const HALF_PIXEL: i32 = 1 << (Self::SUBPIXEL_BITS - 1);

    #[inline(always)]
    pub fn from_f32(v: f32) -> Self {
        // Clamp using max/min so NaN becomes finite (matching AVX2 vmaxps/vminps).
        let clamped = v.max(-8_000_000.0).min(8_000_000.0);
        let scaled = clamped * (Self::SUBPIXEL_SCALE as f32);
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::{_mm_cvtss_si32, _mm_set_ss};
            // Vulkan §27.3 permits round-to-nearest-even (matches HW GPUs, Lavapipe `lrintf`,
            // and AVX2 `_mm256_cvtps_epi32` bit-for-bit, with zero `roundf` libcall).
            Self(_mm_cvtss_si32(_mm_set_ss(scaled)))
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::{vcvtnq_s32_f32, vdupq_n_f32, vgetq_lane_s32};
            // Single-instruction ARMv8.0-A `fcvtns` round-to-nearest-even (exact match with
            // NEON `pretransform_wave_soa_neon` and AVX2 `_mm256_cvtps_epi32`, zero libcall).
            Self(vgetq_lane_s32::<0>(vcvtnq_s32_f32(vdupq_n_f32(scaled))))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self(scaled.round_ties_even() as i32)
        }
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        (self.0 as f32) * (1.0 / (Self::SUBPIXEL_SCALE as f32))
    }
}

/// Programmable 8-bit subpixel sample locations for 1× or 4× MSAA (`VK_EXT_sample_locations`).
///
/// Sample coordinates lie in `[0, 255]` Q8 fixed-point (`offsets_q8`), corresponding to
/// `[0.0, 255.0 / 256.0]` in pixel-local space (`offsets_f32`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SampleLocations {
    /// Active sample count (`1` or `4`).
    pub count: u8,
    /// Per-sample `(x, y)` subpixel offsets in `[0, 255]` (Q8).
    pub offsets_q8: [(i32, i32); 4],
    /// Exact `f32` offsets `(q8_x / 256.0, q8_y / 256.0)`.
    pub offsets_f32: [(f32, f32); 4],
}

impl Default for SampleLocations {
    #[inline]
    fn default() -> Self {
        Self::SINGLE_CENTER
    }
}

impl SampleLocations {
    /// Standard 1× pixel-center sample location `(0.5, 0.5)` = Q8 `(128, 128)`.
    pub const SINGLE_CENTER: Self = Self {
        count: 1,
        offsets_q8: [(128, 128); 4],
        offsets_f32: [(0.5, 0.5); 4],
    };

    /// Vulkan §27.4 standard 4× MSAA sample locations:
    /// `s0 = (0.375, 0.125)`, `s1 = (0.875, 0.375)`, `s2 = (0.125, 0.625)`, `s3 = (0.625, 0.875)`.
    pub const STANDARD_4X: Self = Self {
        count: 4,
        offsets_q8: [(96, 32), (224, 96), (32, 160), (160, 224)],
        offsets_f32: [
            (0.375, 0.125),
            (0.875, 0.375),
            (0.125, 0.625),
            (0.625, 0.875),
        ],
    };

    /// Build `SampleLocations` from Vulkan float coordinates, quantized to 8-bit subpixel grid.
    pub fn from_f32(count: u8, coords: &[(f32, f32)]) -> Self {
        let n = if count >= 4 { 4usize } else { 1usize };
        let mut out = if n == 4 {
            Self::STANDARD_4X
        } else {
            Self::SINGLE_CENTER
        };
        let copy_n = coords.len().min(n);
        for i in 0..copy_n {
            let (fx, fy) = coords[i];
            let qx = if fx.is_finite() {
                (fx * 256.0).round() as i32
            } else {
                128
            }
            .clamp(0, 255);
            let qy = if fy.is_finite() {
                (fy * 256.0).round() as i32
            } else {
                128
            }
            .clamp(0, 255);
            out.offsets_q8[i] = (qx, qy);
            out.offsets_f32[i] = (qx as f32 * (1.0 / 256.0), qy as f32 * (1.0 / 256.0));
        }
        if n == 1 {
            out.offsets_q8 = [out.offsets_q8[0]; 4];
            out.offsets_f32 = [out.offsets_f32[0]; 4];
        }
        out
    }

    /// Returns a valid Vulkan §27.5.1 centroid offset `(dx, dy)` relative to pixel origin `(0, 0)`
    /// for a pixel with 4-bit coverage mask `cov_mask`:
    /// - average of all 4 sample positions when all 4 samples are covered (`cov_mask == 0xF`;
    ///   equals `(0.5, 0.5)` for `STANDARD_4X` and stays inside the triangle for skewed custom locations),
    /// - `(0.5, 0.5)` when uncovered (`0`),
    /// - the first covered sample's `(sx, sy)` when partially covered (guaranteed inside primitive!).
    #[inline(always)]
    pub fn centroid_offset_f32(&self, cov_mask: u8) -> (f32, f32) {
        let m = cov_mask & 0xF;
        if m == 0 {
            (0.5, 0.5)
        } else if m == 0xF {
            let x = 0.25
                * (self.offsets_f32[0].0
                    + self.offsets_f32[1].0
                    + self.offsets_f32[2].0
                    + self.offsets_f32[3].0);
            let y = 0.25
                * (self.offsets_f32[0].1
                    + self.offsets_f32[1].1
                    + self.offsets_f32[2].1
                    + self.offsets_f32[3].1);
            (x, y)
        } else {
            self.offsets_f32[m.trailing_zeros() as usize]
        }
    }
}

/// Half-space edge equation `E(x, y) = a * x + b * y + c + bias` in 24.8 subpixel space.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct EdgeEquation {
    pub a: i64,
    pub b: i64,
    pub c: i64,
    pub bias: i64,
}

#[cold]
#[inline(never)]
fn edge_c_i128_clamp(p0: i64, p1: i64) -> i64 {
    ((p0 as i128) - (p1 as i128)).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

#[cold]
#[inline(never)]
fn det_i128_slow(dx1: i64, dy2: i64, dy1: i64, dx2: i64) -> (i8, f64) {
    let d = (dx1 as i128) * (dy2 as i128) - (dy1 as i128) * (dx2 as i128);
    let sign = if d < 0 {
        -1
    } else if d > 0 {
        1
    } else {
        0
    };
    (sign, d as f64)
}

impl EdgeEquation {
    /// Positive inside CCW triangles in Vulkan Y-down screen space.
    #[inline]
    pub fn from_points(x0: Fixed24_8, y0: Fixed24_8, x1: Fixed24_8, y1: Fixed24_8) -> Self {
        let a = (y1.0 as i64) - (y0.0 as i64);
        let b = (x0.0 as i64) - (x1.0 as i64);
        // `i32 * i32` fits in `[-2^62, 2^62]`, so only the subtraction can overflow `i64`.
        let p0 = (x1.0 as i64) * (y0.0 as i64);
        let p1 = (x0.0 as i64) * (y1.0 as i64);
        let c = match p0.checked_sub(p1) {
            Some(v) => v,
            None => edge_c_i128_clamp(p0, p1),
        };
        // Vulkan Y-down top-left fill convention:
        // left edge goes down (a > 0), top edge is horizontal going left (a == 0 && b > 0).
        let is_top_left = a > 0 || (a == 0 && b > 0);
        let bias = if is_top_left { 0 } else { -1 };
        Self { a, b, c, bias }
    }

    #[inline(always)]
    pub fn eval_pixel_origin(&self, px: i32, py: i32) -> i64 {
        let sx = (px as i64) << Fixed24_8::SUBPIXEL_BITS;
        let sy = (py as i64) << Fixed24_8::SUBPIXEL_BITS;
        self.a * sx + self.b * sy + self.c + self.bias
    }

    #[inline(always)]
    pub fn eval_subpixel(&self, px: i32, py: i32, off_x_q8: i32, off_y_q8: i32) -> i64 {
        let sx = ((px as i64) << Fixed24_8::SUBPIXEL_BITS) + (off_x_q8 as i64);
        let sy = ((py as i64) << Fixed24_8::SUBPIXEL_BITS) + (off_y_q8 as i64);
        self.a * sx + self.b * sy + self.c + self.bias
    }

    #[inline(always)]
    pub fn eval_pixel_center(&self, px: i32, py: i32) -> i64 {
        self.eval_subpixel(px, py, Fixed24_8::HALF_PIXEL, Fixed24_8::HALF_PIXEL)
    }
}

/// Evaluate 2×2 quad coverage bits (lane 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)).
#[inline]
pub fn evaluate_quad_coverage(edges: &[EdgeEquation; 3], qx: i32, qy: i32) -> u8 {
    let coords = [(qx, qy), (qx + 1, qy), (qx, qy + 1), (qx + 1, qy + 1)];
    let mut mask = 0u8;
    for (lane, (px, py)) in coords.into_iter().enumerate() {
        if edges[0].eval_pixel_center(px, py) >= 0
            && edges[1].eval_pixel_center(px, py) >= 0
            && edges[2].eval_pixel_center(px, py) >= 0
        {
            mask |= 1 << lane;
        }
    }
    mask
}

/// Evaluate 2×2 quad coverage clamped to `clip_rect` (`viewport ∩ scissor`).
#[inline]
pub fn evaluate_quad_coverage_clamped(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    qx: i32,
    qy: i32,
) -> u8 {
    let coords = [(qx, qy), (qx + 1, qy), (qx, qy + 1), (qx + 1, qy + 1)];
    let mut mask = 0u8;
    for (lane, (px, py)) in coords.into_iter().enumerate() {
        if clip_rect.contains_pixel(px, py)
            && edges[0].eval_pixel_center(px, py) >= 0
            && edges[1].eval_pixel_center(px, py) >= 0
            && edges[2].eval_pixel_center(px, py) >= 0
        {
            mask |= 1 << lane;
        }
    }
    mask
}

/// Coverage classification of a triangle against a 64×64 pixel super-tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SuperTileCover {
    /// Entire 64×64 super-tile is strictly outside at least one triangle edge (skip all 64 tiles!).
    Reject,
    /// Triangle partially overlaps this 64×64 super-tile (evaluate overlapping 8×8 sub-tiles).
    Partial,
    /// All 4 corners of the 64×64 super-tile are inside all 3 edges AND `clip_rect`
    /// (every inner 8×8 sub-tile has full coverage — skip per-tile edge eval!).
    Full,
}

/// Bit-exact 4-corner coverage classification of a triangle against a 64×64 super-tile at
/// pixel origin `(st_px_x, st_px_y)` for pixel-center `(0.5, 0.5)` sampling.
#[inline]
pub fn evaluate_supertile_64x64(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
) -> SuperTileCover {
    evaluate_supertile_64x64_generic::<false>(
        edges,
        clip_rect,
        st_px_x,
        st_px_y,
        &SampleLocations::SINGLE_CENTER,
    )
}

/// Monomorphized bit-exact `ST_PX × ST_PX` (`32` or `64`) super-tile classifier supporting both
/// `MSAA = false` (1× standard or custom sample location) and `MSAA = true` (4× locations).
#[inline]
pub fn evaluate_supertile_generic<const MSAA: bool, const ST_PX: i32>(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
    samples: &SampleLocations,
) -> SuperTileCover {
    let span = (ST_PX - 1) as i64;
    let mut all_min_ge0 = true;
    for edge in edges {
        let e_orig = edge.eval_pixel_origin(st_px_x, st_px_y);
        let dx = edge.a << Fixed24_8::SUBPIXEL_BITS;
        let dy = edge.b << Fixed24_8::SUBPIXEL_BITS;
        let (s_min, s_max) = if MSAA {
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for &(sx, sy) in &samples.offsets_q8 {
                let off = edge.a * (sx as i64) + edge.b * (sy as i64);
                lo = lo.min(off);
                hi = hi.max(off);
            }
            (lo, hi)
        } else {
            let (sx, sy) = samples.offsets_q8[0];
            let off = edge.a * (sx as i64) + edge.b * (sy as i64);
            (off, off)
        };
        if e_orig + (dx * span).max(0) + (dy * span).max(0) + s_max < 0 {
            return SuperTileCover::Reject;
        }
        if e_orig + (dx * span).min(0) + (dy * span).min(0) + s_min < 0 {
            all_min_ge0 = false;
        }
    }

    let fully_in_clip = st_px_x >= clip_rect.min_x
        && st_px_x + ST_PX <= clip_rect.max_x
        && st_px_y >= clip_rect.min_y
        && st_px_y + ST_PX <= clip_rect.max_y;

    if fully_in_clip && all_min_ge0 {
        SuperTileCover::Full
    } else {
        SuperTileCover::Partial
    }
}

/// Monomorphized bit-exact 64×64 super-tile classifier supporting both `MSAA = false`
/// (1× standard or custom sample location) and `MSAA = true` (4× standard or custom locations).
#[inline(always)]
pub fn evaluate_supertile_64x64_generic<const MSAA: bool>(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
    samples: &SampleLocations,
) -> SuperTileCover {
    evaluate_supertile_generic::<MSAA, 64>(edges, clip_rect, st_px_x, st_px_y, samples)
}

/// Conservative `ST_PX × ST_PX` (`32` or `64`) super-tile rejection test spanning all possible
/// 8-bit sample positions `[0..=255] × [0..=255]` inside every pixel.
#[inline]
pub fn evaluate_supertile_conservative<const ST_PX: i32>(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
) -> SuperTileCover {
    let span = (ST_PX - 1) as i64;
    let mut all_min_ge0 = true;
    for edge in edges {
        let e_orig = edge.eval_pixel_origin(st_px_x, st_px_y);
        let dx = edge.a << Fixed24_8::SUBPIXEL_BITS;
        let dy = edge.b << Fixed24_8::SUBPIXEL_BITS;
        let s_max = (edge.a * 255).max(0) + (edge.b * 255).max(0);
        let s_min = (edge.a * 255).min(0) + (edge.b * 255).min(0);
        if e_orig + (dx * span).max(0) + (dy * span).max(0) + s_max < 0 {
            return SuperTileCover::Reject;
        }
        if e_orig + (dx * span).min(0) + (dy * span).min(0) + s_min < 0 {
            all_min_ge0 = false;
        }
    }

    let fully_in_clip = st_px_x >= clip_rect.min_x
        && st_px_x + ST_PX <= clip_rect.max_x
        && st_px_y >= clip_rect.min_y
        && st_px_y + ST_PX <= clip_rect.max_y;

    if fully_in_clip && all_min_ge0 {
        SuperTileCover::Full
    } else {
        SuperTileCover::Partial
    }
}

/// Conservative 64×64 super-tile rejection test spanning all possible 8-bit sample positions
/// `[0..=255] × [0..=255]` inside every pixel (safe for binner regardless of dynamic sample locations).
#[inline(always)]
pub fn evaluate_supertile_64x64_conservative(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
) -> SuperTileCover {
    evaluate_supertile_conservative::<64>(edges, clip_rect, st_px_x, st_px_y)
}

/// Maps an 8-bit horizontal coverage mask for a single tile row (`bit x` for `x = 0..8`) into
/// the Morton Z-order quad positions for `y = 0` (`q = 0, 1, 4, 5`, top 2 bits of each nibble).
/// Rows `y = 1..8` shift this table by `[0, 2, 8, 10, 32, 34, 40, 42]`.
const ROW_BITS_TO_QUAD_EVEN: [u64; 256] = {
    let mut tbl = [0u64; 256];
    let mut r = 0usize;
    while r < 256 {
        let q0 = (r & 0x03) as u64;
        let q1 = ((r >> 2) & 0x03) as u64;
        let q4 = ((r >> 4) & 0x03) as u64;
        let q5 = ((r >> 6) & 0x03) as u64;
        tbl[r] = q0 | (q1 << 4) | (q4 << 16) | (q5 << 20);
        r += 1;
    }
    tbl
};

#[cfg(target_arch = "x86_64")]
static HAS_AVX2_CACHE: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cpu_has_avx2() -> bool {
    let v = HAS_AVX2_CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let has = std::is_x86_feature_detected!("avx2");
    HAS_AVX2_CACHE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
    has
}

#[inline(always)]
fn rows_to_zorder_live(rows: [u8; 8]) -> u64 {
    ROW_BITS_TO_QUAD_EVEN[rows[0] as usize]
        | (ROW_BITS_TO_QUAD_EVEN[rows[1] as usize] << 2)
        | (ROW_BITS_TO_QUAD_EVEN[rows[2] as usize] << 8)
        | (ROW_BITS_TO_QUAD_EVEN[rows[3] as usize] << 10)
        | (ROW_BITS_TO_QUAD_EVEN[rows[4] as usize] << 32)
        | (ROW_BITS_TO_QUAD_EVEN[rows[5] as usize] << 34)
        | (ROW_BITS_TO_QUAD_EVEN[rows[6] as usize] << 40)
        | (ROW_BITS_TO_QUAD_EVEN[rows[7] as usize] << 42)
}

#[inline(always)]
fn rows_to_zorder_masks(rows: [u8; 8]) -> (u64, u64) {
    let live_mask = rows_to_zorder_live(rows);
    let t = (live_mask | (live_mask >> 1)) & 0x5555_5555_5555_5555;
    let any = (t | (t >> 2)) & 0x1111_1111_1111_1111;
    (any * 0xF, live_mask)
}

/// Collapse a 64-bit Z-order pixel mask (4 bits per quad) into a 16-bit quad mask where
/// bit `q` is `1` iff all 4 pixels in quad `q` are set (`nibble == 0xF`).
#[inline(always)]
fn zorder_full_quad_mask(all_live: u64) -> u16 {
    let p2 = all_live & (all_live >> 1) & 0x5555_5555_5555_5555;
    let mut p4 = p2 & (p2 >> 2) & 0x1111_1111_1111_1111;
    let mut out = 0u16;
    while p4 != 0 {
        let bit = p4.trailing_zeros();
        p4 &= p4 - 1;
        out |= 1u16 << (bit >> 2);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_rows_8x8_avx2(
    e0: i32,
    dx0: i32,
    dy0: i32,
    e1: i32,
    dx1: i32,
    dy1: i32,
    e2: i32,
    dx2: i32,
    dy2: i32,
) -> [u8; 8] {
    use core::arch::x86_64::*;
    let ramp = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let dy0_v = _mm256_set1_epi32(dy0);
    let dy1_v = _mm256_set1_epi32(dy1);
    let dy2_v = _mm256_set1_epi32(dy2);
    let mut r0 = _mm256_add_epi32(_mm256_set1_epi32(e0), _mm256_mullo_epi32(ramp, _mm256_set1_epi32(dx0)));
    let mut r1 = _mm256_add_epi32(_mm256_set1_epi32(e1), _mm256_mullo_epi32(ramp, _mm256_set1_epi32(dx1)));
    let mut r2 = _mm256_add_epi32(_mm256_set1_epi32(e2), _mm256_mullo_epi32(ramp, _mm256_set1_epi32(dx2)));
    let mut rows = [0u8; 8];
    for row in &mut rows {
        let inside = _mm256_or_si256(_mm256_or_si256(r0, r1), r2);
        *row = (!_mm256_movemask_ps(_mm256_castsi256_ps(inside))) as u8;
        r0 = _mm256_add_epi32(r0, dy0_v);
        r1 = _mm256_add_epi32(r1, dy1_v);
        r2 = _mm256_add_epi32(r2, dy2_v);
    }
    rows
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_rows_8x8_msaa4_avx2(
    e0: i32,
    dx0: i32,
    dy0: i32,
    s0_off: [i32; 4],
    e1: i32,
    dx1: i32,
    dy1: i32,
    s1_off: [i32; 4],
    e2: i32,
    dx2: i32,
    dy2: i32,
    s2_off: [i32; 4],
) -> [[u8; 8]; 4] {
    use core::arch::x86_64::*;
    let ramp = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let dy0_v = _mm256_set1_epi32(dy0);
    let dy1_v = _mm256_set1_epi32(dy1);
    let dy2_v = _mm256_set1_epi32(dy2);
    let mut r0 = _mm256_add_epi32(_mm256_set1_epi32(e0), _mm256_mullo_epi32(ramp, _mm256_set1_epi32(dx0)));
    let mut r1 = _mm256_add_epi32(_mm256_set1_epi32(e1), _mm256_mullo_epi32(ramp, _mm256_set1_epi32(dx1)));
    let mut r2 = _mm256_add_epi32(_mm256_set1_epi32(e2), _mm256_mullo_epi32(ramp, _mm256_set1_epi32(dx2)));
    let o0 = [
        _mm256_set1_epi32(s0_off[0]),
        _mm256_set1_epi32(s0_off[1]),
        _mm256_set1_epi32(s0_off[2]),
        _mm256_set1_epi32(s0_off[3]),
    ];
    let o1 = [
        _mm256_set1_epi32(s1_off[0]),
        _mm256_set1_epi32(s1_off[1]),
        _mm256_set1_epi32(s1_off[2]),
        _mm256_set1_epi32(s1_off[3]),
    ];
    let o2 = [
        _mm256_set1_epi32(s2_off[0]),
        _mm256_set1_epi32(s2_off[1]),
        _mm256_set1_epi32(s2_off[2]),
        _mm256_set1_epi32(s2_off[3]),
    ];
    let mut rows = [[0u8; 8]; 4];
    for y in 0..8usize {
        for s in 0..4usize {
            let a0 = _mm256_add_epi32(r0, o0[s]);
            let a1 = _mm256_add_epi32(r1, o1[s]);
            let a2 = _mm256_add_epi32(r2, o2[s]);
            let inside = _mm256_or_si256(_mm256_or_si256(a0, a1), a2);
            rows[s][y] = (!_mm256_movemask_ps(_mm256_castsi256_ps(inside))) as u8;
        }
        r0 = _mm256_add_epi32(r0, dy0_v);
        r1 = _mm256_add_epi32(r1, dy1_v);
        r2 = _mm256_add_epi32(r2, dy2_v);
    }
    rows
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn eval_rows_8x8_sse2(
    e0: i32,
    dx0: i32,
    dy0: i32,
    e1: i32,
    dx1: i32,
    dy1: i32,
    e2: i32,
    dx2: i32,
    dy2: i32,
) -> [u8; 8] {
    use core::arch::x86_64::*;
    let dy0_v = _mm_set1_epi32(dy0);
    let dy1_v = _mm_set1_epi32(dy1);
    let dy2_v = _mm_set1_epi32(dy2);
    let mut r0_lo = _mm_setr_epi32(
        e0,
        e0.wrapping_add(dx0),
        e0.wrapping_add(dx0.wrapping_mul(2)),
        e0.wrapping_add(dx0.wrapping_mul(3)),
    );
    let mut r0_hi = _mm_setr_epi32(
        e0.wrapping_add(dx0.wrapping_mul(4)),
        e0.wrapping_add(dx0.wrapping_mul(5)),
        e0.wrapping_add(dx0.wrapping_mul(6)),
        e0.wrapping_add(dx0.wrapping_mul(7)),
    );
    let mut r1_lo = _mm_setr_epi32(
        e1,
        e1.wrapping_add(dx1),
        e1.wrapping_add(dx1.wrapping_mul(2)),
        e1.wrapping_add(dx1.wrapping_mul(3)),
    );
    let mut r1_hi = _mm_setr_epi32(
        e1.wrapping_add(dx1.wrapping_mul(4)),
        e1.wrapping_add(dx1.wrapping_mul(5)),
        e1.wrapping_add(dx1.wrapping_mul(6)),
        e1.wrapping_add(dx1.wrapping_mul(7)),
    );
    let mut r2_lo = _mm_setr_epi32(
        e2,
        e2.wrapping_add(dx2),
        e2.wrapping_add(dx2.wrapping_mul(2)),
        e2.wrapping_add(dx2.wrapping_mul(3)),
    );
    let mut r2_hi = _mm_setr_epi32(
        e2.wrapping_add(dx2.wrapping_mul(4)),
        e2.wrapping_add(dx2.wrapping_mul(5)),
        e2.wrapping_add(dx2.wrapping_mul(6)),
        e2.wrapping_add(dx2.wrapping_mul(7)),
    );
    let mut rows = [0u8; 8];
    for row in &mut rows {
        let lo = _mm_or_si128(_mm_or_si128(r0_lo, r1_lo), r2_lo);
        let hi = _mm_or_si128(_mm_or_si128(r0_hi, r1_hi), r2_hi);
        let m_lo = (!_mm_movemask_ps(_mm_castsi128_ps(lo))) & 0xF;
        let m_hi = (!_mm_movemask_ps(_mm_castsi128_ps(hi))) & 0xF;
        *row = (m_lo | (m_hi << 4)) as u8;
        r0_lo = _mm_add_epi32(r0_lo, dy0_v);
        r0_hi = _mm_add_epi32(r0_hi, dy0_v);
        r1_lo = _mm_add_epi32(r1_lo, dy1_v);
        r1_hi = _mm_add_epi32(r1_hi, dy1_v);
        r2_lo = _mm_add_epi32(r2_lo, dy2_v);
        r2_hi = _mm_add_epi32(r2_hi, dy2_v);
    }
    rows
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn eval_rows_8x8_neon(
    e0: i32,
    dx0: i32,
    dy0: i32,
    e1: i32,
    dx1: i32,
    dy1: i32,
    e2: i32,
    dx2: i32,
    dy2: i32,
) -> [u8; 8] {
    use core::arch::aarch64::*;
    let dy0_v = vdupq_n_s32(dy0);
    let dy1_v = vdupq_n_s32(dy1);
    let dy2_v = vdupq_n_s32(dy2);
    let bit_weights: uint32x4_t = vld1q_u32([1u32, 2, 4, 8].as_ptr());
    let mut r0_lo = vld1q_s32([e0, e0.wrapping_add(dx0), e0.wrapping_add(dx0.wrapping_mul(2)), e0.wrapping_add(dx0.wrapping_mul(3))].as_ptr());
    let mut r0_hi = vld1q_s32([e0.wrapping_add(dx0.wrapping_mul(4)), e0.wrapping_add(dx0.wrapping_mul(5)), e0.wrapping_add(dx0.wrapping_mul(6)), e0.wrapping_add(dx0.wrapping_mul(7))].as_ptr());
    let mut r1_lo = vld1q_s32([e1, e1.wrapping_add(dx1), e1.wrapping_add(dx1.wrapping_mul(2)), e1.wrapping_add(dx1.wrapping_mul(3))].as_ptr());
    let mut r1_hi = vld1q_s32([e1.wrapping_add(dx1.wrapping_mul(4)), e1.wrapping_add(dx1.wrapping_mul(5)), e1.wrapping_add(dx1.wrapping_mul(6)), e1.wrapping_add(dx1.wrapping_mul(7))].as_ptr());
    let mut r2_lo = vld1q_s32([e2, e2.wrapping_add(dx2), e2.wrapping_add(dx2.wrapping_mul(2)), e2.wrapping_add(dx2.wrapping_mul(3))].as_ptr());
    let mut r2_hi = vld1q_s32([e2.wrapping_add(dx2.wrapping_mul(4)), e2.wrapping_add(dx2.wrapping_mul(5)), e2.wrapping_add(dx2.wrapping_mul(6)), e2.wrapping_add(dx2.wrapping_mul(7))].as_ptr());
    let zero = vdupq_n_s32(0);
    let mut rows = [0u8; 8];
    for row in &mut rows {
        let lo = vorrq_s32(vorrq_s32(r0_lo, r1_lo), r2_lo);
        let hi = vorrq_s32(vorrq_s32(r0_hi, r1_hi), r2_hi);
        let m_lo = vaddvq_u32(vandq_u32(vcgeq_s32(lo, zero), bit_weights));
        let m_hi = vaddvq_u32(vandq_u32(vcgeq_s32(hi, zero), bit_weights));
        *row = (m_lo | (m_hi << 4)) as u8;
        r0_lo = vaddq_s32(r0_lo, dy0_v);
        r0_hi = vaddq_s32(r0_hi, dy0_v);
        r1_lo = vaddq_s32(r1_lo, dy1_v);
        r1_hi = vaddq_s32(r1_hi, dy1_v);
        r2_lo = vaddq_s32(r2_lo, dy2_v);
        r2_hi = vaddq_s32(r2_hi, dy2_v);
    }
    rows
}

/// Fused ARMv8.0-A NEON 4× MSAA 8×8 edge evaluator: steps the 3 base edge vectors ONCE per row
/// and adds the 4 per-sample offsets in registers (3× fewer row-step vector adds than 4 passes).
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_rows_8x8_msaa4_neon(
    e0: i32,
    dx0: i32,
    dy0: i32,
    s0_off: [i32; 4],
    e1: i32,
    dx1: i32,
    dy1: i32,
    s1_off: [i32; 4],
    e2: i32,
    dx2: i32,
    dy2: i32,
    s2_off: [i32; 4],
) -> [[u8; 8]; 4] {
    use core::arch::aarch64::*;
    let dy0_v = vdupq_n_s32(dy0);
    let dy1_v = vdupq_n_s32(dy1);
    let dy2_v = vdupq_n_s32(dy2);
    let zero = vdupq_n_s32(0);
    const BIT_W: [u32; 4] = [1, 2, 4, 8];
    let bit_weights = vld1q_u32(BIT_W.as_ptr());

    let mut r0_lo = vld1q_s32(
        [
            e0,
            e0.wrapping_add(dx0),
            e0.wrapping_add(dx0.wrapping_mul(2)),
            e0.wrapping_add(dx0.wrapping_mul(3)),
        ]
        .as_ptr(),
    );
    let mut r0_hi = vld1q_s32(
        [
            e0.wrapping_add(dx0.wrapping_mul(4)),
            e0.wrapping_add(dx0.wrapping_mul(5)),
            e0.wrapping_add(dx0.wrapping_mul(6)),
            e0.wrapping_add(dx0.wrapping_mul(7)),
        ]
        .as_ptr(),
    );
    let mut r1_lo = vld1q_s32(
        [
            e1,
            e1.wrapping_add(dx1),
            e1.wrapping_add(dx1.wrapping_mul(2)),
            e1.wrapping_add(dx1.wrapping_mul(3)),
        ]
        .as_ptr(),
    );
    let mut r1_hi = vld1q_s32(
        [
            e1.wrapping_add(dx1.wrapping_mul(4)),
            e1.wrapping_add(dx1.wrapping_mul(5)),
            e1.wrapping_add(dx1.wrapping_mul(6)),
            e1.wrapping_add(dx1.wrapping_mul(7)),
        ]
        .as_ptr(),
    );
    let mut r2_lo = vld1q_s32(
        [
            e2,
            e2.wrapping_add(dx2),
            e2.wrapping_add(dx2.wrapping_mul(2)),
            e2.wrapping_add(dx2.wrapping_mul(3)),
        ]
        .as_ptr(),
    );
    let mut r2_hi = vld1q_s32(
        [
            e2.wrapping_add(dx2.wrapping_mul(4)),
            e2.wrapping_add(dx2.wrapping_mul(5)),
            e2.wrapping_add(dx2.wrapping_mul(6)),
            e2.wrapping_add(dx2.wrapping_mul(7)),
        ]
        .as_ptr(),
    );

    let o0 = [
        vdupq_n_s32(s0_off[0]),
        vdupq_n_s32(s0_off[1]),
        vdupq_n_s32(s0_off[2]),
        vdupq_n_s32(s0_off[3]),
    ];
    let o1 = [
        vdupq_n_s32(s1_off[0]),
        vdupq_n_s32(s1_off[1]),
        vdupq_n_s32(s1_off[2]),
        vdupq_n_s32(s1_off[3]),
    ];
    let o2 = [
        vdupq_n_s32(s2_off[0]),
        vdupq_n_s32(s2_off[1]),
        vdupq_n_s32(s2_off[2]),
        vdupq_n_s32(s2_off[3]),
    ];

    let mut rows = [[0u8; 8]; 4];
    for y in 0..8 {
        for s in 0..4 {
            let lo = vorrq_s32(
                vorrq_s32(vaddq_s32(r0_lo, o0[s]), vaddq_s32(r1_lo, o1[s])),
                vaddq_s32(r2_lo, o2[s]),
            );
            let hi = vorrq_s32(
                vorrq_s32(vaddq_s32(r0_hi, o0[s]), vaddq_s32(r1_hi, o1[s])),
                vaddq_s32(r2_hi, o2[s]),
            );
            let m_lo = vaddvq_u32(vandq_u32(vcgeq_s32(lo, zero), bit_weights));
            let m_hi = vaddvq_u32(vandq_u32(vcgeq_s32(hi, zero), bit_weights));
            rows[s][y] = (m_lo | (m_hi << 4)) as u8;
        }
        r0_lo = vaddq_s32(r0_lo, dy0_v);
        r0_hi = vaddq_s32(r0_hi, dy0_v);
        r1_lo = vaddq_s32(r1_lo, dy1_v);
        r1_hi = vaddq_s32(r1_hi, dy1_v);
        r2_lo = vaddq_s32(r2_lo, dy2_v);
        r2_hi = vaddq_s32(r2_hi, dy2_v);
    }
    rows
}

#[inline(always)]
fn apply_clip_rows(rows: &mut [u8; 8], clip_rect: PixelRect, tile_px_x: i32, tile_px_y: i32) {
    let cx0 = (clip_rect.min_x - tile_px_x).clamp(0, 8) as u32;
    let cx1 = (clip_rect.max_x - tile_px_x).clamp(0, 8) as u32;
    let clip_x_mask = if cx0 < cx1 {
        (((1u16 << (cx1 - cx0)) - 1) << cx0) as u8
    } else {
        0u8
    };
    let cy0 = (clip_rect.min_y - tile_px_y).clamp(0, 8) as usize;
    let cy1 = (clip_rect.max_y - tile_px_y).clamp(0, 8) as usize;
    for (y, row) in rows.iter_mut().enumerate() {
        if y < cy0 || y >= cy1 {
            *row = 0;
        } else {
            *row &= clip_x_mask;
        }
    }
}

/// Evaluate all 16 Z-order 2×2 quads in an 8×8 tile at pixel origin `(tile_px_x, tile_px_y)`
/// for pixel-center `(0.5, 0.5)` single-sample coverage.
#[inline]
pub fn evaluate_tile_8x8(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
) -> (u64, u64) {
    evaluate_tile_8x8_subpixel(
        edges,
        clip_rect,
        tile_px_x,
        tile_px_y,
        Fixed24_8::HALF_PIXEL,
        Fixed24_8::HALF_PIXEL,
    )
}

/// Evaluate all 16 Z-order 2×2 quads in an 8×8 tile at arbitrary 8-bit subpixel offset
/// `(off_x_q8, off_y_q8)` (used by both standard 1× `(128, 128)` and `VK_EXT_sample_locations` 1×).
///
/// Uses bit-exact 4-corner trivial reject / trivial accept, trivially-inside edge clamping,
/// and SIMD 32-bit incremental edge stepping (AVX2 / SSE2 / NEON) with exact 64-bit fallback.
#[inline]
pub fn evaluate_tile_8x8_subpixel(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    off_x_q8: i32,
    off_y_q8: i32,
) -> (u64, u64) {
    let e0 = edges[0].eval_subpixel(tile_px_x, tile_px_y, off_x_q8, off_y_q8);
    let dx0 = edges[0].a << Fixed24_8::SUBPIXEL_BITS;
    let dy0 = edges[0].b << Fixed24_8::SUBPIXEL_BITS;
    let e0_max = e0 + (dx0 * 7).max(0) + (dy0 * 7).max(0);
    if e0_max < 0 {
        return (0, 0);
    }

    let e1 = edges[1].eval_subpixel(tile_px_x, tile_px_y, off_x_q8, off_y_q8);
    let dx1 = edges[1].a << Fixed24_8::SUBPIXEL_BITS;
    let dy1 = edges[1].b << Fixed24_8::SUBPIXEL_BITS;
    let e1_max = e1 + (dx1 * 7).max(0) + (dy1 * 7).max(0);
    if e1_max < 0 {
        return (0, 0);
    }

    let e2 = edges[2].eval_subpixel(tile_px_x, tile_px_y, off_x_q8, off_y_q8);
    let dx2 = edges[2].a << Fixed24_8::SUBPIXEL_BITS;
    let dy2 = edges[2].b << Fixed24_8::SUBPIXEL_BITS;
    let e2_max = e2 + (dx2 * 7).max(0) + (dy2 * 7).max(0);
    if e2_max < 0 {
        return (0, 0);
    }

    let fully_in_clip = tile_px_x >= clip_rect.min_x
        && tile_px_x + 8 <= clip_rect.max_x
        && tile_px_y >= clip_rect.min_y
        && tile_px_y + 8 <= clip_rect.max_y;

    let e0_min = e0 + (dx0 * 7).min(0) + (dy0 * 7).min(0);
    let e1_min = e1 + (dx1 * 7).min(0) + (dy1 * 7).min(0);
    let e2_min = e2 + (dx2 * 7).min(0) + (dy2 * 7).min(0);
    let all_inside_edges = e0_min >= 0 && e1_min >= 0 && e2_min >= 0;

    if all_inside_edges && fully_in_clip {
        return (u64::MAX, u64::MAX);
    }

    // Clamp trivially-inside edges (`eK_min >= 0`) to `(0, 0, 0)` so distant edges of giant
    // triangles never push the SIMD path into 64-bit fallback!
    let (se0, sdx0, sdy0, se0_min, se0_max) = if e0_min >= 0 {
        (0i64, 0i64, 0i64, 0i64, 0i64)
    } else {
        (e0, dx0, dy0, e0_min, e0_max)
    };
    let (se1, sdx1, sdy1, se1_min, se1_max) = if e1_min >= 0 {
        (0i64, 0i64, 0i64, 0i64, 0i64)
    } else {
        (e1, dx1, dy1, e1_min, e1_max)
    };
    let (se2, sdx2, sdy2, se2_min, se2_max) = if e2_min >= 0 {
        (0i64, 0i64, 0i64, 0i64, 0i64)
    } else {
        (e2, dx2, dy2, e2_min, e2_max)
    };

    const I32_LO: i64 = i32::MIN as i64;
    const I32_HI: i64 = i32::MAX as i64;
    const STEP_LIM: i64 = 268_435_455; // i32::MAX / 8 so `7 * dx` never overflows i32
    let fits_i32 = se0_min >= I32_LO
        && se0_max <= I32_HI
        && se1_min >= I32_LO
        && se1_max <= I32_HI
        && se2_min >= I32_LO
        && se2_max <= I32_HI
        && sdx0.abs() <= STEP_LIM
        && sdy0.abs() <= STEP_LIM
        && sdx1.abs() <= STEP_LIM
        && sdy1.abs() <= STEP_LIM
        && sdx2.abs() <= STEP_LIM
        && sdy2.abs() <= STEP_LIM;

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if fits_i32 {
        let mut rows = if all_inside_edges {
            [0xFFu8; 8]
        } else {
            #[cfg(target_arch = "x86_64")]
            {
                if cpu_has_avx2() {
                    unsafe {
                        eval_rows_8x8_avx2(
                            se0 as i32, sdx0 as i32, sdy0 as i32,
                            se1 as i32, sdx1 as i32, sdy1 as i32,
                            se2 as i32, sdx2 as i32, sdy2 as i32,
                        )
                    }
                } else {
                    unsafe {
                        eval_rows_8x8_sse2(
                            se0 as i32, sdx0 as i32, sdy0 as i32,
                            se1 as i32, sdx1 as i32, sdy1 as i32,
                            se2 as i32, sdx2 as i32, sdy2 as i32,
                        )
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    eval_rows_8x8_neon(
                        se0 as i32, sdx0 as i32, sdy0 as i32,
                        se1 as i32, sdx1 as i32, sdy1 as i32,
                        se2 as i32, sdx2 as i32, sdy2 as i32,
                    )
                }
            }
        };
        if !fully_in_clip {
            apply_clip_rows(&mut rows, clip_rect, tile_px_x, tile_px_y);
        }
        return rows_to_zorder_masks(rows);
    }

    evaluate_tile_8x8_i64_scalar(
        e0, dx0, dy0, e1, dx1, dy1, e2, dx2, dy2, clip_rect, tile_px_x, tile_px_y, fully_in_clip,
    )
}

/// Complete 8×8 tile coverage result for 4× MSAA.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TileEvalMsaa4 {
    /// 64-bit quad exec mask (all 4 lanes of quad `q` set iff any pixel in `q` has ≥1 covered sample).
    pub exec_mask: u64,
    /// 64-bit pixel live mask (bit `lane` set iff `sample_cov[lane] != 0`).
    pub live_mask: u64,
    /// 16-bit interior quad mask (bit `q` set iff all 4 pixels of quad `q` have `sample_cov == 0xF`).
    pub interior_quad_mask: u16,
    /// Per-pixel 4-bit sample coverage mask in Z-order quad-linear layout (`lane = q * 4 + sub`).
    pub sample_cov: [u8; 64],
}

impl TileEvalMsaa4 {
    pub const EMPTY: Self = Self {
        exec_mask: 0,
        live_mask: 0,
        interior_quad_mask: 0,
        sample_cov: [0u8; 64],
    };

    pub const FULL: Self = Self {
        exec_mask: u64::MAX,
        live_mask: u64::MAX,
        interior_quad_mask: 0xFFFF,
        sample_cov: [0xFu8; 64],
    };
}

#[inline]
fn pack_msaa4_rows_to_eval(rows_s: [[u8; 8]; 4]) -> TileEvalMsaa4 {
    let mut any_rows = [0u8; 8];
    let mut all_rows = [0u8; 8];
    for y in 0..8usize {
        let a = rows_s[0][y];
        let b = rows_s[1][y];
        let c = rows_s[2][y];
        let d = rows_s[3][y];
        any_rows[y] = a | b | c | d;
        all_rows[y] = a & b & c & d;
    }
    let (exec_mask, live_mask) = rows_to_zorder_masks(any_rows);
    if live_mask == 0 {
        return TileEvalMsaa4::EMPTY;
    }
    let all_live = rows_to_zorder_live(all_rows);
    let interior_quad_mask = zorder_full_quad_mask(all_live);
    if interior_quad_mask == 0xFFFF {
        return TileEvalMsaa4::FULL;
    }
    let mut sample_cov = [0u8; 64];
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 4;
        if ((exec_mask >> base) & 0xF) == 0 {
            continue;
        }
        if (interior_quad_mask & (1u16 << q)) != 0 {
            sample_cov[base] = 0xF;
            sample_cov[base + 1] = 0xF;
            sample_cov[base + 2] = 0xF;
            sample_cov[base + 3] = 0xF;
            continue;
        }
        let x0 = qx as usize;
        let x1 = x0 + 1;
        let y0 = qy as usize;
        let y1 = y0 + 1;
        sample_cov[base] = ((rows_s[0][y0] >> x0) & 1)
            | (((rows_s[1][y0] >> x0) & 1) << 1)
            | (((rows_s[2][y0] >> x0) & 1) << 2)
            | (((rows_s[3][y0] >> x0) & 1) << 3);
        sample_cov[base + 1] = ((rows_s[0][y0] >> x1) & 1)
            | (((rows_s[1][y0] >> x1) & 1) << 1)
            | (((rows_s[2][y0] >> x1) & 1) << 2)
            | (((rows_s[3][y0] >> x1) & 1) << 3);
        sample_cov[base + 2] = ((rows_s[0][y1] >> x0) & 1)
            | (((rows_s[1][y1] >> x0) & 1) << 1)
            | (((rows_s[2][y1] >> x0) & 1) << 2)
            | (((rows_s[3][y1] >> x0) & 1) << 3);
        sample_cov[base + 3] = ((rows_s[0][y1] >> x1) & 1)
            | (((rows_s[1][y1] >> x1) & 1) << 1)
            | (((rows_s[2][y1] >> x1) & 1) << 2)
            | (((rows_s[3][y1] >> x1) & 1) << 3);
    }
    TileEvalMsaa4 {
        exec_mask,
        live_mask,
        interior_quad_mask,
        sample_cov,
    }
}

/// Evaluate all 64 pixels × 4 samples in an 8×8 tile for 4× MSAA with programmable 8-bit
/// `SampleLocations`.
///
/// Classifies every 2×2 quad as interior (`interior_quad_mask` bit = 1, all 16 subsamples
/// covered) or edge (exact per-pixel 4-bit `sample_cov`), using SIMD 32-bit edge stepping
/// with bit-exact 64-bit fallback.
#[inline]
pub fn evaluate_tile_8x8_msaa4(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    samples: &SampleLocations,
) -> TileEvalMsaa4 {
    let mut e_orig = [0i64; 3];
    let mut dx = [0i64; 3];
    let mut dy = [0i64; 3];
    let mut s_off = [[0i64; 4]; 3];
    let mut e_min = [0i64; 3];
    let mut e_max = [0i64; 3];

    for k in 0..3 {
        let eo = edges[k].eval_pixel_origin(tile_px_x, tile_px_y);
        let dkx = edges[k].a << Fixed24_8::SUBPIXEL_BITS;
        let dky = edges[k].b << Fixed24_8::SUBPIXEL_BITS;
        let mut s_lo = i64::MAX;
        let mut s_hi = i64::MIN;
        for s in 0..4 {
            let (sx, sy) = samples.offsets_q8[s];
            let off = edges[k].a * (sx as i64) + edges[k].b * (sy as i64);
            s_off[k][s] = off;
            s_lo = s_lo.min(off);
            s_hi = s_hi.max(off);
        }
        let mx = eo + (dkx * 7).max(0) + (dky * 7).max(0) + s_hi;
        if mx < 0 {
            return TileEvalMsaa4::EMPTY;
        }
        let mn = eo + (dkx * 7).min(0) + (dky * 7).min(0) + s_lo;
        e_orig[k] = eo;
        dx[k] = dkx;
        dy[k] = dky;
        e_min[k] = mn;
        e_max[k] = mx;
    }

    let fully_in_clip = tile_px_x >= clip_rect.min_x
        && tile_px_x + 8 <= clip_rect.max_x
        && tile_px_y >= clip_rect.min_y
        && tile_px_y + 8 <= clip_rect.max_y;

    let all_inside_edges = e_min[0] >= 0 && e_min[1] >= 0 && e_min[2] >= 0;
    if all_inside_edges && fully_in_clip {
        return TileEvalMsaa4::FULL;
    }

    if all_inside_edges {
        let mut r = [0xFFu8; 8];
        apply_clip_rows(&mut r, clip_rect, tile_px_x, tile_px_y);
        return pack_msaa4_rows_to_eval([r, r, r, r]);
    }

    // Clamp trivially-inside edges so giant triangles stay on the 32-bit SIMD path.
    let mut se = [0i64; 3];
    let mut sdx = [0i64; 3];
    let mut sdy = [0i64; 3];
    let mut ss_off = [[0i32; 4]; 3];
    const I32_LO: i64 = i32::MIN as i64;
    const I32_HI: i64 = i32::MAX as i64;
    const STEP_LIM: i64 = 268_435_455;
    let mut fits_i32 = true;
    for k in 0..3 {
        if e_min[k] >= 0 {
            continue;
        }
        // Both base origin values `e_orig + x*dx + y*dy` AND shifted sample values must fit in i32!
        let base_lo = e_orig[k] + (dx[k] * 7).min(0) + (dy[k] * 7).min(0);
        let base_hi = e_orig[k] + (dx[k] * 7).max(0) + (dy[k] * 7).max(0);
        if base_lo < I32_LO
            || base_hi > I32_HI
            || e_min[k] < I32_LO
            || e_max[k] > I32_HI
            || dx[k].abs() > STEP_LIM
            || dy[k].abs() > STEP_LIM
        {
            fits_i32 = false;
            break;
        }
        se[k] = e_orig[k];
        sdx[k] = dx[k];
        sdy[k] = dy[k];
        for s in 0..4 {
            if s_off[k][s] < I32_LO || s_off[k][s] > I32_HI {
                fits_i32 = false;
                break;
            }
            ss_off[k][s] = s_off[k][s] as i32;
        }
        if !fits_i32 {
            break;
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if fits_i32 {
        let mut rows_s = {
            #[cfg(target_arch = "x86_64")]
            {
                if cpu_has_avx2() {
                    unsafe {
                        eval_rows_8x8_msaa4_avx2(
                            se[0] as i32, sdx[0] as i32, sdy[0] as i32, ss_off[0],
                            se[1] as i32, sdx[1] as i32, sdy[1] as i32, ss_off[1],
                            se[2] as i32, sdx[2] as i32, sdy[2] as i32, ss_off[2],
                        )
                    }
                } else {
                    let mut out = [[0u8; 8]; 4];
                    for s in 0..4 {
                        out[s] = unsafe {
                            eval_rows_8x8_sse2(
                                (se[0] as i32).wrapping_add(ss_off[0][s]),
                                sdx[0] as i32,
                                sdy[0] as i32,
                                (se[1] as i32).wrapping_add(ss_off[1][s]),
                                sdx[1] as i32,
                                sdy[1] as i32,
                                (se[2] as i32).wrapping_add(ss_off[2][s]),
                                sdx[2] as i32,
                                sdy[2] as i32,
                            )
                        };
                    }
                    out
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    eval_rows_8x8_msaa4_neon(
                        se[0] as i32, sdx[0] as i32, sdy[0] as i32, ss_off[0],
                        se[1] as i32, sdx[1] as i32, sdy[1] as i32, ss_off[1],
                        se[2] as i32, sdx[2] as i32, sdy[2] as i32, ss_off[2],
                    )
                }
            }
        };
        if !fully_in_clip {
            for r in &mut rows_s {
                apply_clip_rows(r, clip_rect, tile_px_x, tile_px_y);
            }
        }
        return pack_msaa4_rows_to_eval(rows_s);
    }

    evaluate_tile_8x8_msaa4_i64_scalar(
        e_orig,
        dx,
        dy,
        s_off,
        clip_rect,
        tile_px_x,
        tile_px_y,
        fully_in_clip,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn evaluate_tile_8x8_msaa4_i64_scalar(
    e_orig: [i64; 3],
    dx: [i64; 3],
    dy: [i64; 3],
    s_off: [[i64; 4]; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    fully_in_clip: bool,
) -> TileEvalMsaa4 {
    let mut live_mask = 0u64;
    let mut exec_mask = 0u64;
    let mut interior_quad_mask = 0u16;
    let mut sample_cov = [0u8; 64];

    for (q, &(ox, oy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 4;
        let px0 = tile_px_x + (ox as i32);
        let py0 = tile_px_y + (oy as i32);
        if !fully_in_clip
            && (px0 + 1 < clip_rect.min_x
                || px0 >= clip_rect.max_x
                || py0 + 1 < clip_rect.min_y
                || py0 >= clip_rect.max_y)
        {
            continue;
        }
        let mut q_live = 0u64;
        let mut q_all_full = true;
        for sub in 0..4usize {
            let sx_i = (sub & 1) as i32;
            let sy_i = ((sub >> 1) & 1) as i32;
            let px = px0 + sx_i;
            let py = py0 + sy_i;
            if !fully_in_clip && !clip_rect.contains_pixel(px, py) {
                q_all_full = false;
                continue;
            }
            let ox64 = (ox as i64) + (sx_i as i64);
            let oy64 = (oy as i64) + (sy_i as i64);
            let p0 = e_orig[0] + ox64 * dx[0] + oy64 * dy[0];
            let p1 = e_orig[1] + ox64 * dx[1] + oy64 * dy[1];
            let p2 = e_orig[2] + ox64 * dx[2] + oy64 * dy[2];
            let mut cm = 0u8;
            for s in 0..4usize {
                if ((p0 + s_off[0][s]) | (p1 + s_off[1][s]) | (p2 + s_off[2][s])) >= 0 {
                    cm |= 1u8 << s;
                }
            }
            sample_cov[base + sub] = cm;
            if cm != 0 {
                q_live |= 1u64 << sub;
            }
            if cm != 0xF {
                q_all_full = false;
            }
        }
        if q_live != 0 {
            let shift = base as u32;
            live_mask |= q_live << shift;
            exec_mask |= 0xFu64 << shift;
            if q_all_full {
                interior_quad_mask |= 1u16 << q;
            }
        }
    }

    TileEvalMsaa4 {
        exec_mask,
        live_mask,
        interior_quad_mask,
        sample_cov,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn evaluate_tile_8x8_i64_scalar(
    e0: i64,
    dx0: i64,
    dy0: i64,
    e1: i64,
    dx1: i64,
    dy1: i64,
    e2: i64,
    dx2: i64,
    dy2: i64,
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    fully_in_clip: bool,
) -> (u64, u64) {
    let mut live_mask = 0u64;
    let mut exec_mask = 0u64;
    if fully_in_clip {
        for (q, &(ox, oy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let ox64 = ox as i64;
            let oy64 = oy as i64;
            let q0 = e0 + ox64 * dx0 + oy64 * dy0;
            let q1 = e1 + ox64 * dx1 + oy64 * dy1;
            let q2 = e2 + ox64 * dx2 + oy64 * dy2;
            let mut m4 = 0u64;
            if (q0 | q1 | q2) >= 0 {
                m4 |= 1;
            }
            if ((q0 + dx0) | (q1 + dx1) | (q2 + dx2)) >= 0 {
                m4 |= 2;
            }
            if ((q0 + dy0) | (q1 + dy1) | (q2 + dy2)) >= 0 {
                m4 |= 4;
            }
            if ((q0 + dx0 + dy0) | (q1 + dx1 + dy1) | (q2 + dx2 + dy2)) >= 0 {
                m4 |= 8;
            }
            if m4 != 0 {
                let shift = (q as u32) * 4;
                live_mask |= m4 << shift;
                exec_mask |= 0xFu64 << shift;
            }
        }
    } else {
        for (q, &(ox, oy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let ox_i = ox as i32;
            let oy_i = oy as i32;
            let px = tile_px_x + ox_i;
            let py = tile_px_y + oy_i;
            if px + 1 < clip_rect.min_x
                || px >= clip_rect.max_x
                || py + 1 < clip_rect.min_y
                || py >= clip_rect.max_y
            {
                continue;
            }
            let ox64 = ox as i64;
            let oy64 = oy as i64;
            let q0 = e0 + ox64 * dx0 + oy64 * dy0;
            let q1 = e1 + ox64 * dx1 + oy64 * dy1;
            let q2 = e2 + ox64 * dx2 + oy64 * dy2;
            let mut m4 = 0u64;
            if clip_rect.contains_pixel(px, py) && (q0 | q1 | q2) >= 0 {
                m4 |= 1;
            }
            if clip_rect.contains_pixel(px + 1, py)
                && ((q0 + dx0) | (q1 + dx1) | (q2 + dx2)) >= 0
            {
                m4 |= 2;
            }
            if clip_rect.contains_pixel(px, py + 1)
                && ((q0 + dy0) | (q1 + dy1) | (q2 + dy2)) >= 0
            {
                m4 |= 4;
            }
            if clip_rect.contains_pixel(px + 1, py + 1)
                && ((q0 + dx0 + dy0) | (q1 + dx1 + dy1) | (q2 + dx2 + dy2)) >= 0
            {
                m4 |= 8;
            }
            if m4 != 0 {
                let shift = (q as u32) * 4;
                live_mask |= m4 << shift;
                exec_mask |= 0xFu64 << shift;
            }
        }
    }
    (exec_mask, live_mask)
}

// ============================================================================
// Pull-Model TriangleSetup (Shared Parameter Cache for Fragment Shaders)
// ============================================================================

/// Clip-space vertex emitted by the Vertex Shader stage.
#[derive(Copy, Clone, Debug)]
pub struct ClipVertex {
    pub pos: [f32; 4],
    pub varyings: [f32; MAX_VARYING_SCALARS],
    pub point_size: f32,
    pub clip_dist: [f32; MAX_CLIP_DISTANCES],
    pub cull_dist: [f32; MAX_CULL_DISTANCES],
}

impl Default for ClipVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            varyings: [0.0; MAX_VARYING_SCALARS],
            point_size: 1.0,
            clip_dist: [0.0; MAX_CLIP_DISTANCES],
            cull_dist: [0.0; MAX_CULL_DISTANCES],
        }
    }
}

/// Per-draw rasterizer configuration passed into triangle/line/point setup.
#[derive(Copy, Clone, Debug)]
pub struct RasterOptions {
    pub depth_clamp: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_slope: f32,
    pub depth_bias_clamp: f32,
    /// Minimum resolvable depth step `r` for the active depth attachment format.
    pub depth_res_r: f32,
    pub prim_id: u32,
    pub layer: u32,
    pub viewport_index: u32,
}

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            depth_clamp: false,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_slope: 0.0,
            depth_bias_clamp: 0.0,
            depth_res_r: 1.0 / 16_777_215.0,
            prim_id: 0,
            layer: 0,
            viewport_index: 0,
        }
    }
}

/// Compute Vulkan §26.9.2 depth bias offset `o` for a triangle with screen-space vertex depths
/// `(z0, z1, z2)` and screen-space depth slopes `(dz_dx, dz_dy)`.
///
/// `opts.depth_res_r == 0.0` signals a floating-point depth format (`D32_SFLOAT`), where
/// `r = 2^(exponent(max(|z0|, |z1|, |z2|)) - 23)` (clamped to `2^-126`).
#[inline]
pub fn compute_depth_bias_offset(
    opts: &RasterOptions,
    z0: f32,
    z1: f32,
    z2: f32,
    dz_dx: f32,
    dz_dy: f32,
) -> f32 {
    let m = dz_dx.abs().max(dz_dy.abs());
    let r = if opts.depth_res_r == 0.0 {
        let zmax = z0.abs().max(z1.abs()).max(z2.abs());
        let exp_bits = (zmax.to_bits() >> 23) & 0xFF;
        if exp_bits == 0 {
            f32::from_bits(1 << 23)
        } else {
            f32::from_bits(exp_bits.saturating_sub(23).max(1) << 23)
        }
    } else {
        opts.depth_res_r
    };
    let mut o = opts.depth_bias_slope * m + opts.depth_bias_constant * r;
    if opts.depth_bias_clamp > 0.0 {
        o = o.min(opts.depth_bias_clamp);
    } else if opts.depth_bias_clamp < 0.0 {
        o = o.max(opts.depth_bias_clamp);
    }
    o
}

/// Read-only triangle setup & pre-differenced attribute block (`P0, P10, P20`)
/// read directly by Cranelift-JIT pull-model Fragment Shaders.
///
/// Field layout is part of the Cranelift FS ABI (`offset_of!`).
#[repr(C, align(64))]
pub struct TriangleSetup {
    // Vertex 0 screen-space anchor (avoids catastrophic cancellation at high coords)
    pub x0: f32,
    pub y0: f32,
    pub z0: f32,
    pub dz10: f32,
    pub dz20: f32,
    // Reciprocal clip W (`q_k = 1 / w_k`)
    pub q0: f32,
    pub q1: f32,
    pub q2: f32,
    // Screen-space linear barycentric gradients relative to (x0, y0)
    pub db1_dx: f32,
    pub db1_dy: f32,
    pub db2_dx: f32,
    pub db2_dy: f32,
    /// Pre-differenced varyings `[P0 = a0, P10 = a1 - a0, P20 = a2 - a0]` per scalar component.
    /// Flat interpolation reads `[c][0]` (`P0`, provoking vertex 0).
    pub varyings: [[f32; 3]; MAX_VARYING_SCALARS],
    pub edges: [EdgeEquation; 3],
    pub bbox: PixelRect,
    pub active_varying_count: u32,
    pub is_front_facing: u32,
    pub prim_id: u32,
    pub layer: u32,
    pub viewport_index: u32,
    pub is_point: u32,
    pub point_min_x: f32,
    pub point_min_y: f32,
    pub point_inv_size: f32,
    pub z_clamp_min: f32,
    pub z_clamp_max: f32,
    pub is_line: u32,
    pub refcount: AtomicU32,
}

impl Default for TriangleSetup {
    fn default() -> Self {
        Self {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            dz10: 0.0,
            dz20: 0.0,
            q0: 1.0,
            q1: 1.0,
            q2: 1.0,
            db1_dx: 0.0,
            db1_dy: 0.0,
            db2_dx: 0.0,
            db2_dy: 0.0,
            varyings: [[0.0; 3]; MAX_VARYING_SCALARS],
            edges: [EdgeEquation::default(); 3],
            bbox: PixelRect::default(),
            active_varying_count: 0,
            is_front_facing: 1,
            prim_id: 0,
            layer: 0,
            viewport_index: 0,
            is_point: 0,
            point_min_x: 0.0,
            point_min_y: 0.0,
            point_inv_size: 1.0,
            z_clamp_min: 0.0,
            z_clamp_max: 1.0,
            is_line: 0,
            refcount: AtomicU32::new(0),
        }
    }
}

/// Compute 7-bit Vulkan frustum clip outcode for a clip-space vertex position.
/// Non-zero `(oc0 & oc1 & oc2)` guarantees the entire triangle lies outside at least one plane.
/// Zero `(oc0 | oc1 | oc2)` guarantees all vertices are strictly inside the frustum with finite `w > 0`.
#[inline(always)]
pub fn clip_outcode(pos: [f32; 4], depth_clamp: bool) -> u8 {
    clip_outcode_opts(pos, depth_clamp, false)
}

/// Frustum clip outcode supporting `VK_EXT_depth_clip_control` (`negative_one_to_one`).
#[inline(always)]
pub fn clip_outcode_opts(pos: [f32; 4], depth_clamp: bool, negative_one_to_one: bool) -> u8 {
    let w = pos[3];
    if !(w > 0.0) || !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() || !w.is_finite() {
        return 0x40;
    }
    let mut oc = 0u8;
    if pos[0] < -w { oc |= 1 << 0; }
    if pos[0] > w  { oc |= 1 << 1; }
    if pos[1] < -w { oc |= 1 << 2; }
    if pos[1] > w  { oc |= 1 << 3; }
    if !depth_clamp {
        let z_min = if negative_one_to_one { -w } else { 0.0 };
        if pos[2] < z_min { oc |= 1 << 4; }
        if pos[2] > w     { oc |= 1 << 5; }
    }
    oc
}

/// Pre-checked screen-space triangle geometry computed from ONLY clip-space positions,
/// allowing backface culling and empty-bbox rejection BEFORE allocating a `TriangleSetup`
/// slot or touching any vertex varyings.
#[derive(Copy, Clone)]
pub struct PrecheckedTri {
    pub fx0: Fixed28_4,
    pub fy0: Fixed28_4,
    pub fx1: Fixed28_4,
    pub fy1: Fixed28_4,
    pub fx2: Fixed28_4,
    pub fy2: Fixed28_4,
    pub x0: f32,
    pub y0: f32,
    pub z0: f32,
    pub x1: f32,
    pub y1: f32,
    pub z1: f32,
    pub x2: f32,
    pub y2: f32,
    pub z2: f32,
    pub q0: f32,
    pub q1: f32,
    pub q2: f32,
    pub det: f32,
    pub bbox: PixelRect,
    pub is_front: bool,
    pub swapped_12: bool,
}

/// Fast position-only triangle pre-check (culling + winding normalization + clipped bbox).
/// Returns `None` if degenerate, culled, or outside `clip_rect` — zero varying accesses!
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn precheck_triangle(
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    viewport: &Viewport,
    clip_rect: PixelRect,
    cull_mode: CullMode,
    front_face: FrontFace,
) -> Option<PrecheckedTri> {
    if !(p0[3] > 0.0 && p1[3] > 0.0 && p2[3] > 0.0)
        || !((p0[0] + p0[1] + p0[2]) + (p1[0] + p1[1] + p1[2]) + (p2[0] + p2[1] + p2[2]))
            .is_finite()
    {
        return None;
    }
    let q0 = 1.0 / p0[3];
    let q1 = 1.0 / p1[3];
    let q2 = 1.0 / p2[3];
    // Rejects both `w == +inf` (`q == 0.0`) and subnormal `w` (`q == +inf`).
    if !(q0 > 0.0 && q1 > 0.0 && q2 > 0.0 && (q0 + q1 + q2).is_finite()) {
        return None;
    }

    let half_w = 0.5 * viewport.width;
    let half_h = 0.5 * viewport.height;
    let cx = viewport.x + half_w;
    let cy = viewport.y + half_h;

    let fx0 = Fixed28_4::from_f32(cx + p0[0] * q0 * half_w);
    let fy0 = Fixed28_4::from_f32(cy + p0[1] * q0 * half_h);
    let mut fx1 = Fixed28_4::from_f32(cx + p1[0] * q1 * half_w);
    let mut fy1 = Fixed28_4::from_f32(cy + p1[1] * q1 * half_h);
    let mut fx2 = Fixed28_4::from_f32(cx + p2[0] * q2 * half_w);
    let mut fy2 = Fixed28_4::from_f32(cy + p2[1] * q2 * half_h);

    let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
    let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
    let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
    let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
    const HALF: i64 = 1i64 << 30;
    let fits_i64 = ((dx1.wrapping_add(HALF) as u64)
        | (dy2.wrapping_add(HALF) as u64)
        | (dy1.wrapping_add(HALF) as u64)
        | (dx2.wrapping_add(HALF) as u64))
        < (1u64 << 31);
    let (det_i64, det_neg, det_pos) = if fits_i64 {
        let d = dx1 * dy2 - dy1 * dx2;
        if d == 0 {
            return None;
        }
        (d, d < 0, d > 0)
    } else {
        let (sign, _) = det_i128_slow(dx1, dy2, dy1, dx2);
        if sign == 0 {
            return None;
        }
        (0, sign < 0, sign > 0)
    };

    let is_front = match front_face {
        FrontFace::CounterClockwise => det_neg,
        FrontFace::Clockwise => det_pos,
    };
    let culled = match cull_mode {
        CullMode::None => false,
        CullMode::Front => is_front,
        CullMode::Back => !is_front,
        CullMode::FrontAndBack => true,
    };
    if culled {
        return None;
    }

    let min_fx = fx0.0.min(fx1.0).min(fx2.0);
    let max_fx = fx0.0.max(fx1.0).max(fx2.0);
    let min_fy = fy0.0.min(fy1.0).min(fy2.0);
    let max_fy = fy0.0.max(fy1.0).max(fy2.0);
    let raw_bbox = PixelRect {
        min_x: min_fx >> Fixed24_8::SUBPIXEL_BITS,
        min_y: min_fy >> Fixed24_8::SUBPIXEL_BITS,
        max_x: max_fx.saturating_add(Fixed24_8::SUBPIXEL_SCALE - 1) >> Fixed24_8::SUBPIXEL_BITS,
        max_y: max_fy.saturating_add(Fixed24_8::SUBPIXEL_SCALE - 1) >> Fixed24_8::SUBPIXEL_BITS,
    };
    let bbox = raw_bbox.intersect(clip_rect);
    if bbox.is_empty() {
        return None;
    }

    let det_f64 = if fits_i64 {
        det_i64 as f64
    } else {
        det_i128_slow(dx1, dy2, dy1, dx2).1
    };
    let mut det = (det_f64
        * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
        as f32;
    if !det.is_finite() || det == 0.0 {
        return None;
    }

    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let z0 = z_bias + (p0[2] * q0) * z_scale;
    let mut z1 = z_bias + (p1[2] * q1) * z_scale;
    let mut z2 = z_bias + (p2[2] * q2) * z_scale;
    let mut rq1 = q1;
    let mut rq2 = q2;
    let swapped_12 = det > 0.0;
    if swapped_12 {
        core::mem::swap(&mut fx1, &mut fx2);
        core::mem::swap(&mut fy1, &mut fy2);
        core::mem::swap(&mut z1, &mut z2);
        core::mem::swap(&mut rq1, &mut rq2);
        det = -det;
    }
    let x0 = fx0.to_f32();
    let y0 = fy0.to_f32();
    let x1 = fx1.to_f32();
    let y1 = fy1.to_f32();
    let x2 = fx2.to_f32();
    let y2 = fy2.to_f32();

    Some(PrecheckedTri {
        fx0,
        fy0,
        fx1,
        fy1,
        fx2,
        fy2,
        x0,
        y0,
        z0,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        q0,
        q1: rq1,
        q2: rq2,
        det,
        bbox,
        is_front,
        swapped_12,
    })
}

/// Per-wave pre-transformed vertex screen geometry (1,088 bytes, 64-byte aligned),
/// computed ONCE per VS wave in 8-wide AVX2 so shared vertices in strips/meshes never
/// repeat clip outcodes, `1/w` divisions, viewport transforms, or `Fixed24_8` rounding.
#[repr(C, align(64))]
#[derive(Clone)]
pub struct PretransformedWave {
    pub fx: [Fixed24_8; 64],
    pub fy: [Fixed24_8; 64],
    pub z: [f32; 64],
    pub q: [f32; 64],
    pub oc: [u8; 64],
}

impl Default for PretransformedWave {
    fn default() -> Self {
        Self {
            fx: [Fixed24_8(0); 64],
            fy: [Fixed24_8(0); 64],
            z: [0.0; 64],
            q: [0.0; 64],
            oc: [0; 64],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pretransform_wave_soa_avx2(
    out_pos: &[f32; 256],
    simd_lanes: usize,
    half_w: f32,
    half_h: f32,
    cx: f32,
    cy: f32,
    z_bias: f32,
    z_scale: f32,
    depth_clamp: bool,
    negative_one_to_one: bool,
    out: &mut PretransformedWave,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let ones = _mm256_set1_ps(1.0);
    let inf = _mm256_set1_ps(f32::INFINITY);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x8000_0000u32 as i32));
    let v_cx = _mm256_set1_ps(cx);
    let v_cy = _mm256_set1_ps(cy);
    let v_hw = _mm256_set1_ps(half_w);
    let v_hh = _mm256_set1_ps(half_h);
    let v_zb = _mm256_set1_ps(z_bias);
    let v_zs = _mm256_set1_ps(z_scale);
    let v_neg8m = _mm256_set1_ps(-8_000_000.0);
    let v_pos8m = _mm256_set1_ps(8_000_000.0);
    let v_scale = _mm256_set1_ps(Fixed24_8::SUBPIXEL_SCALE as f32);

    let pos_ptr = out_pos.as_ptr();
    let fx_ptr = out.fx.as_mut_ptr() as *mut i32;
    let fy_ptr = out.fy.as_mut_ptr() as *mut i32;
    let z_ptr = out.z.as_mut_ptr();
    let q_ptr = out.q.as_mut_ptr();
    let oc_ptr = out.oc.as_mut_ptr();

    let mut i = 0usize;
    while i < simd_lanes {
        let x = _mm256_loadu_ps(pos_ptr.add(i));
        let y = _mm256_loadu_ps(pos_ptr.add(64 + i));
        let z = _mm256_loadu_ps(pos_ptr.add(128 + i));
        let w = _mm256_loadu_ps(pos_ptr.add(192 + i));

        let w_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(w, zero);
        let w_fin = _mm256_cmp_ps::<_CMP_LT_OQ>(w, inf);
        let x_fin = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(x, abs_mask), inf);
        let y_fin = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(y, abs_mask), inf);
        let z_fin = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(z, abs_mask), inf);
        let all_valid = _mm256_and_ps(
            _mm256_and_ps(w_pos, w_fin),
            _mm256_and_ps(_mm256_and_ps(x_fin, y_fin), z_fin),
        );
        let valid_mask = _mm256_movemask_ps(all_valid) as u32;

        let nw = _mm256_xor_ps(w, sign_mask);
        let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(x, nw)) as u32;
        let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(x, w)) as u32;
        let m2 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(y, nw)) as u32;
        let m3 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(y, w)) as u32;
        let (m4, m5) = if !depth_clamp {
            let z_min = if negative_one_to_one { nw } else { zero };
            (
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(z, z_min)) as u32,
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(z, w)) as u32,
            )
        } else {
            (0u32, 0u32)
        };

        let out_mask = ((!valid_mask) | m0 | m1 | m2 | m3 | m4 | m5) & 0xFF;
        if out_mask == 0 {
            core::ptr::write_unaligned(oc_ptr.add(i) as *mut u64, 0);
        } else {
            for k in 0..8 {
                let oc = if ((valid_mask >> k) & 1) == 0 {
                    0x40u8
                } else {
                    (((m0 >> k) & 1)
                        | (((m1 >> k) & 1) << 1)
                        | (((m2 >> k) & 1) << 2)
                        | (((m3 >> k) & 1) << 3)
                        | (((m4 >> k) & 1) << 4)
                        | (((m5 >> k) & 1) << 5)) as u8
                };
                *oc_ptr.add(i + k) = oc;
            }
        }

        if out_mask != 0xFF {
            let w_safe = if valid_mask == 0xFF {
                w
            } else {
                _mm256_blendv_ps(ones, w, all_valid)
            };
            let q = _mm256_div_ps(ones, w_safe);
            let sx = _mm256_add_ps(v_cx, _mm256_mul_ps(_mm256_mul_ps(x, q), v_hw));
            let sy = _mm256_add_ps(v_cy, _mm256_mul_ps(_mm256_mul_ps(y, q), v_hh));
            let sx_c = _mm256_min_ps(_mm256_max_ps(sx, v_neg8m), v_pos8m);
            let sy_c = _mm256_min_ps(_mm256_max_ps(sy, v_neg8m), v_pos8m);
            let fx = _mm256_cvtps_epi32(_mm256_mul_ps(sx_c, v_scale));
            let fy = _mm256_cvtps_epi32(_mm256_mul_ps(sy_c, v_scale));
            let sz = _mm256_add_ps(v_zb, _mm256_mul_ps(_mm256_mul_ps(z, q), v_zs));

            _mm256_store_si256(fx_ptr.add(i) as *mut __m256i, fx);
            _mm256_store_si256(fy_ptr.add(i) as *mut __m256i, fy);
            _mm256_store_ps(z_ptr.add(i), sz);
            _mm256_store_ps(q_ptr.add(i), q);
        }
        i += 8;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn pretransform_wave_soa_neon(
    out_pos: &[f32; 256],
    simd_lanes: usize,
    half_w: f32,
    half_h: f32,
    cx: f32,
    cy: f32,
    z_bias: f32,
    z_scale: f32,
    depth_clamp: bool,
    negative_one_to_one: bool,
    out: &mut PretransformedWave,
) {
    use core::arch::aarch64::*;
    const BIT_W: [u32; 4] = [1, 2, 4, 8];
    let bit_weights = vld1q_u32(BIT_W.as_ptr());
    let zero = vdupq_n_f32(0.0);
    let ones = vdupq_n_f32(1.0);
    let inf = vdupq_n_f32(f32::INFINITY);
    let v_cx = vdupq_n_f32(cx);
    let v_cy = vdupq_n_f32(cy);
    let v_hw = vdupq_n_f32(half_w);
    let v_hh = vdupq_n_f32(half_h);
    let v_zb = vdupq_n_f32(z_bias);
    let v_zs = vdupq_n_f32(z_scale);
    let v_neg8m = vdupq_n_f32(-8_000_000.0);
    let v_pos8m = vdupq_n_f32(8_000_000.0);
    let v_scale = vdupq_n_f32(Fixed24_8::SUBPIXEL_SCALE as f32);

    let pos_ptr = out_pos.as_ptr();
    let fx_ptr = out.fx.as_mut_ptr() as *mut i32;
    let fy_ptr = out.fy.as_mut_ptr() as *mut i32;
    let z_ptr = out.z.as_mut_ptr();
    let q_ptr = out.q.as_mut_ptr();
    let oc_ptr = out.oc.as_mut_ptr();

    let mut i = 0usize;
    while i < simd_lanes {
        let x = vld1q_f32(pos_ptr.add(i));
        let y = vld1q_f32(pos_ptr.add(64 + i));
        let z = vld1q_f32(pos_ptr.add(128 + i));
        let w = vld1q_f32(pos_ptr.add(192 + i));

        let w_pos = vcgtq_f32(w, zero);
        let w_fin = vcltq_f32(w, inf);
        let x_fin = vcltq_f32(vabsq_f32(x), inf);
        let y_fin = vcltq_f32(vabsq_f32(y), inf);
        let z_fin = vcltq_f32(vabsq_f32(z), inf);
        let all_valid = vandq_u32(
            vandq_u32(w_pos, w_fin),
            vandq_u32(vandq_u32(x_fin, y_fin), z_fin),
        );
        let valid_mask = vaddvq_u32(vandq_u32(all_valid, bit_weights));

        let nw = vnegq_f32(w);
        let m0 = vaddvq_u32(vandq_u32(vcltq_f32(x, nw), bit_weights));
        let m1 = vaddvq_u32(vandq_u32(vcgtq_f32(x, w), bit_weights));
        let m2 = vaddvq_u32(vandq_u32(vcltq_f32(y, nw), bit_weights));
        let m3 = vaddvq_u32(vandq_u32(vcgtq_f32(y, w), bit_weights));
        let (m4, m5) = if !depth_clamp {
            let z_min = if negative_one_to_one { nw } else { zero };
            (
                vaddvq_u32(vandq_u32(vcltq_f32(z, z_min), bit_weights)),
                vaddvq_u32(vandq_u32(vcgtq_f32(z, w), bit_weights)),
            )
        } else {
            (0u32, 0u32)
        };

        let out_mask = ((!valid_mask) | m0 | m1 | m2 | m3 | m4 | m5) & 0xF;
        if out_mask == 0 {
            core::ptr::write_unaligned(oc_ptr.add(i) as *mut u32, 0);
        } else {
            for k in 0..4 {
                let oc = if ((valid_mask >> k) & 1) == 0 {
                    0x40u8
                } else {
                    (((m0 >> k) & 1)
                        | (((m1 >> k) & 1) << 1)
                        | (((m2 >> k) & 1) << 2)
                        | (((m3 >> k) & 1) << 3)
                        | (((m4 >> k) & 1) << 4)
                        | (((m5 >> k) & 1) << 5)) as u8
                };
                *oc_ptr.add(i + k) = oc;
            }
        }

        if out_mask != 0xF {
            let w_safe = if valid_mask == 0xF {
                w
            } else {
                vbslq_f32(all_valid, w, ones)
            };
            let q = vdivq_f32(ones, w_safe);
            // Use separate mul + add (not FMA) to match scalar `cx + p[0] * q * half_w` bit-for-bit.
            let sx = vaddq_f32(v_cx, vmulq_f32(vmulq_f32(x, q), v_hw));
            let sy = vaddq_f32(v_cy, vmulq_f32(vmulq_f32(y, q), v_hh));
            let sx_c = vminnmq_f32(vmaxnmq_f32(sx, v_neg8m), v_pos8m);
            let sy_c = vminnmq_f32(vmaxnmq_f32(sy, v_neg8m), v_pos8m);
            let fx = vcvtnq_s32_f32(vmulq_f32(sx_c, v_scale));
            let fy = vcvtnq_s32_f32(vmulq_f32(sy_c, v_scale));
            let sz = vaddq_f32(v_zb, vmulq_f32(vmulq_f32(z, q), v_zs));

            vst1q_s32(fx_ptr.add(i), fx);
            vst1q_s32(fy_ptr.add(i), fy);
            vst1q_f32(z_ptr.add(i), sz);
            vst1q_f32(q_ptr.add(i), q);
        }
        i += 4;
    }
}

/// Pre-compute 7-bit frustum outcodes and (for in-frustum lanes) `1/w`, `Fixed24_8` `(fx, fy)`,
/// and window-space `z` ONCE per vertex for `lanes` (`<= 64`) vertices from SOA `out_pos`.
#[inline]
pub fn pretransform_wave_soa(
    out_pos: &[f32; 256],
    lanes: usize,
    viewport: &Viewport,
    depth_clamp: bool,
    negative_one_to_one: bool,
    out: &mut PretransformedWave,
) {
    let n = lanes.min(64);
    let half_w = 0.5 * viewport.width;
    let half_h = 0.5 * viewport.height;
    let cx = viewport.x + half_w;
    let cy = viewport.y + half_h;
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();

    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && cpu_has_avx2() {
        let simd_lanes = n & !7;
        unsafe {
            pretransform_wave_soa_avx2(
                out_pos,
                simd_lanes,
                half_w,
                half_h,
                cx,
                cy,
                z_bias,
                z_scale,
                depth_clamp,
                negative_one_to_one,
                out,
            );
        }
        i = simd_lanes;
    }
    #[cfg(target_arch = "aarch64")]
    if n >= 4 {
        let simd_lanes = n & !3;
        unsafe {
            pretransform_wave_soa_neon(
                out_pos,
                simd_lanes,
                half_w,
                half_h,
                cx,
                cy,
                z_bias,
                z_scale,
                depth_clamp,
                negative_one_to_one,
                out,
            );
        }
        i = simd_lanes;
    }

    while i < n {
        let p = [out_pos[i], out_pos[64 + i], out_pos[128 + i], out_pos[192 + i]];
        let oc = clip_outcode_opts(p, depth_clamp, negative_one_to_one);
        out.oc[i] = oc;
        if oc == 0 {
            let q = 1.0 / p[3];
            out.fx[i] = Fixed28_4::from_f32(cx + p[0] * q * half_w);
            out.fy[i] = Fixed28_4::from_f32(cy + p[1] * q * half_h);
            out.z[i] = z_bias + (p[2] * q) * z_scale;
            out.q[i] = q;
        }
        i += 1;
    }
}

/// Ultra-fast triangle pre-check reading pre-transformed vertices from `PretransformedWave`.
/// Caller MUST have already verified `(pw.oc[l0] | pw.oc[l1] | pw.oc[l2]) == 0`.
/// Rejects degenerate, backfaced, and out-of-clip-rect triangles using pure integer arithmetic
/// on 6 `i32` loads before touching `z`, `q`, `det`, or varyings.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn precheck_triangle_from_wave(
    pw: &PretransformedWave,
    l0: usize,
    l1: usize,
    l2: usize,
    clip_rect: PixelRect,
    cull_mode: CullMode,
    front_face: FrontFace,
) -> Option<PrecheckedTri> {
    let fx0 = pw.fx[l0];
    let fy0 = pw.fy[l0];
    let mut fx1 = pw.fx[l1];
    let mut fy1 = pw.fy[l1];
    let mut fx2 = pw.fx[l2];
    let mut fy2 = pw.fy[l2];

    let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
    let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
    let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
    let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
    const HALF: i64 = 1i64 << 30;
    let fits_i64 = ((dx1.wrapping_add(HALF) as u64)
        | (dy2.wrapping_add(HALF) as u64)
        | (dy1.wrapping_add(HALF) as u64)
        | (dx2.wrapping_add(HALF) as u64))
        < (1u64 << 31);
    let (det_i64, det_neg, det_pos) = if fits_i64 {
        let d = dx1 * dy2 - dy1 * dx2;
        if d == 0 {
            return None;
        }
        (d, d < 0, d > 0)
    } else {
        let (sign, _) = det_i128_slow(dx1, dy2, dy1, dx2);
        if sign == 0 {
            return None;
        }
        (0, sign < 0, sign > 0)
    };

    let is_front = match front_face {
        FrontFace::CounterClockwise => det_neg,
        FrontFace::Clockwise => det_pos,
    };
    let culled = match cull_mode {
        CullMode::None => false,
        CullMode::Front => is_front,
        CullMode::Back => !is_front,
        CullMode::FrontAndBack => true,
    };
    if culled {
        return None;
    }

    let min_fx = fx0.0.min(fx1.0).min(fx2.0);
    let max_fx = fx0.0.max(fx1.0).max(fx2.0);
    let min_fy = fy0.0.min(fy1.0).min(fy2.0);
    let max_fy = fy0.0.max(fy1.0).max(fy2.0);
    let raw_bbox = PixelRect {
        min_x: min_fx >> Fixed24_8::SUBPIXEL_BITS,
        min_y: min_fy >> Fixed24_8::SUBPIXEL_BITS,
        max_x: max_fx.saturating_add(Fixed24_8::SUBPIXEL_SCALE - 1) >> Fixed24_8::SUBPIXEL_BITS,
        max_y: max_fy.saturating_add(Fixed24_8::SUBPIXEL_SCALE - 1) >> Fixed24_8::SUBPIXEL_BITS,
    };
    let bbox = raw_bbox.intersect(clip_rect);
    if bbox.is_empty() {
        return None;
    }

    let det_f64 = if fits_i64 {
        det_i64 as f64
    } else {
        det_i128_slow(dx1, dy2, dy1, dx2).1
    };
    let mut det = (det_f64
        * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
        as f32;
    if !det.is_finite() || det == 0.0 {
        return None;
    }

    let q0 = pw.q[l0];
    let mut rq1 = pw.q[l1];
    let mut rq2 = pw.q[l2];
    let z0 = pw.z[l0];
    let mut z1 = pw.z[l1];
    let mut z2 = pw.z[l2];

    let swapped_12 = det > 0.0;
    if swapped_12 {
        core::mem::swap(&mut fx1, &mut fx2);
        core::mem::swap(&mut fy1, &mut fy2);
        core::mem::swap(&mut z1, &mut z2);
        core::mem::swap(&mut rq1, &mut rq2);
        det = -det;
    }
    let x0 = fx0.to_f32();
    let y0 = fy0.to_f32();
    let x1 = fx1.to_f32();
    let y1 = fy1.to_f32();
    let x2 = fx2.to_f32();
    let y2 = fy2.to_f32();

    Some(PrecheckedTri {
        fx0,
        fy0,
        fx1,
        fy1,
        fx2,
        fy2,
        x0,
        y0,
        z0,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        q0,
        q1: rq1,
        q2: rq2,
        det,
        bbox,
        is_front,
        swapped_12,
    })
}

impl TriangleSetup {
    /// Copy all active fields from `src` into `self`, copying ONLY `varyings[..active_varying_count]`
    /// (typically ~160–280 B instead of the full ~1.8 KiB struct) and leaving `self.refcount` intact.
    #[inline]
    pub fn copy_compact_from(&mut self, src: &TriangleSetup) {
        self.x0 = src.x0;
        self.y0 = src.y0;
        self.z0 = src.z0;
        self.dz10 = src.dz10;
        self.dz20 = src.dz20;
        self.q0 = src.q0;
        self.q1 = src.q1;
        self.q2 = src.q2;
        self.db1_dx = src.db1_dx;
        self.db1_dy = src.db1_dy;
        self.db2_dx = src.db2_dx;
        self.db2_dy = src.db2_dy;
        let n = (src.active_varying_count as usize).min(MAX_VARYING_SCALARS);
        if n > 0 {
            self.varyings[..n].copy_from_slice(&src.varyings[..n]);
        }
        self.edges = src.edges;
        self.bbox = src.bbox;
        self.active_varying_count = src.active_varying_count;
        self.is_front_facing = src.is_front_facing;
        self.prim_id = src.prim_id;
        self.layer = src.layer;
        self.viewport_index = src.viewport_index;
        self.is_point = src.is_point;
        self.point_min_x = src.point_min_x;
        self.point_min_y = src.point_min_y;
        self.point_inv_size = src.point_inv_size;
        self.z_clamp_min = src.z_clamp_min;
        self.z_clamp_max = src.z_clamp_max;
        self.is_line = src.is_line;
    }

    /// Populate this `TriangleSetup` directly from a `PrecheckedTri` and varying slices
    /// (zero intermediate `ClipVertex` construction or copying).
    #[inline]
    pub fn fill_from_prechecked(
        &mut self,
        pre: &PrecheckedTri,
        v0_vars: &[f32],
        v1_vars: &[f32],
        v2_vars: &[f32],
        viewport: &Viewport,
        opts: &RasterOptions,
    ) {
        let inv_det = 1.0 / pre.det;
        let db1_dx = (pre.y2 - pre.y0) * inv_det;
        let db1_dy = -(pre.x2 - pre.x0) * inv_det;
        let db2_dx = -(pre.y1 - pre.y0) * inv_det;
        let db2_dy = (pre.x1 - pre.x0) * inv_det;
        let dz10 = pre.z1 - pre.z0;
        let dz20 = pre.z2 - pre.z0;

        let mut z0_final = pre.z0;
        if opts.depth_bias_enable {
            let dz_dx = db1_dx * dz10 + db2_dx * dz20;
            let dz_dy = db1_dy * dz10 + db2_dy * dz20;
            z0_final += compute_depth_bias_offset(opts, pre.z0, pre.z1, pre.z2, dz_dx, dz_dy);
        }

        self.x0 = pre.x0;
        self.y0 = pre.y0;
        self.z0 = z0_final;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = pre.q0;
        self.q1 = pre.q1;
        self.q2 = pre.q2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let (rv1, rv2) = if pre.swapped_12 {
            (v2_vars, v1_vars)
        } else {
            (v1_vars, v2_vars)
        };
        let n = v0_vars.len().min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let a0 = v0_vars[c];
            self.varyings[c] = [a0, rv1[c] - a0, rv2[c] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(pre.fx0, pre.fy0, pre.fx1, pre.fy1),
            EdgeEquation::from_points(pre.fx1, pre.fy1, pre.fx2, pre.fy2),
            EdgeEquation::from_points(pre.fx2, pre.fy2, pre.fx0, pre.fy0),
        ];
        self.bbox = pre.bbox;
        self.is_front_facing = u32::from(pre.is_front);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = 0;
        self.is_line = 0;
        self.point_min_x = 0.0;
        self.point_min_y = 0.0;
        self.point_inv_size = 1.0;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
    }

    /// Populate this `TriangleSetup` directly from a `PrecheckedTri` and SOA vertex outputs
    /// (`out_attrs[c * 64 + lane]`), eliminating intermediate `v0/v1/v2` copies.
    #[inline]
    pub fn fill_from_prechecked_soa(
        &mut self,
        pre: &PrecheckedTri,
        out_attrs: &[f32],
        l0: usize,
        l1: usize,
        l2: usize,
        active_varyings: usize,
        viewport: &Viewport,
        opts: &RasterOptions,
    ) {
        let inv_det = 1.0 / pre.det;
        let db1_dx = (pre.y2 - pre.y0) * inv_det;
        let db1_dy = -(pre.x2 - pre.x0) * inv_det;
        let db2_dx = -(pre.y1 - pre.y0) * inv_det;
        let db2_dy = (pre.x1 - pre.x0) * inv_det;
        let dz10 = pre.z1 - pre.z0;
        let dz20 = pre.z2 - pre.z0;

        let mut z0_final = pre.z0;
        if opts.depth_bias_enable {
            let dz_dx = db1_dx * dz10 + db2_dx * dz20;
            let dz_dy = db1_dy * dz10 + db2_dy * dz20;
            z0_final += compute_depth_bias_offset(opts, pre.z0, pre.z1, pre.z2, dz_dx, dz_dy);
        }

        self.x0 = pre.x0;
        self.y0 = pre.y0;
        self.z0 = z0_final;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = pre.q0;
        self.q1 = pre.q1;
        self.q2 = pre.q2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let (rl1, rl2) = if pre.swapped_12 { (l2, l1) } else { (l1, l2) };
        let n = active_varyings.min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let base = c * 64;
            let a0 = out_attrs[base + l0];
            self.varyings[c] = [a0, out_attrs[base + rl1] - a0, out_attrs[base + rl2] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(pre.fx0, pre.fy0, pre.fx1, pre.fy1),
            EdgeEquation::from_points(pre.fx1, pre.fy1, pre.fx2, pre.fy2),
            EdgeEquation::from_points(pre.fx2, pre.fy2, pre.fx0, pre.fy0),
        ];
        self.bbox = pre.bbox;
        self.is_front_facing = u32::from(pre.is_front);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = 0;
        self.is_line = 0;
        self.point_min_x = 0.0;
        self.point_min_y = 0.0;
        self.point_inv_size = 1.0;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
    }

    /// Build a `TriangleSetup` from 3 already-clipped vertices in clip space.
    /// Returns `false` if the triangle is culled, degenerate, or outside `clip_rect`.
    pub fn build(
        &mut self,
        v0: &ClipVertex,
        v1: &ClipVertex,
        v2: &ClipVertex,
        viewport: &Viewport,
        scissor: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        active_varying_count: usize,
    ) -> bool {
        self.build_with_opts(
            v0,
            v1,
            v2,
            viewport,
            scissor,
            cull_mode,
            front_face,
            active_varying_count,
            &RasterOptions::default(),
        )
    }

    /// Build a `TriangleSetup` with full Vulkan rasterizer options (depth bias, depth clamp, prim_id).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_opts(
        &mut self,
        v0: &ClipVertex,
        v1: &ClipVertex,
        v2: &ClipVertex,
        viewport: &Viewport,
        scissor: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        active_varying_count: usize,
        opts: &RasterOptions,
    ) -> bool {
        if !(v0.pos[3] > 0.0 && v1.pos[3] > 0.0 && v2.pos[3] > 0.0)
            || !(v0.pos[3].is_finite() && v1.pos[3].is_finite() && v2.pos[3].is_finite())
            || !v0.pos[0].is_finite()
            || !v0.pos[1].is_finite()
            || !v0.pos[2].is_finite()
            || !v1.pos[0].is_finite()
            || !v1.pos[1].is_finite()
            || !v1.pos[2].is_finite()
            || !v2.pos[0].is_finite()
            || !v2.pos[1].is_finite()
            || !v2.pos[2].is_finite()
        {
            return false;
        }
        let q0 = 1.0 / v0.pos[3];
        let q1 = 1.0 / v1.pos[3];
        let q2 = 1.0 / v2.pos[3];
        if !(q0.is_finite() && q1.is_finite() && q2.is_finite()) {
            return false;
        }

        let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
        let to_screen = |v: &ClipVertex, q: f32| -> (Fixed28_4, Fixed28_4, f32) {
            let sx = viewport.x + (v.pos[0] * q * 0.5 + 0.5) * viewport.width;
            let sy = viewport.y + (v.pos[1] * q * 0.5 + 0.5) * viewport.height;
            let sz = z_bias + (v.pos[2] * q) * z_scale;
            (Fixed28_4::from_f32(sx), Fixed28_4::from_f32(sy), sz)
        };

        let (fx0, fy0, z0) = to_screen(v0, q0);
        let (mut fx1, mut fy1, mut z1) = to_screen(v1, q1);
        let (mut fx2, mut fy2, mut z2) = to_screen(v2, q2);

        let x0 = fx0.to_f32();
        let y0 = fy0.to_f32();
        let mut x1 = fx1.to_f32();
        let mut y1 = fy1.to_f32();
        let mut x2 = fx2.to_f32();
        let mut y2 = fy2.to_f32();

        // Signed 2× area in Vulkan Y-down screen space: < 0 is CCW, > 0 is CW.
        let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
        let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
        let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
        let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
        const HALF: i64 = 1i64 << 30;
        let det_f64 = if ((dx1.wrapping_add(HALF) as u64)
            | (dy2.wrapping_add(HALF) as u64)
            | (dy1.wrapping_add(HALF) as u64)
            | (dx2.wrapping_add(HALF) as u64))
            < (1u64 << 31)
        {
            let d = dx1 * dy2 - dy1 * dx2;
            if d == 0 {
                return false;
            }
            d as f64
        } else {
            let (sign, df) = det_i128_slow(dx1, dy2, dy1, dx2);
            if sign == 0 {
                return false;
            }
            df
        };
        let mut det = (det_f64
            * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
            as f32;
        if !det.is_finite() || det == 0.0 {
            return false;
        }

        let is_front = match front_face {
            FrontFace::CounterClockwise => det < 0.0,
            FrontFace::Clockwise => det > 0.0,
        };
        let culled = match cull_mode {
            CullMode::None => false,
            CullMode::Front => is_front,
            CullMode::Back => !is_front,
            CullMode::FrontAndBack => true,
        };
        if culled {
            return false;
        }

        // Normalize winding to CCW in Y-down (det < 0) by swapping v1 <-> v2 (keeps v0 provoking!).
        let mut rq1 = q1;
        let mut rq2 = q2;
        let (mut rv1, mut rv2) = (v1, v2);
        if det > 0.0 {
            core::mem::swap(&mut fx1, &mut fx2);
            core::mem::swap(&mut fy1, &mut fy2);
            core::mem::swap(&mut x1, &mut x2);
            core::mem::swap(&mut y1, &mut y2);
            core::mem::swap(&mut z1, &mut z2);
            core::mem::swap(&mut rq1, &mut rq2);
            core::mem::swap(&mut rv1, &mut rv2);
            det = -det;
        }

        let clip_rect = viewport.pixel_rect().intersect(scissor);
        let raw_bbox = PixelRect {
            min_x: x0.min(x1).min(x2).floor() as i32,
            min_y: y0.min(y1).min(y2).floor() as i32,
            max_x: x0.max(x1).max(x2).ceil() as i32,
            max_y: y0.max(y1).max(y2).ceil() as i32,
        };
        let bbox = raw_bbox.intersect(clip_rect);
        if bbox.is_empty() {
            return false;
        }

        let inv_det = 1.0 / det;
        let db1_dx = (y2 - y0) * inv_det;
        let db1_dy = -(x2 - x0) * inv_det;
        let db2_dx = -(y1 - y0) * inv_det;
        let db2_dy = (x1 - x0) * inv_det;
        let dz10 = z1 - z0;
        let dz20 = z2 - z0;

        let mut z0_final = z0;
        if opts.depth_bias_enable {
            let dz_dx = db1_dx * dz10 + db2_dx * dz20;
            let dz_dy = db1_dy * dz10 + db2_dy * dz20;
            z0_final += compute_depth_bias_offset(opts, z0, z1, z2, dz_dx, dz_dy);
        }

        self.x0 = x0;
        self.y0 = y0;
        self.z0 = z0_final;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = q0;
        self.q1 = rq1;
        self.q2 = rq2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let n = active_varying_count.min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let a0 = v0.varyings[c];
            self.varyings[c] = [a0, rv1.varyings[c] - a0, rv2.varyings[c] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(fx0, fy0, fx1, fy1),
            EdgeEquation::from_points(fx1, fy1, fx2, fy2),
            EdgeEquation::from_points(fx2, fy2, fx0, fy0),
        ];
        self.bbox = bbox;
        self.is_front_facing = u32::from(is_front);
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = 0;
        self.is_line = 0;
        self.point_min_x = 0.0;
        self.point_min_y = 0.0;
        self.point_inv_size = 1.0;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
        true
    }

    /// Build a screen-space triangle directly from pre-projected `(sx, sy, sz, q, varyings)` vertices
    /// (used for `POINT_LIST` sprite quads and `LINE_LIST`/`LINE_STRIP` thick-line quads).
    #[allow(clippy::too_many_arguments)]
    pub fn build_screen_triangle(
        &mut self,
        p0: [f32; 4],
        p1: [f32; 4],
        p2: [f32; 4],
        v0: &[f32; MAX_VARYING_SCALARS],
        v1: &[f32; MAX_VARYING_SCALARS],
        v2: &[f32; MAX_VARYING_SCALARS],
        viewport: &Viewport,
        scissor: PixelRect,
        active_varying_count: usize,
        opts: &RasterOptions,
        is_point: bool,
        point_min_x: f32,
        point_min_y: f32,
        point_inv_size: f32,
    ) -> bool {
        let (fx0, fy0) = (Fixed28_4::from_f32(p0[0]), Fixed28_4::from_f32(p0[1]));
        let (mut fx1, mut fy1) = (Fixed28_4::from_f32(p1[0]), Fixed28_4::from_f32(p1[1]));
        let (mut fx2, mut fy2) = (Fixed28_4::from_f32(p2[0]), Fixed28_4::from_f32(p2[1]));
        let (x0, y0, z0, q0) = (fx0.to_f32(), fy0.to_f32(), p0[2], p0[3]);
        let (mut x1, mut y1, mut z1, mut q1) = (fx1.to_f32(), fy1.to_f32(), p1[2], p1[3]);
        let (mut x2, mut y2, mut z2, mut q2) = (fx2.to_f32(), fy2.to_f32(), p2[2], p2[3]);

        let dx1 = (fx1.0 as i64) - (fx0.0 as i64);
        let dy2 = (fy2.0 as i64) - (fy0.0 as i64);
        let dy1 = (fy1.0 as i64) - (fy0.0 as i64);
        let dx2 = (fx2.0 as i64) - (fx0.0 as i64);
        const HALF: i64 = 1i64 << 30;
        let det_f64 = if ((dx1.wrapping_add(HALF) as u64)
            | (dy2.wrapping_add(HALF) as u64)
            | (dy1.wrapping_add(HALF) as u64)
            | (dx2.wrapping_add(HALF) as u64))
            < (1u64 << 31)
        {
            let d = dx1 * dy2 - dy1 * dx2;
            if d == 0 {
                return false;
            }
            d as f64
        } else {
            let (sign, df) = det_i128_slow(dx1, dy2, dy1, dx2);
            if sign == 0 {
                return false;
            }
            df
        };
        let mut det = (det_f64
            * (1.0 / ((Fixed24_8::SUBPIXEL_SCALE as f64) * (Fixed24_8::SUBPIXEL_SCALE as f64))))
            as f32;
        if !det.is_finite() || det == 0.0 {
            return false;
        }
        let (mut rv1, mut rv2) = (v1, v2);
        if det > 0.0 {
            core::mem::swap(&mut fx1, &mut fx2);
            core::mem::swap(&mut fy1, &mut fy2);
            core::mem::swap(&mut x1, &mut x2);
            core::mem::swap(&mut y1, &mut y2);
            core::mem::swap(&mut z1, &mut z2);
            core::mem::swap(&mut q1, &mut q2);
            core::mem::swap(&mut rv1, &mut rv2);
            det = -det;
        }

        let clip_rect = viewport.pixel_rect().intersect(scissor);
        let raw_bbox = PixelRect {
            min_x: x0.min(x1).min(x2).floor() as i32,
            min_y: y0.min(y1).min(y2).floor() as i32,
            max_x: x0.max(x1).max(x2).ceil() as i32,
            max_y: y0.max(y1).max(y2).ceil() as i32,
        };
        let bbox = raw_bbox.intersect(clip_rect);
        if bbox.is_empty() {
            return false;
        }

        let inv_det = 1.0 / det;
        let db1_dx = (y2 - y0) * inv_det;
        let db1_dy = -(x2 - x0) * inv_det;
        let db2_dx = -(y1 - y0) * inv_det;
        let db2_dy = (x1 - x0) * inv_det;
        let dz10 = z1 - z0;
        let dz20 = z2 - z0;

        self.x0 = x0;
        self.y0 = y0;
        self.z0 = z0;
        self.dz10 = dz10;
        self.dz20 = dz20;
        self.q0 = q0;
        self.q1 = q1;
        self.q2 = q2;
        self.db1_dx = db1_dx;
        self.db1_dy = db1_dy;
        self.db2_dx = db2_dx;
        self.db2_dy = db2_dy;

        let n = active_varying_count.min(MAX_VARYING_SCALARS);
        self.active_varying_count = n as u32;
        for c in 0..n {
            let a0 = v0[c];
            self.varyings[c] = [a0, rv1[c] - a0, rv2[c] - a0];
        }

        self.edges = [
            EdgeEquation::from_points(fx0, fy0, fx1, fy1),
            EdgeEquation::from_points(fx1, fy1, fx2, fy2),
            EdgeEquation::from_points(fx2, fy2, fx0, fy0),
        ];
        self.bbox = bbox;
        self.is_front_facing = 1;
        self.prim_id = opts.prim_id;
        self.layer = opts.layer;
        self.viewport_index = opts.viewport_index;
        self.is_point = u32::from(is_point);
        self.is_line = u32::from(!is_point);
        self.point_min_x = point_min_x;
        self.point_min_y = point_min_y;
        self.point_inv_size = point_inv_size;
        let z_lo = viewport.min_depth.min(viewport.max_depth);
        let z_hi = viewport.min_depth.max(viewport.max_depth);
        if opts.depth_clamp {
            self.z_clamp_min = z_lo;
            self.z_clamp_max = z_hi;
        } else {
            self.z_clamp_min = -f32::INFINITY;
            self.z_clamp_max = f32::INFINITY;
        }
        self.refcount.store(0, Ordering::Relaxed);
        true
    }

    /// Linear depth gradients `(dz/dx, dz/dy)` across screen pixels (used for per-sample Z offsets).
    #[inline(always)]
    pub fn depth_gradients(&self) -> (f32, f32) {
        (
            self.db1_dx * self.dz10 + self.db2_dx * self.dz20,
            self.db1_dy * self.dz10 + self.db2_dy * self.dz20,
        )
    }

    /// Evaluate linear interpolated screen-space depth at arbitrary `(px, py)` WITHOUT clamping.
    #[inline]
    pub fn eval_depth_unclamped(&self, px: f32, py: f32) -> f32 {
        let dx = px - self.x0;
        let dy = py - self.y0;
        let b1 = dx * self.db1_dx + dy * self.db1_dy;
        let b2 = dx * self.db2_dx + dy * self.db2_dy;
        self.z0 + b1 * self.dz10 + b2 * self.dz20
    }

    /// Evaluate linear interpolated screen-space depth at arbitrary `(px, py)`.
    #[inline]
    pub fn eval_depth_at(&self, px: f32, py: f32) -> f32 {
        self.eval_depth_unclamped(px, py)
            .clamp(self.z_clamp_min, self.z_clamp_max)
    }

    /// Conservative `(z_min, z_max)` depth range of this triangle plane across an 8×8 tile
    /// (clamped when depth clamp is enabled, used for per-tile 32-bit Hi-Z trivial accept/reject).
    #[inline]
    pub fn tile_depth_bounds(&self, tile_px_x: i32, tile_px_y: i32) -> (f32, f32) {
        self.box_depth_bounds(tile_px_x, tile_px_y, tile_px_x + 8, tile_px_y + 8)
    }

    /// Conservative `(z_min, z_max)` depth range across an 8×8 tile spanning ALL subpixel
    /// sample coordinates `[0.0, 1.0]` inside each pixel (safe for 4× MSAA & custom sample locations).
    #[inline]
    pub fn tile_depth_bounds_msaa(&self, tile_px_x: i32, tile_px_y: i32) -> (f32, f32) {
        self.box_depth_bounds_msaa(tile_px_x, tile_px_y, tile_px_x + 8, tile_px_y + 8)
    }

    /// Conservative `(z_min, z_max)` depth range of this linear triangle plane across pixel centers
    /// of `[min_x, max_x) × [min_y, max_y)` with ULP + quantization margin for Hi-Z safety.
    #[inline]
    pub fn box_depth_bounds(&self, min_x: i32, min_y: i32, max_x: i32, max_y: i32) -> (f32, f32) {
        let x0 = min_x as f32 + 0.5;
        let y0 = min_y as f32 + 0.5;
        let x1 = (max_x - 1).max(min_x) as f32 + 0.5;
        let y1 = (max_y - 1).max(min_y) as f32 + 0.5;
        let z00 = self.eval_depth_at(x0, y0);
        let z10 = self.eval_depth_at(x1, y0);
        let z01 = self.eval_depth_at(x0, y1);
        let z11 = self.eval_depth_at(x1, y1);
        if !z00.is_finite() || !z10.is_finite() || !z01.is_finite() || !z11.is_finite() {
            return (f32::NEG_INFINITY, f32::INFINITY);
        }
        let z_min = z00.min(z10).min(z01).min(z11);
        let z_max = z00.max(z10).max(z01).max(z11);
        // Widen by a tiny conservative margin to cover FMA rounding and D24/D16 quantization.
        let margin = (1.0 / 16_777_215.0) + z_min.abs().max(z_max.abs()) * 1e-6;
        (z_min - margin, z_max + margin)
    }

    /// Conservative `(z_min, z_max)` depth range spanning `[min_x, max_x] × [min_y, max_y]`
    /// (covering all subpixel sample positions in `[0, 1]` inside every pixel in the box).
    #[inline]
    pub fn box_depth_bounds_msaa(&self, min_x: i32, min_y: i32, max_x: i32, max_y: i32) -> (f32, f32) {
        let x0 = min_x as f32;
        let y0 = min_y as f32;
        let x1 = max_x.max(min_x) as f32;
        let y1 = max_y.max(min_y) as f32;
        let z00 = self.eval_depth_at(x0, y0);
        let z10 = self.eval_depth_at(x1, y0);
        let z01 = self.eval_depth_at(x0, y1);
        let z11 = self.eval_depth_at(x1, y1);
        if !z00.is_finite() || !z10.is_finite() || !z01.is_finite() || !z11.is_finite() {
            return (f32::NEG_INFINITY, f32::INFINITY);
        }
        let z_min = z00.min(z10).min(z01).min(z11);
        let z_max = z00.max(z10).max(z01).max(z11);
        let margin = (1.0 / 16_777_215.0) + z_min.abs().max(z_max.abs()) * 1e-6;
        (z_min - margin, z_max + margin)
    }
}

/// Zero-allocation Sutherland–Hodgman clip-space triangle clipper against the
/// Maximum vertices produced when clipping a triangle against 6 frustum planes + 8 user
/// `ClipDistance` planes (`3 + 14 = 17`; padded to `18`).
pub const MAX_CLIP_POLY_VERTS: usize = 18;

/// 6 Vulkan clip planes (`-w <= x <= w`, `-w <= y <= w`, `0 <= z <= w`).
pub fn clip_triangle_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    out_poly: &mut [ClipVertex; 12],
) -> usize {
    let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
    let n = clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        false,
        false,
        0,
        0,
        0,
        0,
        &mut poly,
    );
    let m = n.min(12);
    out_poly[..m].copy_from_slice(&poly[..m]);
    m
}

/// Full Vulkan clip-space triangle clipper supporting `depth_clamp`, `ClipDistance[0..clip_count]`,
/// and `CullDistance[0..cull_count]`.
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_opts(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    out_poly: &mut [ClipVertex],
) -> usize {
    clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        false,
        clip_dist_count,
        cull_dist_count,
        0,
        0,
        out_poly,
    )
}

/// Full Vulkan clip-space triangle clipper also supporting `VK_EXT_depth_clip_control`
/// (`negative_one_to_one`: near plane `z >= -w` instead of `z >= 0`).
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_full(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    out_poly: &mut [ClipVertex],
) -> usize {
    clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        negative_one_to_one,
        clip_dist_count,
        cull_dist_count,
        0,
        0,
        out_poly,
    )
}

#[inline(always)]
fn sync_clip_cull_varyings(
    v: &mut ClipVertex,
    active_varyings: usize,
    n_clip: usize,
    n_cull: usize,
) {
    if active_varyings > CLIP_DIST_VARYING_BASE {
        for k in 0..n_clip {
            let s = CLIP_DIST_VARYING_BASE + k;
            if s < active_varyings {
                v.varyings[s] = v.clip_dist[k];
            }
        }
        if active_varyings > CULL_DIST_VARYING_BASE {
            for k in 0..n_cull {
                let s = CULL_DIST_VARYING_BASE + k;
                if s < active_varyings {
                    v.varyings[s] = v.cull_dist[k];
                }
            }
        }
    }
}

/// Guard-band triangle clipper: passes triangles strictly inside Z/W clip planes and user
/// clip/cull distances through unsplit whenever all 3 vertices lie within an 8× XY guard band
/// (`|x| <= 8*w`, `|y| <= 8*w`). Because the rasterizer always intersects `clip_rect` with
/// `viewport.pixel_rect()`, skipping XY frustum splitting avoids synthetic internal diagonal edges
/// on oversized/fullscreen triangles (preserving exact MSAA single-coverage feedback loops).
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_guard_band(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    flat_mask: u64,
    nopersp_mask: u64,
    out_poly: &mut [ClipVertex],
) -> usize {
    if out_poly.len() < 3 {
        return 0;
    }
    let n_cull = cull_dist_count.min(MAX_CULL_DISTANCES);
    for k in 0..n_cull {
        if v0.cull_dist[k] < 0.0 && v1.cull_dist[k] < 0.0 && v2.cull_dist[k] < 0.0 {
            return 0;
        }
    }
    let oc0 = clip_outcode_opts(v0.pos, depth_clamp, negative_one_to_one);
    let oc1 = clip_outcode_opts(v1.pos, depth_clamp, negative_one_to_one);
    let oc2 = clip_outcode_opts(v2.pos, depth_clamp, negative_one_to_one);
    if (oc0 & oc1 & oc2) != 0 {
        return 0;
    }
    let oc_or = oc0 | oc1 | oc2;
    if (oc_or & !0x0F) == 0 {
        let in_gb = |v: &ClipVertex| -> bool {
            let lim = 8.0 * v.pos[3];
            v.pos[0].abs() <= lim && v.pos[1].abs() <= lim
        };
        if in_gb(v0) && in_gb(v1) && in_gb(v2) {
            let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
            let mut all_clip_in = true;
            for k in 0..n_clip {
                if !(v0.clip_dist[k] >= 0.0 && v1.clip_dist[k] >= 0.0 && v2.clip_dist[k] >= 0.0) {
                    all_clip_in = false;
                    break;
                }
            }
            if all_clip_in {
                out_poly[0] = *v0;
                out_poly[1] = *v1;
                out_poly[2] = *v2;
                if active_varyings > CLIP_DIST_VARYING_BASE {
                    for v in &mut out_poly[..3] {
                        sync_clip_cull_varyings(v, active_varyings, n_clip, n_cull);
                    }
                }
                return 3;
            }
        }
    }
    clip_triangle_vulkan_with_interp(
        v0,
        v1,
        v2,
        active_varyings,
        depth_clamp,
        negative_one_to_one,
        clip_dist_count,
        cull_dist_count,
        flat_mask,
        nopersp_mask,
        out_poly,
    )
}

/// Full Vulkan clip-space triangle clipper preserving `flat` provoking-vertex bit patterns
/// (`flat_mask`) and screen-space `noperspective` interpolation (`nopersp_mask`).
#[allow(clippy::too_many_arguments)]
pub fn clip_triangle_vulkan_with_interp(
    v0: &ClipVertex,
    v1: &ClipVertex,
    v2: &ClipVertex,
    active_varyings: usize,
    depth_clamp: bool,
    negative_one_to_one: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    flat_mask: u64,
    nopersp_mask: u64,
    out_poly: &mut [ClipVertex],
) -> usize {
    if out_poly.len() < 3 {
        return 0;
    }
    let n_cull = cull_dist_count.min(MAX_CULL_DISTANCES);
    for k in 0..n_cull {
        if v0.cull_dist[k] < 0.0 && v1.cull_dist[k] < 0.0 && v2.cull_dist[k] < 0.0 {
            return 0;
        }
    }

    let oc0 = clip_outcode_opts(v0.pos, depth_clamp, negative_one_to_one);
    let oc1 = clip_outcode_opts(v1.pos, depth_clamp, negative_one_to_one);
    let oc2 = clip_outcode_opts(v2.pos, depth_clamp, negative_one_to_one);
    // Reject non-finite / behind-eye triangles or triangles trivially outside any single frustum plane.
    if (oc0 & oc1 & oc2) != 0 {
        return 0;
    }
    if ((oc0 | oc1 | oc2) & 0x40) != 0 {
        let finite_pos = |v: &ClipVertex| -> bool {
            v.pos[0].is_finite()
                && v.pos[1].is_finite()
                && v.pos[2].is_finite()
                && v.pos[3].is_finite()
        };
        if !finite_pos(v0) || !finite_pos(v1) || !finite_pos(v2) {
            return 0;
        }
    }

    let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
    // Fast path: 99% of surviving triangles are strictly inside all clip planes.
    if (oc0 | oc1 | oc2) == 0 {
        let mut all_clip_in = true;
        for k in 0..n_clip {
            if !(v0.clip_dist[k] >= 0.0 && v1.clip_dist[k] >= 0.0 && v2.clip_dist[k] >= 0.0) {
                all_clip_in = false;
                break;
            }
        }
        if all_clip_in {
            out_poly[0] = *v0;
            out_poly[1] = *v1;
            out_poly[2] = *v2;
            if active_varyings > CLIP_DIST_VARYING_BASE {
                for v in &mut out_poly[..3] {
                    sync_clip_cull_varyings(v, active_varyings, n_clip, n_cull);
                }
            }
            return 3;
        }
    }
    for k in 0..n_clip {
        if v0.clip_dist[k] < 0.0 && v1.clip_dist[k] < 0.0 && v2.clip_dist[k] < 0.0 {
            return 0;
        }
    }

    let n_var = active_varyings.min(MAX_VARYING_SCALARS);
    let mut buf_a = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
    let mut buf_b = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];

    #[inline(always)]
    fn copy_compact(dst: &mut ClipVertex, src: &ClipVertex, n_var: usize, n_clip: usize) {
        dst.pos = src.pos;
        dst.point_size = src.point_size;
        dst.varyings[..n_var].copy_from_slice(&src.varyings[..n_var]);
        if n_clip > 0 {
            dst.clip_dist[..n_clip].copy_from_slice(&src.clip_dist[..n_clip]);
        }
    }

    copy_compact(&mut buf_a[0], v0, n_var, n_clip);
    copy_compact(&mut buf_a[1], v1, n_var, n_clip);
    copy_compact(&mut buf_a[2], v2, n_var, n_clip);
    if n_var > CLIP_DIST_VARYING_BASE {
        for (dst, src) in buf_a[..3].iter_mut().zip([v0, v1, v2]) {
            dst.cull_dist[..n_cull].copy_from_slice(&src.cull_dist[..n_cull]);
            sync_clip_cull_varyings(dst, n_var, n_clip, n_cull);
        }
    }
    let mut count = 3usize;

    // 0..4: x/y frustum; 4..6: z frustum (if !depth_clamp) or w>=1e-6 (if depth_clamp); 6..: user clip planes
    let base_planes = if depth_clamp { 5usize } else { 6usize };
    let total_planes = base_planes + n_clip;

    let plane_dist = |v: &ClipVertex, plane: usize| -> f32 {
        match plane {
            0 => v.pos[0] + v.pos[3], // x >= -w
            1 => v.pos[3] - v.pos[0], // x <=  w
            2 => v.pos[1] + v.pos[3], // y >= -w
            3 => v.pos[3] - v.pos[1], // y <=  w
            4 if depth_clamp => v.pos[3] - 1e-6, // w > 0 when depth clamping
            4 if negative_one_to_one => v.pos[2] + v.pos[3], // z >= -w
            4 => v.pos[2],            // z >=  0
            5 if !depth_clamp => v.pos[3] - v.pos[2], // z <=  w
            p => v.clip_dist[p - base_planes],
        }
    };

    for plane in 0..total_planes {
        if count < 3 {
            return 0;
        }
        let mut out_n = 0usize;
        for i in 0..count {
            let cur = &buf_a[i];
            let nxt = &buf_a[(i + 1) % count];
            let dc = plane_dist(cur, plane);
            let dn = plane_dist(nxt, plane);
            let cur_in = dc >= 0.0;
            let nxt_in = dn >= 0.0;

            if cur_in && out_n < MAX_CLIP_POLY_VERTS {
                copy_compact(&mut buf_b[out_n], cur, n_var, n_clip);
                out_n += 1;
            }
            if cur_in != nxt_in && out_n < MAX_CLIP_POLY_VERTS {
                let denom = dc - dn;
                let t = if denom != 0.0 {
                    (dc / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let dst = &mut buf_b[out_n];
                for k in 0..4 {
                    dst.pos[k] = cur.pos[k] + t * (nxt.pos[k] - cur.pos[k]);
                }
                if flat_mask == 0 && nopersp_mask == 0 {
                    for c in 0..n_var {
                        dst.varyings[c] = cur.varyings[c] + t * (nxt.varyings[c] - cur.varyings[c]);
                    }
                } else {
                    let s_nopersp = if nopersp_mask != 0 && dst.pos[3] != 0.0 {
                        ((t * nxt.pos[3]) / dst.pos[3]).clamp(0.0, 1.0)
                    } else {
                        t
                    };
                    for c in 0..n_var {
                        let bit = if c < 64 { 1u64 << c } else { 0 };
                        if (flat_mask & bit) != 0 {
                            // Preserve provoking vertex bit pattern verbatim (safe for integer/NaN flat varyings).
                            dst.varyings[c] = v0.varyings[c];
                        } else if (nopersp_mask & bit) != 0 {
                            dst.varyings[c] =
                                cur.varyings[c] + s_nopersp * (nxt.varyings[c] - cur.varyings[c]);
                        } else {
                            dst.varyings[c] =
                                cur.varyings[c] + t * (nxt.varyings[c] - cur.varyings[c]);
                        }
                    }
                }
                for c in 0..n_clip {
                    dst.clip_dist[c] = cur.clip_dist[c] + t * (nxt.clip_dist[c] - cur.clip_dist[c]);
                }
                dst.point_size = cur.point_size + t * (nxt.point_size - cur.point_size);
                out_n += 1;
            }
        }
        for i in 0..out_n {
            copy_compact(&mut buf_a[i], &buf_b[i], n_var, n_clip);
        }
        count = out_n;
    }

    if count < 3 {
        return 0;
    }
    let out_cnt = count.min(out_poly.len());
    for i in 0..out_cnt {
        copy_compact(&mut out_poly[i], &buf_a[i], n_var, n_clip);
    }
    // Guarantee every vertex in `out_poly[0..out_cnt]` carries exact provoking-vertex bits for
    // flat varyings even if `v0` itself was clipped away or vertices are swapped during setup.
    if flat_mask != 0 {
        let mut fm = flat_mask;
        while fm != 0 {
            let c = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            if c < n_var {
                let pv = v0.varyings[c];
                for v in &mut out_poly[..out_cnt] {
                    v.varyings[c] = pv;
                }
            }
        }
    }
    out_cnt
}

/// Screen-space expanded quad (2 triangles) for a clipped point sprite or thick line segment.
#[derive(Copy, Clone, Debug)]
pub struct ExpandedQuadVerts {
    /// 4 screen corners `[sx, sy, sz, q]` in quad order `(c0, c1, c2, c3)` -> tris `(0,1,2)` & `(0,2,3)`.
    pub corners: [[f32; 4]; 4],
    /// Varying set index per corner (`0` or `1`, indexing `endpoint_varyings`).
    pub var_idx: [usize; 4],
    pub endpoint_varyings: [[f32; MAX_VARYING_SCALARS]; 2],
    pub is_point: bool,
    pub point_min_x: f32,
    pub point_min_y: f32,
    pub point_inv_size: f32,
}

/// Clip a single point against frustum + user clip/cull planes and expand into a square sprite quad.
pub fn expand_point_vulkan(
    v: &ClipVertex,
    viewport: &Viewport,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
) -> Option<ExpandedQuadVerts> {
    let w = v.pos[3];
    let z_min = if viewport.negative_one_to_one { -w } else { 0.0 };
    if w <= 0.0
        || v.pos[0] < -w
        || v.pos[0] > w
        || v.pos[1] < -w
        || v.pos[1] > w
        || (!depth_clamp && (v.pos[2] < z_min || v.pos[2] > w))
    {
        return None;
    }
    for k in 0..cull_dist_count.min(MAX_CULL_DISTANCES) {
        if v.cull_dist[k] < 0.0 {
            return None;
        }
    }
    for k in 0..clip_dist_count.min(MAX_CLIP_DISTANCES) {
        if v.clip_dist[k] < 0.0 {
            return None;
        }
    }
    let q = 1.0 / w;
    let cx = viewport.x + (v.pos[0] * q * 0.5 + 0.5) * viewport.width;
    let cy = viewport.y + (v.pos[1] * q * 0.5 + 0.5) * viewport.height;
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let mut cz = z_bias + (v.pos[2] * q) * z_scale;
    if depth_clamp {
        cz = cz.clamp(
            viewport.min_depth.min(viewport.max_depth),
            viewport.min_depth.max(viewport.max_depth),
        );
    }
    let size = v.point_size.clamp(1.0, 512.0);
    let half = 0.5 * size;
    let min_x = cx - half;
    let max_x = cx + half;
    let min_y = cy - half;
    let max_y = cy + half;
    let mut pt_vars = v.varyings;
    for k in 0..clip_dist_count.min(MAX_CLIP_DISTANCES) {
        pt_vars[CLIP_DIST_VARYING_BASE + k] = v.clip_dist[k];
    }
    for k in 0..cull_dist_count.min(MAX_CULL_DISTANCES) {
        pt_vars[CULL_DIST_VARYING_BASE + k] = v.cull_dist[k];
    }
    Some(ExpandedQuadVerts {
        corners: [
            [min_x, min_y, cz, q],
            [min_x, max_y, cz, q],
            [max_x, max_y, cz, q],
            [max_x, min_y, cz, q],
        ],
        var_idx: [0, 0, 0, 0],
        endpoint_varyings: [pt_vars, pt_vars],
        is_point: true,
        point_min_x: min_x,
        point_min_y: min_y,
        point_inv_size: 1.0 / size,
    })
}

/// Clip a line segment against frustum + user clip/cull planes and expand into a thick-line quad
/// using the specified Vulkan `VkLineRasterizationMode` (`0=DEFAULT`, `1=RECTANGULAR`, `2=BRESENHAM`),
/// returning `(quad, next_stipple_counter)`.
///
/// The linear stipple distance equation `s(px, py) = ax * px + ay * py + c` is packed into
/// `point_min_x = ax`, `point_min_y = ay`, `point_inv_size = c` while keeping `is_point = false`.
#[allow(clippy::too_many_arguments)]
pub fn clip_and_expand_line_vulkan_mode(
    v0: &ClipVertex,
    v1: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    line_width: f32,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
    line_mode: u32,
    stipple_base: f32,
) -> Option<(ExpandedQuadVerts, f32)> {
    let n_cull = cull_dist_count.min(MAX_CULL_DISTANCES);
    for k in 0..n_cull {
        if v0.cull_dist[k] < 0.0 && v1.cull_dist[k] < 0.0 {
            return None;
        }
    }
    let n_clip = clip_dist_count.min(MAX_CLIP_DISTANCES);
    let base_planes = if depth_clamp { 5usize } else { 6usize };
    let total_planes = base_planes + n_clip;

    let neg1 = viewport.negative_one_to_one;
    let plane_dist = |v: &ClipVertex, plane: usize| -> f32 {
        match plane {
            0 => v.pos[0] + v.pos[3],
            1 => v.pos[3] - v.pos[0],
            2 => v.pos[1] + v.pos[3],
            3 => v.pos[3] - v.pos[1],
            4 if depth_clamp => v.pos[3] - 1e-6,
            4 if neg1 => v.pos[2] + v.pos[3],
            4 => v.pos[2],
            5 if !depth_clamp => v.pos[3] - v.pos[2],
            p => v.clip_dist[p - base_planes],
        }
    };

    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for plane in 0..total_planes {
        let d0 = plane_dist(v0, plane);
        let d1 = plane_dist(v1, plane);
        if d0 < 0.0 && d1 < 0.0 {
            return None;
        }
        if d0 < 0.0 || d1 < 0.0 {
            let denom = d0 - d1;
            if denom.abs() < 1e-20 {
                return None;
            }
            let t = d0 / denom;
            if d0 < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return None;
            }
        }
    }

    let n_var = active_varyings.min(MAX_VARYING_SCALARS);
    let interp_vert = |t: f32| -> ([f32; 4], [f32; MAX_VARYING_SCALARS]) {
        let mut pos = [0.0f32; 4];
        for k in 0..4 {
            pos[k] = v0.pos[k] + t * (v1.pos[k] - v0.pos[k]);
        }
        let mut vars = [0.0f32; MAX_VARYING_SCALARS];
        let n_user = n_var.min(CLIP_DIST_VARYING_BASE);
        for c in 0..n_user {
            vars[c] = v0.varyings[c] + t * (v1.varyings[c] - v0.varyings[c]);
        }
        if n_var > CLIP_DIST_VARYING_BASE {
            for k in 0..n_clip {
                let s = CLIP_DIST_VARYING_BASE + k;
                if s < n_var {
                    vars[s] = v0.clip_dist[k] + t * (v1.clip_dist[k] - v0.clip_dist[k]);
                }
            }
            for k in 0..n_cull {
                let s = CULL_DIST_VARYING_BASE + k;
                if s < n_var {
                    vars[s] = v0.cull_dist[k] + t * (v1.cull_dist[k] - v0.cull_dist[k]);
                }
            }
        }
        (pos, vars)
    };
    let (p0c, var0) = interp_vert(t0);
    let (p1c, var1) = interp_vert(t1);
    if p0c[3] <= 0.0 || p1c[3] <= 0.0 {
        return None;
    }
    let q0 = 1.0 / p0c[3];
    let q1 = 1.0 / p1c[3];
    let (z_bias, z_scale) = viewport.ndc_z_bias_scale();
    let sx0 = viewport.x + (p0c[0] * q0 * 0.5 + 0.5) * viewport.width;
    let sy0 = viewport.y + (p0c[1] * q0 * 0.5 + 0.5) * viewport.height;
    let sz0 = z_bias + (p0c[2] * q0) * z_scale;
    let sx1 = viewport.x + (p1c[0] * q1 * 0.5 + 0.5) * viewport.width;
    let sy1 = viewport.y + (p1c[1] * q1 * 0.5 + 0.5) * viewport.height;
    let sz1 = z_bias + (p1c[2] * q1) * z_scale;

    let dx = sx1 - sx0;
    let dy = sy1 - sy0;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-6 {
        return None;
    }
    let eff_w = if line_mode == 2 {
        line_width.round().clamp(1.0, 64.0)
    } else {
        line_width.clamp(1.0, 64.0)
    };
    let half_w = 0.5 * eff_w;
    let (nx, ny, stip_ax, stip_ay, stip_c, next_stipple) = if line_mode == 1 {
        // VK_LINE_RASTERIZATION_MODE_RECTANGULAR: perpendicular rectangle + Euclidean stipple distance.
        let inv_len = 1.0 / len;
        let ux = dx * inv_len;
        let uy = dy * inv_len;
        (
            -uy * half_w,
            ux * half_w,
            ux,
            uy,
            stipple_base - ux * sx0 - uy * sy0,
            stipple_base + len,
        )
    } else if dx.abs() >= dy.abs() {
        // X-major parallelogram / Bresenham line: offset along Y, stipple steps along X.
        let step = if dx >= 0.0 { 1.0f32 } else { -1.0f32 };
        (
            0.0f32,
            half_w,
            step,
            0.0f32,
            stipple_base - step * sx0,
            stipple_base + dx.abs(),
        )
    } else {
        // Y-major parallelogram / Bresenham line: offset along X, stipple steps along Y.
        let step = if dy >= 0.0 { 1.0f32 } else { -1.0f32 };
        (
            half_w,
            0.0f32,
            0.0f32,
            step,
            stipple_base - step * sy0,
            stipple_base + dy.abs(),
        )
    };

    Some((
        ExpandedQuadVerts {
            corners: [
                [sx0 - nx, sy0 - ny, sz0, q0],
                [sx1 - nx, sy1 - ny, sz1, q1],
                [sx1 + nx, sy1 + ny, sz1, q1],
                [sx0 + nx, sy0 + ny, sz0, q0],
            ],
            var_idx: [0, 1, 1, 0],
            endpoint_varyings: [var0, var1],
            is_point: false,
            point_min_x: stip_ax,
            point_min_y: stip_ay,
            point_inv_size: stip_c,
        },
        next_stipple,
    ))
}

/// Clip a line segment against frustum + user clip/cull planes and expand into a thick-line quad.
#[allow(clippy::too_many_arguments)]
pub fn clip_and_expand_line_vulkan(
    v0: &ClipVertex,
    v1: &ClipVertex,
    active_varyings: usize,
    viewport: &Viewport,
    line_width: f32,
    depth_clamp: bool,
    clip_dist_count: usize,
    cull_dist_count: usize,
) -> Option<ExpandedQuadVerts> {
    clip_and_expand_line_vulkan_mode(
        v0,
        v1,
        active_varyings,
        viewport,
        line_width,
        depth_clamp,
        clip_dist_count,
        cull_dist_count,
        0,
        0.0,
    )
    .map(|(q, _)| q)
}

/// Fixed-capacity separate `TriangleSetupPool` with 2-level per-worker 64-entry magazine
/// slot recycling and refcount retirement (decoupled from slim `WaveStatePool`).
pub struct TriangleSetupPool<const CAP: usize> {
    slots: Box<[UnsafeCell<TriangleSetup>; CAP]>,
    free: MagazineIndexPool<CAP>,
}

unsafe impl<const CAP: usize> Send for TriangleSetupPool<CAP> {}
unsafe impl<const CAP: usize> Sync for TriangleSetupPool<CAP> {}

impl<const CAP: usize> TriangleSetupPool<CAP> {
    pub fn new_boxed() -> Self {
        let mut v: Vec<UnsafeCell<TriangleSetup>> = Vec::with_capacity(CAP);
        for _ in 0..CAP {
            v.push(UnsafeCell::new(TriangleSetup::default()));
        }
        let raw = Box::into_raw(v.into_boxed_slice()) as *mut [UnsafeCell<TriangleSetup>; CAP];
        Self {
            slots: unsafe { Box::from_raw(raw) },
            free: MagazineIndexPool::new_boxed(),
        }
    }

    #[inline]
    pub fn alloc(&self) -> Option<u32> {
        self.free.alloc_central()
    }

    #[inline]
    pub fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        self.free.alloc_local(worker_id)
    }

    #[inline]
    pub fn free(&self, idx: u32) {
        self.free.free_central(idx);
    }

    #[inline]
    pub fn free_local(&self, worker_id: usize, idx: u32) {
        self.free.free_local(worker_id, idx);
    }

    #[inline]
    pub fn flush_local(&self, worker_id: usize) {
        self.free.flush_local(worker_id);
    }

    #[inline]
    pub fn free_count(&self) -> usize {
        self.free.approx_free()
    }

    /// Decrement a triangle's refcount; recycles the slot automatically when it reaches 0.
    #[inline]
    pub fn release_ref(&self, idx: u32) {
        let tri = unsafe { &*self.slots[idx as usize].get() };
        if tri.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.free(idx);
        }
    }

    /// Decrement a triangle's refcount and recycle via `worker_id`'s 64-entry local free magazine.
    #[inline]
    pub fn release_ref_local(&self, worker_id: usize, idx: u32) {
        let tri = unsafe { &*self.slots[idx as usize].get() };
        if tri.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.free_local(worker_id, idx);
        }
    }

    /// Decrement a triangle's refcount by `count` (e.g. skipped super-tiles) and recycle locally if 0.
    #[inline]
    pub fn release_refs_local(&self, worker_id: usize, idx: u32, count: u32) {
        if count == 0 {
            return;
        }
        let tri = unsafe { &*self.slots[idx as usize].get() };
        if tri.refcount.fetch_sub(count, Ordering::AcqRel) == count {
            self.free_local(worker_id, idx);
        }
    }

    #[inline]
    pub unsafe fn get_mut(&self, idx: u32) -> &mut TriangleSetup {
        &mut *self.slots[idx as usize].get()
    }

    #[inline]
    pub unsafe fn get(&self, idx: u32) -> &TriangleSetup {
        &*self.slots[idx as usize].get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_order_covers_entire_8x8_tile_once() {
        let mut seen = [[false; 8]; 8];
        for &(qx, qy) in &Z_ORDER_QUAD_OFFSETS {
            for dy in 0..2u8 {
                for dx in 0..2u8 {
                    let x = (qx + dx) as usize;
                    let y = (qy + dy) as usize;
                    assert!(!seen[y][x], "duplicate pixel ({x},{y})");
                    seen[y][x] = true;
                }
            }
        }
        assert!(seen.iter().flatten().all(|&b| b));
    }

    #[test]
    fn quad_coverage_inside_triangle() {
        let v0 = (Fixed28_4::from_f32(0.0), Fixed28_4::from_f32(0.0));
        let v1 = (Fixed28_4::from_f32(0.0), Fixed28_4::from_f32(16.0));
        let v2 = (Fixed28_4::from_f32(16.0), Fixed28_4::from_f32(0.0));
        let edges = [
            EdgeEquation::from_points(v0.0, v0.1, v1.0, v1.1),
            EdgeEquation::from_points(v1.0, v1.1, v2.0, v2.1),
            EdgeEquation::from_points(v2.0, v2.1, v0.0, v0.1),
        ];
        assert_eq!(evaluate_quad_coverage(&edges, 2, 2), 0b1111);
        assert_eq!(evaluate_quad_coverage(&edges, 12, 12), 0b0000);
    }

    #[test]
    fn triangle_setup_perspective_barycentrics_exact() {
        let mut v0 = ClipVertex { pos: [0.0, -0.5, 0.5, 1.0], ..Default::default() };
        let mut v1 = ClipVertex { pos: [-0.5, 0.5, 0.5, 1.0], ..Default::default() };
        let mut v2 = ClipVertex { pos: [0.5, 0.5, 0.5, 1.0], ..Default::default() };
        // Red, Green, Blue at corners
        v0.varyings[0] = 1.0;
        v1.varyings[1] = 1.0;
        v2.varyings[2] = 1.0;

        let vp = Viewport::new(64, 64);
        let scissor = vp.pixel_rect();
        let mut setup = TriangleSetup::default();
        assert!(setup.build(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            3
        ));

        // Centroid at (32.0, 37.333...) should have ~1/3 R, G, B.
        let cx = 32.0f32;
        let cy = (16.0 + 48.0 + 48.0) / 3.0;
        let dx = cx - setup.x0;
        let dy = cy - setup.y0;
        let b1 = dx * setup.db1_dx + dy * setup.db1_dy;
        let b2 = dx * setup.db2_dx + dy * setup.db2_dy;
        let q = setup.q0 + b1 * (setup.q1 - setup.q0) + b2 * (setup.q2 - setup.q0);
        let ii = (b1 * setup.q1) / q;
        let jj = (b2 * setup.q2) / q;
        let r = setup.varyings[0][0] + ii * setup.varyings[0][1] + jj * setup.varyings[0][2];
        let g = setup.varyings[1][0] + ii * setup.varyings[1][1] + jj * setup.varyings[1][2];
        let b = setup.varyings[2][0] + ii * setup.varyings[2][1] + jj * setup.varyings[2][2];
        assert!((r - 1.0 / 3.0).abs() < 1e-3);
        assert!((g - 1.0 / 3.0).abs() < 1e-3);
        assert!((b - 1.0 / 3.0).abs() < 1e-3);
    }

    #[test]
    fn clip_triangle_near_plane() {
        // Triangle partially behind z < 0 plane produces a clipped quad (4 verts -> 2 tris).
        let v0 = ClipVertex { pos: [0.0, 0.0, -0.5, 1.0], ..Default::default() };
        let v1 = ClipVertex { pos: [-0.5, 0.5, 0.5, 1.0], ..Default::default() };
        let v2 = ClipVertex { pos: [0.5, 0.5, 0.5, 1.0], ..Default::default() };
        let mut poly = [ClipVertex::default(); 12];
        let n = clip_triangle_vulkan(&v0, &v1, &v2, 0, &mut poly);
        assert_eq!(n, 4);
        for v in &poly[..n] {
            assert!(v.pos[2] >= -1e-5);
        }
    }

    #[test]
    fn clip_and_cull_distances_clip_and_discard() {
        let mut v0 = ClipVertex { pos: [-0.5, -0.5, 0.5, 1.0], ..Default::default() };
        let mut v1 = ClipVertex { pos: [0.5, -0.5, 0.5, 1.0], ..Default::default() };
        let mut v2 = ClipVertex { pos: [0.5, 0.5, 0.5, 1.0], ..Default::default() };
        v0.clip_dist[0] = -0.5;
        v1.clip_dist[0] = 0.5;
        v2.clip_dist[0] = 0.5;
        v0.varyings[0] = 0.0;
        v1.varyings[0] = 1.0;
        v2.varyings[0] = 1.0;

        let mut poly = [ClipVertex::default(); 16];
        let n = clip_triangle_vulkan_opts(&v0, &v1, &v2, 1, false, 1, 0, &mut poly);
        assert_eq!(n, 4);
        for v in &poly[..n] {
            assert!(v.clip_dist[0] >= -1e-5);
            assert!(v.varyings[0] >= 0.49);
        }

        // CullDistance < 0 on all 3 vertices culls the entire primitive.
        v0.cull_dist[0] = -0.1;
        v1.cull_dist[0] = -0.2;
        v2.cull_dist[0] = -0.3;
        let n_culled = clip_triangle_vulkan_opts(&v0, &v1, &v2, 1, false, 0, 1, &mut poly);
        assert_eq!(n_culled, 0);

        // If at least one vertex has cull_dist >= 0, primitive survives.
        v1.cull_dist[0] = 0.1;
        let n_kept = clip_triangle_vulkan_opts(&v0, &v1, &v2, 1, false, 0, 1, &mut poly);
        assert_eq!(n_kept, 3);
    }

    #[test]
    fn depth_clamp_preserves_beyond_far_plane() {
        let v0 = ClipVertex { pos: [0.0, -0.5, 2.0, 1.0], ..Default::default() };
        let v1 = ClipVertex { pos: [-0.5, 0.5, 2.0, 1.0], ..Default::default() };
        let v2 = ClipVertex { pos: [0.5, 0.5, 2.0, 1.0], ..Default::default() };
        let mut poly = [ClipVertex::default(); 16];
        assert_eq!(
            clip_triangle_vulkan_opts(&v0, &v1, &v2, 0, false, 0, 0, &mut poly),
            0
        );
        assert_eq!(
            clip_triangle_vulkan_opts(&v0, &v1, &v2, 0, true, 0, 0, &mut poly),
            3
        );
    }

    #[test]
    fn point_sprite_expansion_and_point_coord() {
        let v = ClipVertex {
            pos: [0.0, 0.0, 0.5, 1.0],
            point_size: 5.0,
            ..Default::default()
        };
        let vp = Viewport::new(64, 64);
        let quad = expand_point_vulkan(&v, &vp, false, 0, 0).expect("point should expand");
        assert!(quad.is_point);
        assert!((quad.point_inv_size - 0.2).abs() < 1e-5);
        // Center of viewport is (32.0, 32.0) -> point_min is (29.5, 29.5), so (32.0 - 29.5) * 0.2 == 0.5
        let u = (32.0 - quad.point_min_x) * quad.point_inv_size;
        let w = (32.0 - quad.point_min_y) * quad.point_inv_size;
        assert!((u - 0.5).abs() < 1e-4);
        assert!((w - 0.5).abs() < 1e-4);
    }

    #[test]
    fn line_clipping_and_wide_line_expansion() {
        let v0 = ClipVertex { pos: [-0.5, 0.0, -0.5, 1.0], ..Default::default() };
        let v1 = ClipVertex { pos: [0.5, 0.0, 0.5, 1.0], ..Default::default() };
        let vp = Viewport::new(64, 64);
        let quad = clip_and_expand_line_vulkan(&v0, &v1, 0, &vp, 3.0, false, 0, 0)
            .expect("partially visible line should expand");
        assert!(!quad.is_point);
        // Clipped segment spans x in [32..48], y centered at 32 with width 3 -> y in [30.5..33.5]
        let min_y = quad.corners.iter().map(|c| c[1]).fold(f32::INFINITY, f32::min);
        let max_y = quad.corners.iter().map(|c| c[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!((min_y - 30.5).abs() < 1e-3 && (max_y - 33.5).abs() < 1e-3);
    }

    #[test]
    fn line_parallelogram_x_and_y_major() {
        let vp = Viewport::new(64, 64);
        // X-major diagonal: dx=32, dy=16 -> expands strictly in Y by +/- 1.5 (width 3.0)
        let x0 = ClipVertex { pos: [-0.5, -0.25, 0.5, 1.0], ..Default::default() };
        let x1 = ClipVertex { pos: [0.5, 0.25, 0.5, 1.0], ..Default::default() };
        let qx = clip_and_expand_line_vulkan(&x0, &x1, 0, &vp, 3.0, false, 0, 0).unwrap();
        assert!((qx.corners[0][0] - 16.0).abs() < 1e-3);
        assert!((qx.corners[3][0] - 16.0).abs() < 1e-3);
        assert!(((qx.corners[3][1] - qx.corners[0][1]) - 3.0).abs() < 1e-3);

        // Y-major diagonal: dx=16, dy=32 -> expands strictly in X by +/- 1.5 (width 3.0)
        let y0 = ClipVertex { pos: [-0.25, -0.5, 0.5, 1.0], ..Default::default() };
        let y1 = ClipVertex { pos: [0.25, 0.5, 0.5, 1.0], ..Default::default() };
        let qy = clip_and_expand_line_vulkan(&y0, &y1, 0, &vp, 3.0, false, 0, 0).unwrap();
        assert!((qy.corners[0][1] - 16.0).abs() < 1e-3);
        assert!((qy.corners[3][1] - 16.0).abs() < 1e-3);
        assert!(((qy.corners[3][0] - qy.corners[0][0]) - 3.0).abs() < 1e-3);
    }

    #[test]
    fn depth_bias_constant_slope_and_clamp() {
        let v0 = ClipVertex { pos: [-0.5, -0.5, 0.5, 1.0], ..Default::default() };
        let v1 = ClipVertex { pos: [-0.5, 0.5, 0.5, 1.0], ..Default::default() };
        let v2 = ClipVertex { pos: [0.5, 0.5, 0.5, 1.0], ..Default::default() };
        let vp = Viewport::new(64, 64);
        let scissor = vp.pixel_rect();
        let mut s_plain = TriangleSetup::default();
        assert!(s_plain.build_with_opts(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
            &RasterOptions::default(),
        ));
        let mut s_biased = TriangleSetup::default();
        let opts = RasterOptions {
            depth_bias_enable: true,
            depth_bias_constant: 100.0,
            depth_bias_slope: 0.0,
            depth_bias_clamp: 0.001,
            depth_res_r: 1.0 / 65536.0,
            ..Default::default()
        };
        assert!(s_biased.build_with_opts(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
            &opts,
        ));
        let z_plain = s_plain.eval_depth_at(24.5, 36.5);
        let z_biased = s_biased.eval_depth_at(24.5, 36.5);
        // 100 / 65536 = 0.001525 clamped to 0.001
        assert!(((z_biased - z_plain) - 0.001).abs() < 1e-5);
    }

    #[test]
    fn nan_vertex_rejected_and_copy_compact_preserves_active_varyings() {
        let vp = Viewport::new(64, 64);
        let scissor = vp.pixel_rect();
        // NaN clip coordinates must be rejected cleanly (outcode != 0 and precheck None).
        let nan_p = [f32::NAN, 0.0, 0.5, 1.0];
        assert_ne!(clip_outcode(nan_p, false), 0);
        assert!(precheck_triangle(
            nan_p,
            [-0.5, 0.5, 0.5, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
        )
        .is_none());

        // Verify copy_compact_from copies all active varyings and leaves refcount untouched.
        let mut src = TriangleSetup::default();
        let mut v0 = ClipVertex { pos: [-0.5, -0.5, 0.25, 1.0], ..Default::default() };
        let mut v1 = ClipVertex { pos: [-0.5, 0.5, 0.5, 1.0], ..Default::default() };
        let mut v2 = ClipVertex { pos: [0.5, 0.5, 0.75, 1.0], ..Default::default() };
        for i in 0..8 {
            v0.varyings[i] = i as f32 + 0.1;
            v1.varyings[i] = i as f32 + 10.2;
            v2.varyings[i] = i as f32 + 20.3;
        }
        assert!(src.build_with_opts(
            &v0,
            &v1,
            &v2,
            &vp,
            scissor,
            CullMode::None,
            FrontFace::CounterClockwise,
            8,
            &RasterOptions::default(),
        ));
        src.refcount.store(99, core::sync::atomic::Ordering::Relaxed);

        let mut dst = TriangleSetup::default();
        dst.refcount.store(7, core::sync::atomic::Ordering::Relaxed);
        dst.copy_compact_from(&src);
        assert_eq!(dst.refcount.load(core::sync::atomic::Ordering::Relaxed), 7);
        assert_eq!(dst.active_varying_count, 8);
        assert_eq!(dst.bbox, src.bbox);
        assert_eq!(dst.varyings[..8], src.varyings[..8]);
    }

    #[test]
    fn simd_evaluate_tile_8x8_bit_exact_vs_i64_scalar() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        let next_coord = |rng: &mut dyn FnMut() -> u32| -> f32 {
            ((rng() % 512) as f32) * 0.0625 - 8.0
        };
        for iter in 0..2000usize {
            let x0 = next_coord(&mut next_u32);
            let y0 = next_coord(&mut next_u32);
            let x1 = next_coord(&mut next_u32);
            let y1 = next_coord(&mut next_u32);
            let x2 = next_coord(&mut next_u32);
            let y2 = next_coord(&mut next_u32);
            let f0 = (Fixed28_4::from_f32(x0), Fixed28_4::from_f32(y0));
            let f1 = (Fixed28_4::from_f32(x1), Fixed28_4::from_f32(y1));
            let f2 = (Fixed28_4::from_f32(x2), Fixed28_4::from_f32(y2));
            let edges = [
                EdgeEquation::from_points(f0.0, f0.1, f1.0, f1.1),
                EdgeEquation::from_points(f1.0, f1.1, f2.0, f2.1),
                EdgeEquation::from_points(f2.0, f2.1, f0.0, f0.1),
            ];
            let clip = if (iter & 1) == 0 {
                PixelRect { min_x: 0, min_y: 0, max_x: 16, max_y: 16 }
            } else {
                let cx0 = (next_u32() % 9) as i32;
                let cy0 = (next_u32() % 9) as i32;
                let cx1 = cx0 + 1 + (next_u32() % 8) as i32;
                let cy1 = cy0 + 1 + (next_u32() % 8) as i32;
                PixelRect { min_x: cx0, min_y: cy0, max_x: cx1, max_y: cy1 }
            };
            let tile_x = 0;
            let tile_y = 0;
            let simd_res = evaluate_tile_8x8(&edges, clip, tile_x, tile_y);
            let e0 = edges[0].eval_pixel_center(tile_x, tile_y);
            let dx0 = edges[0].a << Fixed28_4::SUBPIXEL_BITS;
            let dy0 = edges[0].b << Fixed28_4::SUBPIXEL_BITS;
            let e1 = edges[1].eval_pixel_center(tile_x, tile_y);
            let dx1 = edges[1].a << Fixed28_4::SUBPIXEL_BITS;
            let dy1 = edges[1].b << Fixed28_4::SUBPIXEL_BITS;
            let e2 = edges[2].eval_pixel_center(tile_x, tile_y);
            let dx2 = edges[2].a << Fixed28_4::SUBPIXEL_BITS;
            let dy2 = edges[2].b << Fixed28_4::SUBPIXEL_BITS;
            let fully = tile_x >= clip.min_x && tile_x + 8 <= clip.max_x
                && tile_y >= clip.min_y && tile_y + 8 <= clip.max_y;
            let ref_res = evaluate_tile_8x8_i64_scalar(
                e0, dx0, dy0, e1, dx1, dy1, e2, dx2, dy2, clip, tile_x, tile_y, fully,
            );
            assert_eq!(simd_res, ref_res, "SIMD mismatch at iter={iter}, clip={clip:?}");
            #[cfg(target_arch = "x86_64")]
            {
                let mut rows = unsafe {
                    eval_rows_8x8_sse2(
                        e0 as i32, dx0 as i32, dy0 as i32, e1 as i32, dx1 as i32, dy1 as i32,
                        e2 as i32, dx2 as i32, dy2 as i32,
                    )
                };
                if !fully {
                    apply_clip_rows(&mut rows, clip, tile_x, tile_y);
                }
                assert_eq!(rows_to_zorder_masks(rows), ref_res, "SSE2 mismatch at iter={iter}");
            }
        }
    }

    #[test]
    fn msaa4_8bit_subpixel_and_custom_locations_simd_bit_exact() {
        // 1. Verify 8-bit subpixel precision distinguishes 1/256th pixel shifts.
        let a = Fixed24_8::from_f32(1.0 + 3.0 / 256.0);
        let b = Fixed24_8::from_f32(1.0 + 4.0 / 256.0);
        assert_eq!(b.0 - a.0, 1);
        assert_eq!(Fixed24_8::SUBPIXEL_BITS, 8);

        // 2. Verify custom 8-bit sample location quantization & centroid selection.
        let custom = SampleLocations::from_f32(
            4,
            &[(0.0, 0.0), (255.0 / 256.0, 0.25), (0.5, 0.75), (0.125, 0.875)],
        );
        assert_eq!(custom.offsets_q8, [(0, 0), (255, 64), (128, 192), (32, 224)]);
        assert_eq!(SampleLocations::STANDARD_4X.centroid_offset_f32(0xF), (0.5, 0.5));
        assert_eq!(
            custom.centroid_offset_f32(0xF),
            (
                0.25 * (0.0 + 255.0 / 256.0 + 0.5 + 0.125),
                0.25 * (0.0 + 0.25 + 0.75 + 0.875)
            )
        );
        assert_eq!(custom.centroid_offset_f32(0b0100), (0.5, 0.75));
        assert_eq!(custom.centroid_offset_f32(0b1010), (255.0 / 256.0, 0.25));

        // 3. Fuzz 2,000 random triangles (standard 4× + custom 8-bit sample locations + clipped tiles)
        //    verifying SIMD `evaluate_tile_8x8_msaa4` is bit-exact against `evaluate_tile_8x8_msaa4_i64_scalar`.
        let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_u32 = || -> u32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        let next_coord = |rng: &mut dyn FnMut() -> u32| -> f32 {
            ((rng() % 8192) as f32) * (1.0 / 256.0) - 8.0
        };
        for iter in 0..2000usize {
            let f0 = (
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
            );
            let f1 = (
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
            );
            let f2 = (
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
                Fixed24_8::from_f32(next_coord(&mut next_u32)),
            );
            let edges = [
                EdgeEquation::from_points(f0.0, f0.1, f1.0, f1.1),
                EdgeEquation::from_points(f1.0, f1.1, f2.0, f2.1),
                EdgeEquation::from_points(f2.0, f2.1, f0.0, f0.1),
            ];
            let samples = if (iter & 1) == 0 {
                SampleLocations::STANDARD_4X
            } else {
                let mut coords = [(0.0f32, 0.0f32); 4];
                for c in &mut coords {
                    c.0 = (next_u32() % 256) as f32 / 256.0;
                    c.1 = (next_u32() % 256) as f32 / 256.0;
                }
                SampleLocations::from_f32(4, &coords)
            };
            let clip = if (iter % 3) != 0 {
                PixelRect { min_x: 0, min_y: 0, max_x: 16, max_y: 16 }
            } else {
                let cx0 = (next_u32() % 9) as i32;
                let cy0 = (next_u32() % 9) as i32;
                let cx1 = cx0 + 1 + (next_u32() % 8) as i32;
                let cy1 = cy0 + 1 + (next_u32() % 8) as i32;
                PixelRect { min_x: cx0, min_y: cy0, max_x: cx1, max_y: cy1 }
            };
            let tile_x = 0;
            let tile_y = 0;
            let got = evaluate_tile_8x8_msaa4(&edges, clip, tile_x, tile_y, &samples);

            let mut e_orig = [0i64; 3];
            let mut dx = [0i64; 3];
            let mut dy = [0i64; 3];
            let mut s_off = [[0i64; 4]; 3];
            for k in 0..3 {
                e_orig[k] = edges[k].eval_pixel_origin(tile_x, tile_y);
                dx[k] = edges[k].a << Fixed24_8::SUBPIXEL_BITS;
                dy[k] = edges[k].b << Fixed24_8::SUBPIXEL_BITS;
                for s in 0..4 {
                    let (sx, sy) = samples.offsets_q8[s];
                    s_off[k][s] = edges[k].a * (sx as i64) + edges[k].b * (sy as i64);
                }
            }
            let fully = tile_x >= clip.min_x && tile_x + 8 <= clip.max_x
                && tile_y >= clip.min_y && tile_y + 8 <= clip.max_y;
            let expected = evaluate_tile_8x8_msaa4_i64_scalar(
                e_orig, dx, dy, s_off, clip, tile_x, tile_y, fully,
            );
            assert_eq!(got, expected, "MSAA4 SIMD mismatch at iter={iter}");

            // Check supertile consistency: if Reject, tile (0,0) must be empty; if Full, must be Full.
            let st_clip = if (iter % 3) != 0 {
                PixelRect { min_x: 0, min_y: 0, max_x: 64, max_y: 64 }
            } else {
                clip
            };
            let st_cov = evaluate_supertile_64x64_generic::<true>(&edges, st_clip, 0, 0, &samples);
            match st_cov {
                SuperTileCover::Reject => assert_eq!(got.live_mask, 0, "False Reject at iter={iter}"),
                SuperTileCover::Full => assert_eq!(got, TileEvalMsaa4::FULL, "False Full at iter={iter}"),
                SuperTileCover::Partial => {}
            }
        }
    }

    #[test]
    fn pretransform_wave_matches_precheck_bit_for_bit() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let next_u32 = |s: &mut u64| -> u32 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            *s as u32
        };
        let next_f32 = |s: &mut u64, lo: f32, hi: f32| -> f32 {
            let t = (next_u32(s) as f32) * (1.0 / (u32::MAX as f32));
            lo + t * (hi - lo)
        };

        let culls = [CullMode::None, CullMode::Front, CullMode::Back, CullMode::FrontAndBack];
        let faces = [FrontFace::CounterClockwise, FrontFace::Clockwise];

        for case in 0..40usize {
            let depth_clamp = (case & 1) != 0;
            let neg1_to_1 = (case & 2) != 0;
            let lanes = if case < 8 {
                64
            } else {
                3 + (case % 61)
            };
            let vp = Viewport {
                x: if (case & 4) != 0 { -17.25 } else { 0.0 },
                y: if (case & 8) != 0 { 13.5 } else { 0.0 },
                width: 900.0,
                height: if (case & 16) != 0 { -600.0 } else { 600.0 },
                min_depth: 0.0,
                max_depth: 1.0,
                negative_one_to_one: neg1_to_1,
            };
            let clip_rect = PixelRect {
                min_x: 10,
                min_y: 20,
                max_x: 880,
                max_y: 580,
            };

            let mut out_pos = [0.0f32; 256];
            for l in 0..lanes {
                let kind = next_u32(&mut seed) % 12;
                let (x, y, z, w) = match kind {
                    0 => (next_f32(&mut seed, -2.0, 2.0), next_f32(&mut seed, -2.0, 2.0), next_f32(&mut seed, -1.5, 1.5), 0.0),
                    1 => (next_f32(&mut seed, -2.0, 2.0), next_f32(&mut seed, -2.0, 2.0), next_f32(&mut seed, -1.5, 1.5), -1.0),
                    2 => (f32::NAN, 0.0, 0.5, 1.0),
                    3 => (f32::INFINITY, 0.0, 0.5, 1.0),
                    4 => (next_f32(&mut seed, -1.4, 1.4), next_f32(&mut seed, -1.4, 1.4), next_f32(&mut seed, -0.5, 1.4), next_f32(&mut seed, 0.5, 2.0)),
                    _ => {
                        let w = next_f32(&mut seed, 0.25, 4.0);
                        let x = next_f32(&mut seed, -0.99, 0.99) * w;
                        let y = next_f32(&mut seed, -0.99, 0.99) * w;
                        let z = next_f32(&mut seed, if neg1_to_1 { -0.99 } else { 0.01 }, 0.99) * w;
                        (x, y, z, w)
                    }
                };
                out_pos[l] = x;
                out_pos[64 + l] = y;
                out_pos[128 + l] = z;
                out_pos[192 + l] = w;
            }
            // Poison inactive tail lanes with NaN to ensure inactive lanes never corrupt active ones.
            for l in lanes..64 {
                out_pos[l] = f32::NAN;
                out_pos[64 + l] = f32::NAN;
                out_pos[128 + l] = f32::NAN;
                out_pos[192 + l] = 0.0;
            }

            let mut pw = PretransformedWave::default();
            pretransform_wave_soa(&out_pos, lanes, &vp, depth_clamp, neg1_to_1, &mut pw);

            for l in 0..lanes {
                let p = [out_pos[l], out_pos[64 + l], out_pos[128 + l], out_pos[192 + l]];
                let expected_oc = clip_outcode_opts(p, depth_clamp, neg1_to_1);
                assert_eq!(pw.oc[l], expected_oc, "outcode mismatch case={case} lane={l}");
            }

            for t in 0..lanes.saturating_sub(2) {
                let (l0, l1, l2) = (t, t + 1, t + 2);
                if (pw.oc[l0] | pw.oc[l1] | pw.oc[l2]) != 0 {
                    continue;
                }
                let p0 = [out_pos[l0], out_pos[64 + l0], out_pos[128 + l0], out_pos[192 + l0]];
                let p1 = [out_pos[l1], out_pos[64 + l1], out_pos[128 + l1], out_pos[192 + l1]];
                let p2 = [out_pos[l2], out_pos[64 + l2], out_pos[128 + l2], out_pos[192 + l2]];
                for &cull in &culls {
                    for &face in &faces {
                        let ref_pre = precheck_triangle(p0, p1, p2, &vp, clip_rect, cull, face);
                        let got_pre = precheck_triangle_from_wave(&pw, l0, l1, l2, clip_rect, cull, face);
                        match (ref_pre, got_pre) {
                            (None, None) => {}
                            (Some(a), Some(b)) => {
                                assert_eq!(a.fx0, b.fx0);
                                assert_eq!(a.fy0, b.fy0);
                                assert_eq!(a.fx1, b.fx1);
                                assert_eq!(a.fy1, b.fy1);
                                assert_eq!(a.fx2, b.fx2);
                                assert_eq!(a.fy2, b.fy2);
                                assert_eq!(a.x0.to_bits(), b.x0.to_bits());
                                assert_eq!(a.y0.to_bits(), b.y0.to_bits());
                                assert_eq!(a.z0.to_bits(), b.z0.to_bits());
                                assert_eq!(a.x1.to_bits(), b.x1.to_bits());
                                assert_eq!(a.y1.to_bits(), b.y1.to_bits());
                                assert_eq!(a.z1.to_bits(), b.z1.to_bits());
                                assert_eq!(a.x2.to_bits(), b.x2.to_bits());
                                assert_eq!(a.y2.to_bits(), b.y2.to_bits());
                                assert_eq!(a.z2.to_bits(), b.z2.to_bits());
                                assert_eq!(a.q0.to_bits(), b.q0.to_bits());
                                assert_eq!(a.q1.to_bits(), b.q1.to_bits());
                                assert_eq!(a.q2.to_bits(), b.q2.to_bits());
                                assert_eq!(a.det.to_bits(), b.det.to_bits());
                                assert_eq!(a.bbox, b.bbox);
                                assert_eq!(a.is_front, b.is_front);
                                assert_eq!(a.swapped_12, b.swapped_12);
                            }
                            _ => panic!("PrecheckedTri Some/None mismatch case={case} t={t} cull={cull:?} face={face:?}"),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_coords_i128_edge_and_det_no_overflow() {
        let vp = Viewport {
            x: 0.0,
            y: 0.0,
            width: 32000.0,
            height: 32000.0,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        };
        let clip_rect = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 32000,
            max_y: 32000,
        };
        let mut v0 = ClipVertex::default();
        let mut v1 = ClipVertex::default();
        let mut v2 = ClipVertex::default();
        v0.pos = [-1.0, -1.0, 0.5, 1.0];
        v1.pos = [1.0, -1.0, 0.5, 1.0];
        v2.pos = [-1.0, 1.0, 0.5, 1.0];
        let mut setup = TriangleSetup::default();
        assert!(setup.build(
            &v0,
            &v1,
            &v2,
            &vp,
            clip_rect,
            CullMode::None,
            FrontFace::CounterClockwise,
            0,
        ));
        assert!(setup.db1_dx.is_finite() && setup.db2_dy.is_finite());
        assert_eq!(setup.is_line, 0);
    }

    #[test]
    fn clip_triangle_flat_nopersp_and_many_clip_planes() {
        let mut v0 = ClipVertex::default();
        let mut v1 = ClipVertex::default();
        let mut v2 = ClipVertex::default();
        v0.pos = [0.0, 0.0, 0.5, 1.0];
        v1.pos = [6.0, 0.0, 1.5, 3.0];
        v2.pos = [0.0, 0.5, 0.5, 1.0];
        v0.varyings[0] = 0.0;
        v1.varyings[0] = 10.0;
        v2.varyings[0] = 0.0;
        v0.varyings[1] = 42.0;
        v1.varyings[1] = 99.0;
        v2.varyings[1] = 77.0;
        v0.varyings[2] = 0.0;
        v1.varyings[2] = 10.0;
        v2.varyings[2] = 0.0;
        for k in 0..8 {
            v0.clip_dist[k] = 0.5;
            v1.clip_dist[k] = 0.5;
            v2.clip_dist[k] = 0.5;
        }
        v0.clip_dist[0] = -0.1;
        v1.clip_dist[0] = 0.4;
        v2.clip_dist[0] = 0.4;

        let mut poly = [ClipVertex::default(); MAX_CLIP_POLY_VERTS];
        let n = clip_triangle_vulkan_with_interp(
            &v0,
            &v1,
            &v2,
            3,
            false,
            false,
            8,
            0,
            1u64 << 1,
            1u64 << 2,
            &mut poly,
        );
        assert!(n >= 4 && n <= MAX_CLIP_POLY_VERTS, "got {n} clipped vertices");
        for i in 0..n {
            assert_eq!(poly[i].varyings[1], 42.0, "flat varying corrupted at vertex {i}");
        }
        let clipped_v = poly[..n]
            .iter()
            .find(|v| (v.pos[0] - v.pos[3]).abs() < 1e-4 && v.pos[1].abs() < 1e-4)
            .expect("expected clipped edge vertex on +X plane");
        assert!((clipped_v.varyings[0] - 2.5).abs() < 1e-3, "smooth={}", clipped_v.varyings[0]);
        assert!((clipped_v.varyings[2] - 5.0).abs() < 1e-3, "nopersp={}", clipped_v.varyings[2]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_pretransform_wave_soa_matches_scalar_bit_exact() {
        let vp = Viewport {
            x: 10.0,
            y: 20.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        };
        let mut pos = [0.0f32; 256];
        for i in 0..64usize {
            let t = (i as f32) * 0.031 - 0.9;
            pos[i] = t * 1.1;
            pos[64 + i] = -t * 0.85;
            pos[128 + i] = (i as f32) * 0.015;
            pos[192 + i] = 1.0 + (i as f32) * 0.05;
        }
        // Inject clipped, w <= 0, NaN, and Inf vertices
        pos[192 + 5] = 0.0;
        pos[192 + 6] = -1.0;
        pos[7] = f32::NAN;
        pos[64 + 8] = f32::INFINITY;
        pos[9] = 2.5; // outside +X
        pos[128 + 10] = -0.1; // outside z < 0

        for depth_clamp in [false, true] {
            for neg1 in [false, true] {
                let mut wave = PretransformedWave::default();
                pretransform_wave_soa(&pos, 64, &vp, depth_clamp, neg1, &mut wave);
                let half_w = 0.5 * vp.width;
                let half_h = 0.5 * vp.height;
                let cx = vp.x + half_w;
                let cy = vp.y + half_h;
                let (z_bias, z_scale) = vp.ndc_z_bias_scale();
                for i in 0..64usize {
                    let p = [pos[i], pos[64 + i], pos[128 + i], pos[192 + i]];
                    let oc = clip_outcode_opts(p, depth_clamp, neg1);
                    assert_eq!(wave.oc[i], oc, "oc mismatch at i={i} dc={depth_clamp} n1={neg1}");
                    if oc == 0 {
                        let q = 1.0 / p[3];
                        let fx = Fixed24_8::from_f32(cx + p[0] * q * half_w);
                        let fy = Fixed24_8::from_f32(cy + p[1] * q * half_h);
                        let z = z_bias + p[2] * q * z_scale;
                        assert_eq!(wave.fx[i], fx, "fx mismatch at i={i}");
                        assert_eq!(wave.fy[i], fy, "fy mismatch at i={i}");
                        assert_eq!(wave.z[i].to_bits(), z.to_bits(), "z mismatch at i={i}");
                        assert_eq!(wave.q[i].to_bits(), q.to_bits(), "q mismatch at i={i}");
                    }
                }
            }
        }
    }
}
