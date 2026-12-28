//! The H.265 reconstruction kernels: what one work item does to the samples
//! of a picture, and the commands it reads.
//!
//! The same file is built natively (for [`HostDevice`] and the tests) and
//! by rivet's `cuda-kernels` crate for an NVIDIA card, so it is `core` only
//! and names nothing outside itself. No item of a launch depends on another
//! item of the same launch.
//!
//! Clause numbers are ITU-T H.265's.
//!
//! [`HostDevice`]: https://docs.rs/rivet-h26x

use core::mem::MaybeUninit;

// ----------------------------------------------------------------------
// What the kernels read
// ----------------------------------------------------------------------

/// The samples of a reference picture: one address per component.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcRef {
    /// Y, Cb, Cr.
    pub planes: [*const u16; 3],
}

/// The parameter block of the kernels that work on a picture.
///
/// Samples are `u16` whatever the bit depth; planes have no padding, the
/// stride is the width.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcPicture {
    /// The picture being reconstructed (deblocking works in place).
    pub recon: [*mut u16; 3],
    /// Where SAO writes the finished picture.
    pub output: [*mut u16; 3],
    /// The reference pictures [`HevcInter::refs`] names.
    pub refs: *const HevcRef,
    /// Inter prediction blocks.
    pub inter: *const HevcInter,
    /// Explicit weights ([`HevcInter::weight`]).
    pub weights: *const HevcWeight,
    /// Residual blocks.
    pub blocks: *const HevcBlock,
    /// Which block an item of [`hevc_blocks`] / [`hevc_cross`] does.
    pub order: *const u32,
    /// The blocks' coefficients.
    pub coeffs: *const i16,
    /// Intra prediction blocks.
    pub intra: *const HevcIntra,
    /// Deblocking edge segments.
    pub edges: *const HevcEdge,
    /// SAO parameters per CTB, raster order.
    pub sao: *const HevcSao,
    /// Per 4x4 luma block, raster order: nonzero = SAO leaves it alone.
    /// Null when no block is.
    pub exempt: *const u8,
    /// Per component.
    pub width: [u32; 3],
    /// Per component.
    pub height: [u32; 3],
    /// Per component.
    pub bit_depth: [u32; 3],
    /// 1 (4:0:0) or 3.
    pub components: u32,
    /// log2 of the horizontal chroma subsampling.
    pub chroma_shift_x: u32,
    /// log2 of the vertical chroma subsampling.
    pub chroma_shift_y: u32,
    /// `CtbLog2SizeY`.
    pub log2_ctb: u32,
    /// CTBs per row.
    pub ctbs_wide: u32,
}

/// [`HevcInter::refs`]: the list is not used.
pub const NO_REF: u8 = 0xFF;

/// One inter prediction block, at most 16x16 luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcInter {
    /// Luma position.
    pub x: u16,
    /// Luma position.
    pub y: u16,
    /// Luma size.
    pub w: u8,
    /// Luma size.
    pub h: u8,
    /// Per list: an index into [`HevcPicture::refs`], or [`NO_REF`].
    pub refs: [u8; 2],
    /// Per list: the motion vector (x, y), quarter luma samples.
    pub mv: [[i16; 2]; 2],
    /// 0 = default weighting, else 1 + an index into
    /// [`HevcPicture::weights`].
    pub weight: u32,
}

/// Explicit weights of a pair of references, per component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcWeight {
    /// `log2WD`.
    pub log2_wd: [i32; 3],
    /// Per component, per list.
    pub weight: [[i32; 2]; 3],
    /// Per component, per list, at the component's bit depth.
    pub offset: [[i32; 2]; 3],
}

/// [`HevcBlock::kind`]: inverse DCT (8.6.4.2).
pub const DCT: u8 = 0;
/// [`HevcBlock::kind`]: inverse 4x4 DST.
pub const DST: u8 = 1;
/// [`HevcBlock::kind`]: the coefficients are the residual
/// (`cu_transquant_bypass_flag`).
pub const BYPASS: u8 = 2;
/// [`HevcBlock::kind`]: transform skip.
pub const SKIP: u8 = 3;
/// [`HevcBlock::kind`]: the values are the samples (`pcm_flag`).
pub const PCM: u8 = 4;
/// [`HevcBlock::kind`]: no coefficients (a residual predicted from luma's
/// alone).
pub const NOTHING: u8 = 5;

/// [`HevcBlock::flags`]: rotate a [`BYPASS`] / [`SKIP`] block by 180 degrees.
pub const ROTATE: u8 = 1;
/// [`HevcBlock::flags`]: accumulate the residual along rows (RDPCM).
pub const RDPCM_H: u8 = 2;
/// [`HevcBlock::flags`]: accumulate the residual down columns.
pub const RDPCM_V: u8 = 4;

/// [`HevcBlock::luma`], [`HevcIntra::block`]: no block.
pub const NO_BLOCK: u32 = u32::MAX;

/// One transform block's residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcBlock {
    /// The first coefficient: `rows` rows of `cols`, scaled (8.6.3), the
    /// rest of the block being zero.
    pub coeffs: u32,
    /// The luma block whose residual is scaled and added (cross-component
    /// prediction, 7.3.8.12), or [`NO_BLOCK`].
    pub luma: u32,
    /// Position in the component's samples.
    pub x: u16,
    /// Position in the component's samples.
    pub y: u16,
    /// log2 of the size, 2 to 5.
    pub log2: u8,
    /// Component.
    pub comp: u8,
    /// [`DCT`] ... [`NOTHING`].
    pub kind: u8,
    /// [`ROTATE`], [`RDPCM_H`], [`RDPCM_V`].
    pub flags: u8,
    /// Columns that hold coefficients.
    pub cols: u8,
    /// Rows that hold coefficients.
    pub rows: u8,
    /// `ResScaleVal`.
    pub res_scale: i8,
    /// Unused.
    pub spare: u8,
}

/// [`HevcIntra::flags`]: the corner sample is available.
pub const CORNER: u8 = 1;
/// [`HevcIntra::flags`]: the reference samples may be smoothed.
pub const SMOOTH: u8 = 2;
/// [`HevcIntra::flags`]: DC, horizontal and vertical smooth the block's edge.
pub const BOUNDARY: u8 = 4;
/// [`HevcIntra::flags`]: `strong_intra_smoothing_enabled_flag` applies.
pub const STRONG: u8 = 8;
/// [`HevcIntra::flags`]: [`HevcIntra::block`] is for [`hevc_cross`], which
/// runs afterwards.
pub const CROSS: u8 = 16;

/// One intra predicted transform block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcIntra {
    /// Position in the component's samples.
    pub x: u16,
    /// Position in the component's samples.
    pub y: u16,
    /// Bit `i`: the left neighbours of the `i`-th 4 luma rows (the left and
    /// the below-left block) are available.
    pub left: u32,
    /// Bit `i`: the upper neighbours of the `i`-th 4 luma columns are.
    pub top: u32,
    /// The residual, or [`NO_BLOCK`].
    pub block: u32,
    /// log2 of the size, 2 to 5.
    pub log2: u8,
    /// Component.
    pub comp: u8,
    /// 0 planar, 1 DC, 2 to 34 angular.
    pub mode: u8,
    /// [`CORNER`] ... [`CROSS`].
    pub flags: u8,
}

/// [`HevcEdge::flags`]: a horizontal edge (else vertical).
pub const HORIZONTAL: u8 = 1;
/// [`HevcEdge::flags`]: leave the left / upper side alone.
pub const KEEP_P: u8 = 2;
/// [`HevcEdge::flags`]: leave the right / lower side alone.
pub const KEEP_Q: u8 = 4;

/// One segment of a deblocking edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcEdge {
    /// The first sample on the right / lower side, in the component's samples.
    pub x: u16,
    /// See `x`.
    pub y: u16,
    /// Luma only.
    pub beta: u16,
    /// `tC`.
    pub tc: u16,
    /// Component.
    pub comp: u8,
    /// [`HORIZONTAL`], [`KEEP_P`], [`KEEP_Q`].
    pub flags: u8,
    /// Lines along the edge (4 for luma).
    pub lines: u8,
    /// Unused.
    pub spare: u8,
}

/// The SAO parameters of one CTB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcSao {
    /// Per component: 0 off, 1 band, 2 edge.
    pub kind: [u8; 3],
    /// Per component: the band position or the edge class.
    pub class: [u8; 3],
    /// Bit `3 * (dy + 1) + dx + 1`: the CTB at that distance may be read.
    pub usable: u16,
    /// `SaoOffsetVal[1..=4]` per component.
    pub offsets: [[i16; 4]; 3],
}

/// The parameter block of [`hevc_fill`].
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcFill {
    /// The samples.
    pub samples: *mut u16,
    /// How many.
    pub count: u32,
    /// What to set them to.
    pub value: u32,
}

/// The samples one item of [`hevc_fill`] sets.
pub const FILL_SAMPLES: u32 = 256;

/// The parameter block of [`hevc_pack`].
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcPack {
    /// Per component: the first sample inside the cropping window.
    pub src: [*const u16; 3],
    /// The packed picture: the planes one after the other.
    pub dst: *mut u8,
    /// Per component.
    pub stride: [u32; 3],
    /// Per component; 0 when there is none.
    pub width: [u32; 3],
    /// Per component.
    pub height: [u32; 3],
    /// Bytes per sample in the packed picture, 1 or 2.
    pub bytes: u32,
}

/// The samples of a row one item of [`hevc_pack`] copies.
pub const PACK_SAMPLES: u32 = 64;

// ----------------------------------------------------------------------
// Tables
// ----------------------------------------------------------------------

/// Luma filter taps by quarter-sample phase (Table 8-11).
static LUMA_TAPS: [[i8; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// Chroma filter taps by eighth-sample phase (Table 8-12).
static CHROMA_TAPS: [[i8; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// The DST matrix (8.6.4.2).
static DST4: [[i8; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

/// `intraPredAngle` of modes 2 to 34 (Table 8-5).
static ANGLE: [i8; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// `invAngle` of modes 11 to 25 (Table 8-6).
static INVERSE_ANGLE: [i16; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096,
];

/// The DCT matrix (8.6.4.2).
#[rustfmt::skip]
static DCT32: [[i8; 32]; 32] = [
    [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    [90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4, -4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90],
    [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90, -90, -87, -80, -70, -57, -43, -25, -9, 9, 25, 43, 57, 70, 80, 87, 90],
    [90, 82, 67, 46, 22, -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13, 13, 38, 61, 78, 88, 90, 85, 73, 54, 31, 4, -22, -46, -67, -82, -90],
    [89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89, 89, 75, 50, 18, -18, -50, -75, -89, -89, -75, -50, -18, 18, 50, 75, 89],
    [88, 67, 31, -13, -54, -82, -90, -78, -46, -4, 38, 73, 90, 85, 61, 22, -22, -61, -85, -90, -73, -38, 4, 46, 78, 90, 82, 54, 13, -31, -67, -88],
    [87, 57, 9, -43, -80, -90, -70, -25, 25, 70, 90, 80, 43, -9, -57, -87, -87, -57, -9, 43, 80, 90, 70, 25, -25, -70, -90, -80, -43, 9, 57, 87],
    [85, 46, -13, -67, -90, -73, -22, 38, 82, 88, 54, -4, -61, -90, -78, -31, 31, 78, 90, 61, 4, -54, -88, -82, -38, 22, 73, 90, 67, 13, -46, -85],
    [83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83, 83, 36, -36, -83, -83, -36, 36, 83],
    [82, 22, -54, -90, -61, 13, 78, 85, 31, -46, -90, -67, 4, 73, 88, 38, -38, -88, -73, -4, 67, 90, 46, -31, -85, -78, -13, 61, 90, 54, -22, -82],
    [80, 9, -70, -87, -25, 57, 90, 43, -43, -90, -57, 25, 87, 70, -9, -80, -80, -9, 70, 87, 25, -57, -90, -43, 43, 90, 57, -25, -87, -70, 9, 80],
    [78, -4, -82, -73, 13, 85, 67, -22, -88, -61, 31, 90, 54, -38, -90, -46, 46, 90, 38, -54, -90, -31, 61, 88, 22, -67, -85, -13, 73, 82, 4, -78],
    [75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75, 75, -18, -89, -50, 50, 89, 18, -75, -75, 18, 89, 50, -50, -89, -18, 75],
    [73, -31, -90, -22, 78, 67, -38, -90, -13, 82, 61, -46, -88, -4, 85, 54, -54, -85, 4, 88, 46, -61, -82, 13, 90, 38, -67, -78, 22, 90, 31, -73],
    [70, -43, -87, 9, 90, 25, -80, -57, 57, 80, -25, -90, -9, 87, 43, -70, -70, 43, 87, -9, -90, -25, 80, 57, -57, -80, 25, 90, 9, -87, -43, 70],
    [67, -54, -78, 38, 85, -22, -90, 4, 90, 13, -88, -31, 82, 46, -73, -61, 61, 73, -46, -82, 31, 88, -13, -90, -4, 90, 22, -85, -38, 78, 54, -67],
    [64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64, 64, -64, -64, 64],
    [61, -73, -46, 82, 31, -88, -13, 90, -4, -90, 22, 85, -38, -78, 54, 67, -67, -54, 78, 38, -85, -22, 90, 4, -90, 13, 88, -31, -82, 46, 73, -61],
    [57, -80, -25, 90, -9, -87, 43, 70, -70, -43, 87, 9, -90, 25, 80, -57, -57, 80, 25, -90, 9, 87, -43, -70, 70, 43, -87, -9, 90, -25, -80, 57],
    [54, -85, -4, 88, -46, -61, 82, 13, -90, 38, 67, -78, -22, 90, -31, -73, 73, 31, -90, 22, 78, -67, -38, 90, -13, -82, 61, 46, -88, 4, 85, -54],
    [50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50, 50, -89, 18, 75, -75, -18, 89, -50, -50, 89, -18, -75, 75, 18, -89, 50],
    [46, -90, 38, 54, -90, 31, 61, -88, 22, 67, -85, 13, 73, -82, 4, 78, -78, -4, 82, -73, -13, 85, -67, -22, 88, -61, -31, 90, -54, -38, 90, -46],
    [43, -90, 57, 25, -87, 70, 9, -80, 80, -9, -70, 87, -25, -57, 90, -43, -43, 90, -57, -25, 87, -70, -9, 80, -80, 9, 70, -87, 25, 57, -90, 43],
    [38, -88, 73, -4, -67, 90, -46, -31, 85, -78, 13, 61, -90, 54, 22, -82, 82, -22, -54, 90, -61, -13, 78, -85, 31, 46, -90, 67, 4, -73, 88, -38],
    [36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36, 36, -83, 83, -36, -36, 83, -83, 36],
    [31, -78, 90, -61, 4, 54, -88, 82, -38, -22, 73, -90, 67, -13, -46, 85, -85, 46, 13, -67, 90, -73, 22, 38, -82, 88, -54, -4, 61, -90, 78, -31],
    [25, -70, 90, -80, 43, 9, -57, 87, -87, 57, -9, -43, 80, -90, 70, -25, -25, 70, -90, 80, -43, -9, 57, -87, 87, -57, 9, 43, -80, 90, -70, 25],
    [22, -61, 85, -90, 73, -38, -4, 46, -78, 90, -82, 54, -13, -31, 67, -88, 88, -67, 31, 13, -54, 82, -90, 78, -46, 4, 38, -73, 90, -85, 61, -22],
    [18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18, 18, -50, 75, -89, 89, -75, 50, -18, -18, 50, -75, 89, -89, 75, -50, 18],
    [13, -38, 61, -78, 88, -90, 85, -73, 54, -31, 4, 22, -46, 67, -82, 90, -90, 82, -67, 46, -22, -4, 31, -54, 73, -85, 90, -88, 78, -61, 38, -13],
    [9, -25, 43, -57, 70, -80, 87, -90, 90, -87, 80, -70, 57, -43, 25, -9, -9, 25, -43, 57, -70, 80, -87, 90, -90, 87, -80, 70, -57, 43, -25, 9],
    [4, -13, 22, -31, 38, -46, 54, -61, 67, -73, 78, -82, 85, -88, 90, -90, 90, -90, 88, -85, 82, -78, 73, -67, 61, -54, 46, -38, 31, -22, 13, -4],
];

// ----------------------------------------------------------------------
// Small things
// ----------------------------------------------------------------------

/// `Clip3(lo, hi, v)`, without `Ord::clamp`'s check of `lo <= hi` (whose
/// panic would come along to the device).
#[inline(always)]
fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
fn clip16(v: i32) -> i16 {
    clip3(-32768, 32767, v) as i16
}

#[inline(always)]
fn abs(v: i32) -> i32 {
    if v < 0 { -v } else { v }
}

#[inline(always)]
fn sign(v: i32) -> i32 {
    (v > 0) as i32 - (v < 0) as i32
}

/// The chroma subsampling shifts of component `comp`.
#[inline(always)]
fn shifts(p: &HevcPicture, comp: usize) -> (u32, u32) {
    if comp == 0 {
        (0, 0)
    } else {
        (p.chroma_shift_x, p.chroma_shift_y)
    }
}

// SAFETY of the accessors below: `comp` is 0 to 2, from a command.
#[inline(always)]
unsafe fn recon_at(p: &HevcPicture, comp: usize, x: usize, y: usize) -> *mut u16 {
    unsafe {
        let stride = *p.width.get_unchecked(comp) as usize;
        p.recon.get_unchecked(comp).add(y * stride + x)
    }
}

#[inline(always)]
unsafe fn depth_of(p: &HevcPicture, comp: usize) -> i32 {
    unsafe { *p.bit_depth.get_unchecked(comp) as i32 }
}

// ----------------------------------------------------------------------
// Inter prediction (8.5.3.3)
// ----------------------------------------------------------------------

/// The widest block of [`HevcInter`].
const CELL: usize = 16;

/// The `w` x `h` prediction samples (14 bits) of one component from one
/// reference: the block at (`x`, `y`) whole samples, `TAPS`-tap filters
/// `fx` / `fy` (null = whole-sample position). References outside the
/// picture read its nearest sample.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn interpolate<const TAPS: usize>(
    plane: *const u16,
    plane_w: i32,
    plane_h: i32,
    x: i32,
    y: i32,
    fx: *const i8,
    fy: *const i8,
    w: usize,
    h: usize,
    depth: i32,
    out: *mut i16,
) {
    let shift1 = depth - 8;
    let reach = TAPS as i32 / 2 - 1;
    unsafe {
        let row = |y: i32| plane.offset(clip3(0, plane_h - 1, y) as isize * plane_w as isize);
        let at = |row: *const u16, x: i32| *row.offset(clip3(0, plane_w - 1, x) as isize) as i32;
        if fy.is_null() {
            let mut j = 0;
            while j < h {
                let r = row(y + j as i32);
                let mut i = 0;
                while i < w {
                    let xi = x + i as i32;
                    *out.add(j * CELL + i) = if fx.is_null() {
                        at(r, xi) << (14 - depth)
                    } else {
                        let mut s = 0;
                        let mut k = 0;
                        while k < TAPS {
                            s += *fx.add(k) as i32 * at(r, xi + k as i32 - reach);
                            k += 1;
                        }
                        s >> shift1
                    } as i16;
                    i += 1;
                }
                j += 1;
            }
            return;
        }
        // Rows first (the block's and TAPS - 1 around them), then columns.
        let mut tmp = MaybeUninit::<[i16; (CELL + 7) * CELL]>::uninit();
        let tmp = tmp.as_mut_ptr().cast::<i16>();
        let two = !fx.is_null();
        let mut j = 0;
        while j < h + TAPS - 1 {
            let r = row(y + j as i32 - reach);
            let mut i = 0;
            while i < w {
                let xi = x + i as i32;
                // One-dimensional: the samples themselves, which fit (12 bits).
                *tmp.add(j * CELL + i) = if two {
                    let mut s = 0;
                    let mut k = 0;
                    while k < TAPS {
                        s += *fx.add(k) as i32 * at(r, xi + k as i32 - reach);
                        k += 1;
                    }
                    s >> shift1
                } else {
                    at(r, xi)
                } as i16;
                i += 1;
            }
            j += 1;
        }
        let shift = if two { 6 } else { shift1 };
        let mut j = 0;
        while j < h {
            let mut i = 0;
            while i < w {
                let mut s = 0;
                let mut k = 0;
                while k < TAPS {
                    s += *fy.add(k) as i32 * *tmp.add((j + k) * CELL + i) as i32;
                    k += 1;
                }
                *out.add(j * CELL + i) = (s >> shift) as i16;
                i += 1;
            }
            j += 1;
        }
    }
}

/// Predicts one component of a block.
#[inline(always)]
unsafe fn inter_component<const TAPS: usize>(p: &HevcPicture, c: &HevcInter, comp: usize) {
    unsafe {
        let (sx, sy) = shifts(p, comp);
        let (x, y) = (c.x as usize >> sx, c.y as usize >> sy);
        let (w, h) = (c.w as usize >> sx, c.h as usize >> sy);
        let (pw, ph) = (*p.width.get_unchecked(comp), *p.height.get_unchecked(comp));
        let depth = depth_of(p, comp);
        let mut pred = MaybeUninit::<[[i16; CELL * CELL]; 2]>::uninit();
        let pred = pred.as_mut_ptr().cast::<i16>();
        let mut list = 0;
        while list < 2 {
            let r = *c.refs.get_unchecked(list);
            if r != NO_REF {
                let mv = c.mv.get_unchecked(list);
                let (mx, my) = (mv[0] as i32, mv[1] as i32);
                let plane = *(*p.refs.add(r as usize)).planes.get_unchecked(comp);
                // The vector in units of 1/4 (luma) or 1/8 sample.
                let (mx, my, frac) = if comp == 0 {
                    (mx, my, 2)
                } else {
                    (mx << (1 - sx), my << (1 - sy), 3)
                };
                let taps = |phase: i32| -> *const i8 {
                    if phase == 0 {
                        core::ptr::null()
                    } else if comp == 0 {
                        LUMA_TAPS.as_ptr().add(phase as usize).cast()
                    } else {
                        CHROMA_TAPS.as_ptr().add(phase as usize).cast()
                    }
                };
                let mask = (1 << frac) - 1;
                interpolate::<TAPS>(
                    plane,
                    pw as i32,
                    ph as i32,
                    x as i32 + (mx >> frac),
                    y as i32 + (my >> frac),
                    taps(mx & mask),
                    taps(my & mask),
                    w,
                    h,
                    depth,
                    pred.add(list * CELL * CELL),
                );
            }
            list += 1;
        }
        // Weighted sample prediction (8.5.3.3.4).
        let both = c.refs[0] != NO_REF && c.refs[1] != NO_REF;
        let one = (c.refs[0] == NO_REF) as usize;
        let max = (1 << depth) - 1;
        // v = ((a * w0 + b * w1 + round) >> shift) + offset
        let (w0, w1, round, shift, offset);
        if c.weight == 0 {
            (w0, w1) = (1, 1);
            shift = if both { 15 - depth } else { 14 - depth };
            round = 1 << (shift - 1);
            offset = 0;
        } else {
            let e = &*p.weights.add(c.weight as usize - 1);
            let log2_wd = *e.log2_wd.get_unchecked(comp);
            let wt = e.weight.get_unchecked(comp);
            let o = e.offset.get_unchecked(comp);
            if both {
                (w0, w1) = (wt[0], wt[1]);
                shift = log2_wd + 1;
                round = (o[0] + o[1] + 1) << log2_wd;
                offset = 0;
            } else {
                (w0, w1) = (*wt.get_unchecked(one), 0);
                // log2WD is at least 2: shift1 is part of it.
                shift = log2_wd;
                round = 1 << (log2_wd - 1);
                offset = *o.get_unchecked(one);
            }
        }
        let a = pred.add(if both { 0 } else { one * CELL * CELL });
        let b = pred.add(CELL * CELL);
        let mut j = 0;
        while j < h {
            let dst = recon_at(p, comp, x, y + j);
            let mut i = 0;
            while i < w {
                let mut v = *a.add(j * CELL + i) as i32 * w0;
                if both {
                    v += *b.add(j * CELL + i) as i32 * w1;
                }
                *dst.add(i) = clip3(0, max, ((v + round) >> shift) + offset) as u16;
                i += 1;
            }
            j += 1;
        }
    }
}

/// Predicts the luma samples of inter block `item`.
///
/// # Safety
/// `p` and everything it points at is what the recorder makes; items of one
/// launch cover different samples.
pub unsafe fn hevc_inter_luma(p: &HevcPicture, item: u32) {
    unsafe { inter_component::<8>(p, &*p.inter.add(item as usize), 0) }
}

/// Predicts the chroma samples of inter block `item`.
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_inter_chroma(p: &HevcPicture, item: u32) {
    unsafe {
        let c = &*p.inter.add(item as usize);
        inter_component::<4>(p, c, 1);
        inter_component::<4>(p, c, 2);
    }
}

// ----------------------------------------------------------------------
// Residuals (8.6)
// ----------------------------------------------------------------------

/// The inverse transform of an `n` x `n` block (8.6.4.2): columns, then
/// rows. `m(k, i)` is basis function `k` at sample `i`.
#[inline(always)]
unsafe fn inverse_transform(
    b: &HevcBlock,
    c: *const i16,
    n: usize,
    depth: i32,
    m: impl Fn(usize, usize) -> i32,
    out: *mut i16,
) {
    let (cols, rows) = (b.cols as usize, b.rows as usize);
    unsafe {
        let mut x = 0;
        while x < cols {
            let mut y = 0;
            while y < n {
                let mut s = 0;
                let mut k = 0;
                while k < rows {
                    s += m(k, y) * *c.add(k * cols + x) as i32;
                    k += 1;
                }
                *out.add(y * n + x) = clip16((s + 64) >> 7);
                y += 1;
            }
            x += 1;
        }
        let shift = 20 - depth;
        let round = 1 << (shift - 1);
        let mut line = MaybeUninit::<[i16; 32]>::uninit();
        let line = line.as_mut_ptr().cast::<i16>();
        let mut y = 0;
        while y < n {
            let row = out.add(y * n);
            let mut k = 0;
            while k < cols {
                *line.add(k) = *row.add(k);
                k += 1;
            }
            let mut x = 0;
            while x < n {
                let mut s = 0;
                let mut k = 0;
                while k < cols {
                    s += m(k, x) * *line.add(k) as i32;
                    k += 1;
                }
                *row.add(x) = clip16((s + round) >> shift);
                x += 1;
            }
            y += 1;
        }
    }
}

/// The residual of block `b` into `out`, `n` x `n`.
#[inline(always)]
unsafe fn residual(p: &HevcPicture, b: &HevcBlock, out: *mut i16) {
    let log2 = b.log2 as u32;
    let n = 1usize << log2;
    unsafe {
        let depth = depth_of(p, b.comp as usize);
        let c = p.coeffs.add(b.coeffs as usize);
        if b.kind == DCT {
            let step = 5 - log2;
            let m = |k: usize, i: usize| {
                *DCT32.as_ptr().cast::<i8>().add(((k << step) << 5) + i) as i32
            };
            inverse_transform(b, c, n, depth, m, out);
            return;
        }
        if b.kind == DST {
            let m = |k: usize, i: usize| *DST4.as_ptr().cast::<i8>().add(k * 4 + i) as i32;
            inverse_transform(b, c, n, depth, m, out);
            return;
        }
        let mut i = 0;
        while i < n * n {
            *out.add(i) = 0;
            i += 1;
        }
        if b.kind == NOTHING {
            return;
        }
        let (cols, rows) = (b.cols as usize, b.rows as usize);
        let mut y = 0;
        while y < rows {
            let mut x = 0;
            while x < cols {
                let mut v = *c.add(y * cols + x) as i32;
                if b.kind == SKIP {
                    // 8.6.4.2: tsShift = 5 + Log2(nTbS), bdShift = 20 - bitDepth.
                    v = clip16(((v << (5 + log2)) + (1 << (19 - depth))) >> (20 - depth)) as i32;
                }
                let i = y * n + x;
                *out.add(if b.flags & ROTATE != 0 {
                    n * n - 1 - i
                } else {
                    i
                }) = v as i16;
                x += 1;
            }
            y += 1;
        }
        let back = if b.flags & RDPCM_V != 0 {
            n
        } else if b.flags & RDPCM_H != 0 {
            1
        } else {
            return;
        };
        let mut y = 0;
        while y < n {
            let mut x = 0;
            while x < n {
                if if back == 1 { x > 0 } else { y > 0 } {
                    let at = out.add(y * n + x);
                    *at = (*at).wrapping_add(*at.sub(back));
                }
                x += 1;
            }
            y += 1;
        }
    }
}

/// Adds the residual `r` to the samples of block `b`.
#[inline(always)]
unsafe fn add_residual(p: &HevcPicture, b: &HevcBlock, r: *const i16) {
    let n = 1usize << b.log2;
    unsafe {
        let max = (1 << depth_of(p, b.comp as usize)) - 1;
        let mut y = 0;
        while y < n {
            let dst = recon_at(p, b.comp as usize, b.x as usize, b.y as usize + y);
            let mut x = 0;
            while x < n {
                let at = dst.add(x);
                *at = clip3(0, max, *at as i32 + *r.add(y * n + x) as i32) as u16;
                x += 1;
            }
            y += 1;
        }
    }
}

/// The largest transform block.
type Residual = MaybeUninit<[i16; 32 * 32]>;

/// Reconstructs block `b` over its prediction.
#[inline(always)]
unsafe fn add_block(p: &HevcPicture, b: &HevcBlock) {
    let n = 1usize << b.log2;
    unsafe {
        if b.kind == PCM {
            let c = p.coeffs.add(b.coeffs as usize);
            let mut y = 0;
            while y < n {
                let dst = recon_at(p, b.comp as usize, b.x as usize, b.y as usize + y);
                let mut x = 0;
                while x < n {
                    *dst.add(x) = *c.add(y * n + x) as u16;
                    x += 1;
                }
                y += 1;
            }
            return;
        }
        let mut r = Residual::uninit();
        let r = r.as_mut_ptr().cast::<i16>();
        residual(p, b, r);
        add_residual(p, b, r);
    }
}

/// Adds the residual of block `order[item]`, or stores its PCM samples.
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_blocks(p: &HevcPicture, item: u32) {
    unsafe {
        let b = *p.order.add(item as usize);
        add_block(p, &*p.blocks.add(b as usize));
    }
}

/// Adds the residual of chroma block `order[item]` with its share of the
/// luma residual (cross-component prediction, 7.3.8.12).
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_cross(p: &HevcPicture, item: u32) {
    unsafe {
        let b = &*p.blocks.add(*p.order.add(item as usize) as usize);
        let mut r = Residual::uninit();
        let r = r.as_mut_ptr().cast::<i16>();
        residual(p, b, r);
        let mut l = Residual::uninit();
        let l = l.as_mut_ptr().cast::<i16>();
        residual(p, &*p.blocks.add(b.luma as usize), l);
        let (dy, dc) = (p.bit_depth[0], p.bit_depth[1]);
        let n = 1usize << b.log2;
        let mut i = 0;
        while i < n * n {
            let luma = ((*l.add(i) as i32) << dc) >> dy;
            *r.add(i) = clip16(*r.add(i) as i32 + ((b.res_scale as i32 * luma) >> 3));
            i += 1;
        }
        add_residual(p, b, r);
    }
}

// ----------------------------------------------------------------------
// Intra prediction (8.4.4.2)
// ----------------------------------------------------------------------

/// Predicts intra block `item` from the samples around it and adds its
/// residual, unless that is [`hevc_cross`]'s to do.
///
/// # Safety
/// As [`hevc_inter_luma`]; the neighbours the command says are available
/// were finished by earlier launches.
pub unsafe fn hevc_intra(p: &HevcPicture, item: u32) {
    unsafe {
        let c = &*p.intra.add(item as usize);
        intra_predict(p, c);
        if c.block != NO_BLOCK && c.flags & CROSS == 0 {
            add_block(p, &*p.blocks.add(c.block as usize));
        }
    }
}

#[inline(always)]
unsafe fn intra_predict(p: &HevcPicture, c: &HevcIntra) {
    let comp = c.comp as usize;
    let log2 = c.log2 as u32;
    let n = 1usize << log2;
    let ni = n as i32;
    let mode = c.mode as i32;
    unsafe {
        let depth = depth_of(p, comp);
        let max = (1 << depth) - 1;
        let stride = *p.width.get_unchecked(comp) as usize;
        let dst = recon_at(p, comp, c.x as usize, c.y as usize);
        let (sx, sy) = shifts(p, comp);

        // The reference samples in one line: from the bottom of the left
        // column up to the corner (at 2n), then along the row above.
        let mut line = MaybeUninit::<[u16; 4 * 32 + 1]>::uninit();
        let line = line.as_mut_ptr().cast::<u16>();
        let corner = 2 * n;
        // Unavailable ones take the value before them, the first ones that of
        // the first available (8.4.4.2.2).
        let mut have = false;
        let mut last = 1u16 << (depth - 1);
        let mut i = 0;
        while i <= 4 * n {
            let available = if i < corner {
                (c.left >> ((corner - 1 - i) as u32 >> (2 - sy))) & 1 != 0
            } else if i == corner {
                c.flags & CORNER != 0
            } else {
                (c.top >> ((i - corner - 1) as u32 >> (2 - sx))) & 1 != 0
            };
            if available {
                last = if i < corner {
                    *dst.add((corner - 1 - i) * stride).sub(1)
                } else {
                    *dst.sub(stride + 1).add(i - corner)
                };
                if !have {
                    have = true;
                    let mut k = 0;
                    while k < i {
                        *line.add(k) = last;
                        k += 1;
                    }
                }
            }
            *line.add(i) = last;
            i += 1;
        }
        // left(k) and top(k), k = -1 being the corner.
        let left = |k: i32| *line.offset((corner as i32 - 1 - k) as isize) as i32;
        let top = |k: i32| *line.offset((corner as i32 + 1 + k) as isize) as i32;

        // Smoothing (8.4.4.2.3).
        if c.flags & SMOOTH != 0 && mode != 1 && n != 4 {
            let from_vertical = abs(mode - 26);
            let from_horizontal = abs(mode - 10);
            let distance = if from_vertical < from_horizontal {
                from_vertical
            } else {
                from_horizontal
            };
            let threshold = if n == 8 {
                7
            } else if n == 16 {
                1
            } else {
                0
            };
            if distance > threshold {
                let (bl, tl, tr) = (left(2 * ni - 1), left(-1), top(2 * ni - 1));
                let flat = 1 << (depth - 5);
                if c.flags & STRONG != 0
                    && n == 32
                    && abs(tl + tr - 2 * top(ni - 1)) < flat
                    && abs(tl + bl - 2 * left(ni - 1)) < flat
                {
                    let mut i = 0;
                    while i < 63 {
                        let k = i as i32;
                        *line.add(corner - 1 - i) =
                            (((63 - k) * tl + (k + 1) * bl + 32) >> 6) as u16;
                        *line.add(corner + 1 + i) =
                            (((63 - k) * tl + (k + 1) * tr + 32) >> 6) as u16;
                        i += 1;
                    }
                } else {
                    let mut before = *line as i32;
                    let mut i = 1;
                    while i < 4 * n {
                        let here = *line.add(i) as i32;
                        let after = *line.add(i + 1) as i32;
                        *line.add(i) = ((before + 2 * here + after + 2) >> 2) as u16;
                        before = here;
                        i += 1;
                    }
                }
            }
        }

        let edge = c.flags & BOUNDARY != 0 && n < 32;
        let mut y = 0;
        if mode == 0 {
            while y < ni {
                let row = dst.add(y as usize * stride);
                let mut x = 0;
                while x < ni {
                    let v = (ni - 1 - x) * left(y)
                        + (x + 1) * top(ni)
                        + (ni - 1 - y) * top(x)
                        + (y + 1) * left(ni)
                        + ni;
                    *row.add(x as usize) = (v >> (log2 + 1)) as u16;
                    x += 1;
                }
                y += 1;
            }
            return;
        }
        if mode == 1 {
            let mut sum = ni;
            let mut k = 0;
            while k < ni {
                sum += left(k) + top(k);
                k += 1;
            }
            let dc = sum >> (log2 + 1);
            while y < ni {
                let row = dst.add(y as usize * stride);
                let mut x = 0;
                while x < ni {
                    let v = if !edge || (x > 0 && y > 0) {
                        dc
                    } else if x > 0 {
                        (top(x) + 3 * dc + 2) >> 2
                    } else if y > 0 {
                        (left(y) + 3 * dc + 2) >> 2
                    } else {
                        (left(0) + 2 * dc + top(0) + 2) >> 2
                    };
                    *row.add(x as usize) = v as u16;
                    x += 1;
                }
                y += 1;
            }
            return;
        }
        // Angular (8.4.4.2.6): `u` runs along the main reference (the row
        // above for vertical modes), `v` away from it.
        let vertical = mode >= 18;
        let angle = *ANGLE.as_ptr().add(((mode - 2) & 63) as usize) as i32;
        let inverse = if angle < 0 {
            *INVERSE_ANGLE.as_ptr().add(((mode - 11) & 15) as usize) as i32
        } else {
            0
        };
        let main = |k: i32| if vertical { top(k) } else { left(k) };
        let side = |k: i32| if vertical { left(k) } else { top(k) };
        let reference = |k: i32| {
            if k >= 0 {
                main(k - 1)
            } else {
                side(((k * inverse + 128) >> 8) - 1)
            }
        };
        while y < ni {
            let row = dst.add(y as usize * stride);
            let mut x = 0;
            while x < ni {
                let (u, v) = if vertical { (x, y) } else { (y, x) };
                let along = (v + 1) * angle;
                let (whole, part) = (along >> 5, along & 31);
                let at = u + whole + 1;
                let s = if angle == 0 {
                    if edge && u == 0 {
                        clip3(0, max, main(0) + ((side(v) - main(-1)) >> 1))
                    } else {
                        main(u)
                    }
                } else if part != 0 {
                    ((32 - part) * reference(at) + part * reference(at + 1) + 16) >> 5
                } else {
                    reference(at)
                };
                *row.add(x as usize) = s as u16;
                x += 1;
            }
            y += 1;
        }
    }
}

// ----------------------------------------------------------------------
// Deblocking (8.7.2.5)
// ----------------------------------------------------------------------

/// Filters edge segment `item`. The vertical edges of a picture are one
/// launch, the horizontal ones the next.
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_deblock(p: &HevcPicture, item: u32) {
    unsafe {
        let e = &*p.edges.add(item as usize);
        let comp = e.comp as usize;
        let stride = *p.width.get_unchecked(comp) as isize;
        let q0 = recon_at(p, comp, e.x as usize, e.y as usize);
        let (across, along) = if e.flags & HORIZONTAL != 0 {
            (stride, 1)
        } else {
            (1, stride)
        };
        let max = (1 << depth_of(p, comp)) - 1;
        if comp == 0 {
            deblock_luma(e, q0, across, along, max);
        } else {
            deblock_chroma(e, q0, across, along, max);
        }
    }
}

#[inline(always)]
unsafe fn deblock_luma(e: &HevcEdge, d: *mut u16, across: isize, along: isize, max: i32) {
    let (beta, tc) = (e.beta as i32, e.tc as i32);
    unsafe {
        // Line `l`, `k` samples to the right of / below the edge.
        let s = |l: isize, k: isize| *d.offset(l * along + k * across) as i32;
        let bend =
            |l: isize, k: isize, dir: isize| abs(s(l, k + 2 * dir) - 2 * s(l, k + dir) + s(l, k));
        let (dp0, dp3) = (bend(0, -1, -1), bend(3, -1, -1));
        let (dq0, dq3) = (bend(0, 0, 1), bend(3, 0, 1));
        if dp0 + dq0 + dp3 + dq3 >= beta {
            return;
        }
        let flat = |l: isize, dpq: i32| {
            2 * dpq < (beta >> 2)
                && abs(s(l, -4) - s(l, -1)) + abs(s(l, 0) - s(l, 3)) < (beta >> 3)
                && abs(s(l, -1) - s(l, 0)) < ((5 * tc + 1) >> 1)
        };
        let strong = flat(0, dp0 + dq0) && flat(3, dp3 + dq3);
        let side = (beta + (beta >> 1)) >> 3;
        let (more_p, more_q) = (dp0 + dp3 < side, dq0 + dq3 < side);
        let (do_p, do_q) = (e.flags & KEEP_P == 0, e.flags & KEEP_Q == 0);
        let mut l = 0;
        while l < 4 {
            let put = |k: isize, v: i32| *d.offset(l * along + k * across) = v as u16;
            let (p3, p2, p1, p0) = (s(l, -4), s(l, -3), s(l, -2), s(l, -1));
            let (q0, q1, q2, q3) = (s(l, 0), s(l, 1), s(l, 2), s(l, 3));
            if strong {
                let near = |v: i32, was: i32| clip3(was - 2 * tc, was + 2 * tc, v);
                if do_p {
                    put(-1, near((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0));
                    put(-2, near((p2 + p1 + p0 + q0 + 2) >> 2, p1));
                    put(-3, near((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2));
                }
                if do_q {
                    put(0, near((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0));
                    put(1, near((p0 + q0 + q1 + q2 + 2) >> 2, q1));
                    put(2, near((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2));
                }
            } else {
                let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
                if abs(delta) < tc * 10 {
                    let delta = clip3(-tc, tc, delta);
                    let half = tc >> 1;
                    if do_p {
                        put(-1, clip3(0, max, p0 + delta));
                        if more_p {
                            let dp = (((p2 + p0 + 1) >> 1) - p1 + delta) >> 1;
                            put(-2, clip3(0, max, p1 + clip3(-half, half, dp)));
                        }
                    }
                    if do_q {
                        put(0, clip3(0, max, q0 - delta));
                        if more_q {
                            let dq = (((q2 + q0 + 1) >> 1) - q1 - delta) >> 1;
                            put(1, clip3(0, max, q1 + clip3(-half, half, dq)));
                        }
                    }
                }
            }
            l += 1;
        }
    }
}

#[inline(always)]
unsafe fn deblock_chroma(e: &HevcEdge, d: *mut u16, across: isize, along: isize, max: i32) {
    let tc = e.tc as i32;
    unsafe {
        let mut l = 0;
        while l < e.lines as isize {
            let at = |k: isize| d.offset(l * along + k * across);
            let (p1, p0) = (*at(-2) as i32, *at(-1) as i32);
            let (q0, q1) = (*at(0) as i32, *at(1) as i32);
            let delta = clip3(-tc, tc, (((q0 - p0) << 2) + p1 - q1 + 4) >> 3);
            if e.flags & KEEP_P == 0 {
                *at(-1) = clip3(0, max, p0 + delta) as u16;
            }
            if e.flags & KEEP_Q == 0 {
                *at(0) = clip3(0, max, q0 - delta) as u16;
            }
            l += 1;
        }
    }
}

// ----------------------------------------------------------------------
// Sample adaptive offset (8.7.3)
// ----------------------------------------------------------------------

/// log2 of the luma samples a side of the square one item of [`hevc_sao`]
/// covers: the smallest CTB.
pub const SAO_CELL_LOG2: u32 = 4;

/// Writes the finished samples of one 16x16 luma square (and its chroma),
/// the squares counted in raster order over the picture: the deblocked
/// samples plus their offsets.
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_sao(p: &HevcPicture, item: u32) {
    // (Never 0, which the compiler cannot know: no panic path on a device.)
    let per_row = ((p.width[0] + (1 << SAO_CELL_LOG2) - 1) >> SAO_CELL_LOG2).max(1);
    let (cx, cy) = (item % per_row, item / per_row);
    let up = p.log2_ctb - SAO_CELL_LOG2;
    unsafe {
        let ctb = &*p.sao.add(((cy >> up) * p.ctbs_wide + (cx >> up)) as usize);
        let mut comp = 0;
        while comp < p.components as usize {
            sao_component(p, ctb, comp, cx, cy);
            comp += 1;
        }
    }
}

#[inline(always)]
unsafe fn sao_component(p: &HevcPicture, ctb: &HevcSao, comp: usize, cx: u32, cy: u32) {
    unsafe {
        let (sx, sy) = shifts(p, comp);
        let (pw, ph) = (
            *p.width.get_unchecked(comp) as i32,
            *p.height.get_unchecked(comp) as i32,
        );
        let x0 = (cx << (SAO_CELL_LOG2 - sx)) as i32;
        let y0 = (cy << (SAO_CELL_LOG2 - sy)) as i32;
        let x1 = clip3(0, pw, x0 + (1 << (SAO_CELL_LOG2 - sx)));
        let y1 = clip3(0, ph, y0 + (1 << (SAO_CELL_LOG2 - sy)));
        let src = p.recon.get_unchecked(comp).cast_const();
        let dst = *p.output.get_unchecked(comp);
        let kind = *ctb.kind.get_unchecked(comp);
        let class = *ctb.class.get_unchecked(comp) as i32;
        let offsets = ctb.offsets.get_unchecked(comp);
        let depth = depth_of(p, comp);
        let max = (1 << depth) - 1;
        let blocks_wide = (p.width[0] as usize).div_ceil(4);
        // The CTB's size in this component, for telling which CTB a
        // neighbour is in.
        let (lx, ly) = (p.log2_ctb - sx, p.log2_ctb - sy);
        // The two neighbours of an edge class are opposite each other.
        let (dx, dy) = if class == 0 {
            (-1, 0)
        } else if class == 1 {
            (0, -1)
        } else if class == 2 {
            (-1, -1)
        } else {
            (1, -1)
        };
        let mut y = y0;
        while y < y1 {
            let mut x = x0;
            while x < x1 {
                let at = y as isize * pw as isize + x as isize;
                let v = *src.offset(at) as i32;
                let mut offset = 0;
                let exempt = !p.exempt.is_null()
                    && *p
                        .exempt
                        .add(((y as usize) << sy >> 2) * blocks_wide + ((x as usize) << sx >> 2))
                        != 0;
                if kind == 1 && !exempt {
                    let k = ((v >> (depth - 5)) - class) & 31;
                    if k < 4 {
                        offset = *offsets.get_unchecked(k as usize) as i32;
                    }
                } else if kind == 2 && !exempt {
                    let usable = |x2: i32, y2: i32| {
                        if x2 < 0 || y2 < 0 || x2 >= pw || y2 >= ph {
                            return false;
                        }
                        let i = 3 * ((y2 >> ly) - (y >> ly) + 1) + (x2 >> lx) - (x >> lx) + 1;
                        (ctb.usable >> i) & 1 != 0
                    };
                    if usable(x + dx, y + dy) && usable(x - dx, y - dy) {
                        let step = dy as isize * pw as isize + dx as isize;
                        let a = *src.offset(at + step) as i32;
                        let b = *src.offset(at - step) as i32;
                        let e = sign(v - a) + sign(v - b);
                        if e != 0 {
                            // -2, -1, 1, 2 take SaoOffsetVal 1, 2, 3, 4.
                            let k = if e < 0 { e + 2 } else { e + 1 };
                            offset = *offsets.get_unchecked(k as usize) as i32;
                        }
                    }
                }
                *dst.offset(at) = clip3(0, max, v + offset) as u16;
                x += 1;
            }
            y += 1;
        }
    }
}

// ----------------------------------------------------------------------
// Whole surfaces
// ----------------------------------------------------------------------

/// Sets [`FILL_SAMPLES`] samples to a value.
///
/// # Safety
/// `p.samples` is `p.count` samples.
pub unsafe fn hevc_fill(p: &HevcFill, item: u32) {
    let first = item * FILL_SAMPLES;
    let mut i = 0;
    while i < FILL_SAMPLES && first + i < p.count {
        unsafe { *p.samples.add((first + i) as usize) = p.value as u16 };
        i += 1;
    }
}

/// The items of a [`hevc_pack`] launch.
#[inline(always)]
pub fn pack_items(p: &HevcPack) -> u32 {
    let of = |c: usize| p.width[c].div_ceil(PACK_SAMPLES) * p.height[c];
    of(0) + of(1) + of(2)
}

/// Copies [`PACK_SAMPLES`] samples of a row into the packed picture the
/// decoder hands out.
///
/// # Safety
/// `p` describes a picture and a buffer its cropping window fits.
pub unsafe fn hevc_pack(p: &HevcPack, item: u32) {
    unsafe {
        let mut item = item;
        let mut dst = 0usize;
        let mut c = 0;
        while c < 3 {
            let (w, h) = (*p.width.get_unchecked(c), *p.height.get_unchecked(c));
            let per_row = w.div_ceil(PACK_SAMPLES).max(1);
            if item < per_row * h {
                let (x0, y) = ((item % per_row) * PACK_SAMPLES, item / per_row);
                let n = if w - x0 < PACK_SAMPLES {
                    w - x0
                } else {
                    PACK_SAMPLES
                };
                let src = p
                    .src
                    .get_unchecked(c)
                    .add(y as usize * *p.stride.get_unchecked(c) as usize + x0 as usize);
                let first = dst + y as usize * w as usize + x0 as usize;
                let mut i = 0;
                while i < n as usize {
                    if p.bytes == 1 {
                        *p.dst.add(first + i) = *src.add(i) as u8;
                    } else {
                        *p.dst.cast::<u16>().add(first + i) = *src.add(i);
                    }
                    i += 1;
                }
                return;
            }
            item -= per_row * h;
            dst += w as usize * h as usize;
            c += 1;
        }
    }
}

/// Calls macro `$m` with every kernel and its parameter block.
macro_rules! hevc_kernels {
    ($m:ident, $($a:tt)*) => {
        $m! { $($a)*;
            hevc_inter_luma(HevcPicture),
            hevc_inter_chroma(HevcPicture),
            hevc_blocks(HevcPicture),
            hevc_cross(HevcPicture),
            hevc_intra(HevcPicture),
            hevc_deblock(HevcPicture),
            hevc_sao(HevcPicture),
            hevc_fill(HevcFill),
            hevc_pack(HevcPack),
        }
    };
}
pub(crate) use hevc_kernels;
