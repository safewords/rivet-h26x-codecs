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
    /// What an item of the kernels of residuals and intra prediction does: a
    /// block (an index into `blocks` or `intra`) `<< PART_BITS`, and which
    /// part of it, with [`ADD`] or not.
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
    /// The residuals, each where its samples are in the component.
    pub residual: [*mut i16; 3],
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
pub(crate) static LUMA_TAPS: [[i8; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// Chroma filter taps by eighth-sample phase (Table 8-12).
pub(crate) static CHROMA_TAPS: [[i8; 4]; 8] = [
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
pub(crate) static DST4: [[i8; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

/// `intraPredAngle` of modes 2 to 34 (Table 8-5).
pub(crate) static ANGLE: [i8; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// `invAngle` of modes 11 to 25 (Table 8-6).
pub(crate) static INVERSE_ANGLE: [i16; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096,
];

/// The DCT matrix (8.6.4.2).
#[rustfmt::skip]
pub(crate) static DCT32: [[i8; 32]; 32] = [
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
pub(crate) fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
pub(crate) fn clip16(v: i32) -> i16 {
    clip3(-32768, 32767, v) as i16
}

#[inline(always)]
pub(crate) fn abs(v: i32) -> i32 {
    if v < 0 { -v } else { v }
}

#[inline(always)]
pub(crate) fn sign(v: i32) -> i32 {
    i32::from(v > 0) - i32::from(v < 0)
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
pub(crate) const CELL: usize = 16;

/// The `w` x `h` prediction samples (14 bits) of one component from one
/// reference: the block at (`x`, `y`) whole samples, `TAPS`-tap filters
/// `fx` / `fy` (null = whole-sample position). References outside the
/// picture read its nearest sample.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn interpolate<const TAPS: usize>(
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
        let at =
            |row: *const u16, x: i32| i32::from(*row.offset(clip3(0, plane_w - 1, x) as isize));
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
                            s += i32::from(*fx.add(k)) * at(r, xi + k as i32 - reach);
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
                        s += i32::from(*fx.add(k)) * at(r, xi + k as i32 - reach);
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
                    s += i32::from(*fy.add(k)) * i32::from(*tmp.add((j + k) * CELL + i));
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
pub(crate) unsafe fn inter_component<const TAPS: usize>(
    p: &HevcPicture,
    c: &HevcInter,
    comp: usize,
) {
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
                let (mx, my) = (i32::from(mv[0]), i32::from(mv[1]));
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
        let one = usize::from(c.refs[0] == NO_REF);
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
                let mut v = i32::from(*a.add(j * CELL + i)) * w0;
                if both {
                    v += i32::from(*b.add(j * CELL + i)) * w1;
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

/// [`HevcPicture::order`]: the bits that say which part of its block an item
/// does.
pub const PART_BITS: u32 = 6;
/// [`HevcPicture::order`]: the residual goes on top of a prediction that is
/// there already (else [`hevc_intra`] or [`hevc_cross`] adds it).
pub const ADD: u32 = 1 << 31;

/// log2 of the lines of a transform of size `1 << log2` that are one item:
/// a line of 32 is work enough, and four of 4 are no more.
#[must_use]
pub const fn log2_lines(log2: u32) -> u32 {
    if log2 < 4 { 2 } else { 5 - log2 }
}

/// log2 of the rows of a block that one item of [`hevc_cross`] does.
pub const LOG2_ROWS: u32 = 2;

/// The block, the part and whether to add of item `item`.
#[inline(always)]
unsafe fn part_of(p: &HevcPicture, item: u32) -> (usize, usize, bool) {
    let o = unsafe { *p.order.add(item as usize) };
    (
        ((o & !ADD) >> PART_BITS) as usize,
        (o & ((1 << PART_BITS) - 1)) as usize,
        o & ADD != 0,
    )
}

/// The residual of `b` from row `y` on, and the distance between rows.
#[inline(always)]
unsafe fn residual_at(p: &HevcPicture, comp: usize, x: usize, y: usize) -> *mut i16 {
    unsafe {
        let stride = *p.width.get_unchecked(comp) as usize;
        (*p.residual.get_unchecked(comp)).add(y * stride + x)
    }
}

/// Coefficient `k` of basis function `i` of `b`'s transform.
#[inline(always)]
unsafe fn basis(b: &HevcBlock, k: usize, i: usize) -> i32 {
    unsafe {
        if b.kind == DST {
            i32::from(*DST4.as_ptr().cast::<i8>().add(k * 4 + i))
        } else {
            let step = 5 - u32::from(b.log2);
            i32::from(*DCT32.as_ptr().cast::<i8>().add(((k << step) << 5) + i))
        }
    }
}

/// The first half of an inverse transform (8.6.4.2): some of the columns
/// that hold coefficients, left where the residual will be.
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_columns(p: &HevcPicture, item: u32) {
    unsafe {
        let (block, part, _) = part_of(p, item);
        let b = &*p.blocks.add(block);
        let lines = log2_lines(u32::from(b.log2));
        let n = 1usize << b.log2;
        let (cols, rows) = (b.cols as usize, b.rows as usize);
        let c = p.coeffs.add(b.coeffs as usize);
        let stride = *p.width.get_unchecked(b.comp as usize) as usize;
        let out = residual_at(p, b.comp as usize, b.x as usize, b.y as usize);
        let mut x = part << lines;
        let end = (part + 1) << lines;
        while x < end && x < cols {
            let mut y = 0;
            while y < n {
                let mut s = 0;
                let mut k = 0;
                while k < rows {
                    s += basis(b, k, y) * i32::from(*c.add(k * cols + x));
                    k += 1;
                }
                *out.add(y * stride + x) = clip16((s + 64) >> 7);
                y += 1;
            }
            x += 1;
        }
    }
}

/// The second half: some of the rows, from what [`hevc_columns`] left; and
/// their sum with the prediction, if that is there.
///
/// # Safety
/// As [`hevc_inter_luma`]; the columns are done.
pub unsafe fn hevc_rows(p: &HevcPicture, item: u32) {
    unsafe {
        let (block, part, add) = part_of(p, item);
        let b = &*p.blocks.add(block);
        let lines = log2_lines(u32::from(b.log2));
        let (n, cols, comp) = (1usize << b.log2, b.cols as usize, b.comp as usize);
        let depth = depth_of(p, comp);
        let max = (1 << depth) - 1;
        let shift = 20 - depth;
        let round = 1 << (shift - 1);
        let mut line = MaybeUninit::<[i32; 32]>::uninit();
        let line = line.as_mut_ptr().cast::<i32>();
        let mut y = part << lines;
        let end = (part + 1) << lines;
        while y < end {
            let row = residual_at(p, comp, b.x as usize, b.y as usize + y);
            let to = recon_at(p, comp, b.x as usize, b.y as usize + y);
            let mut k = 0;
            while k < cols {
                *line.add(k) = i32::from(*row.add(k));
                k += 1;
            }
            let mut x = 0;
            while x < n {
                let mut s = 0;
                let mut k = 0;
                while k < cols {
                    s += basis(b, k, x) * *line.add(k);
                    k += 1;
                }
                let v = clip16((s + round) >> shift);
                *row.add(x) = v;
                if add {
                    *to.add(x) = clip3(0, max, i32::from(*to.add(x)) + i32::from(v)) as u16;
                }
                x += 1;
            }
            y += 1;
        }
    }
}

/// The residual of a block that has no transform; a [`PCM`] block's samples
/// go to the picture.
///
/// # Safety
/// As [`hevc_inter_luma`].
pub unsafe fn hevc_blocks(p: &HevcPicture, item: u32) {
    unsafe {
        let (block, _, add) = part_of(p, item);
        let b = &*p.blocks.add(block);
        let (n, comp) = (1usize << b.log2, b.comp as usize);
        let (bx, by) = (b.x as usize, b.y as usize);
        let c = p.coeffs.add(b.coeffs as usize);
        let stride = *p.width.get_unchecked(comp) as usize;
        let depth = depth_of(p, comp);
        if b.kind == PCM {
            let to = recon_at(p, comp, bx, by);
            let mut i = 0;
            while i < n * n {
                *to.add((i / n) * stride + i % n) = *c.add(i) as u16;
                i += 1;
            }
            return;
        }
        let out = residual_at(p, comp, bx, by);
        let (cols, rows) = if b.kind == NOTHING {
            (0, 0)
        } else {
            (b.cols as usize, b.rows as usize)
        };
        let (down, across) = (b.flags & RDPCM_V != 0, b.flags & RDPCM_H != 0);
        let max = (1 << depth) - 1;
        let mut y = 0;
        while y < n {
            let row = out.add(y * stride);
            let to = recon_at(p, comp, bx, by + y);
            let mut x = 0;
            while x < n {
                // Where in the coefficients this one is.
                let (cx, cy) = if b.flags & ROTATE != 0 {
                    (n - 1 - x, n - 1 - y)
                } else {
                    (x, y)
                };
                let mut v = 0;
                if cx < cols && cy < rows {
                    v = i32::from(*c.add(cy * cols + cx));
                    if b.kind == SKIP {
                        // 8.6.4.2: tsShift = 5 + Log2(nTbS), bdShift = 20 - bitDepth.
                        let up = 5 + u32::from(b.log2);
                        v = i32::from(clip16(((v << up) + (1 << (19 - depth))) >> (20 - depth)));
                    }
                }
                let mut v = v as i16;
                if down {
                    if y > 0 {
                        v = v.wrapping_add(*row.sub(stride).add(x));
                    }
                } else if across && x > 0 {
                    v = v.wrapping_add(*row.add(x - 1));
                }
                *row.add(x) = v;
                if add {
                    *to.add(x) = clip3(0, max, i32::from(*to.add(x)) + i32::from(v)) as u16;
                }
                x += 1;
            }
            y += 1;
        }
    }
}

/// Adds the residual of some rows of a chroma block with its share of the
/// luma residual (cross-component prediction, 7.3.8.12).
///
/// # Safety
/// As [`hevc_inter_luma`]; the residuals of both are there.
pub unsafe fn hevc_cross(p: &HevcPicture, item: u32) {
    unsafe {
        let (block, part, _) = part_of(p, item);
        let b = &*p.blocks.add(block);
        let (n, comp) = (1usize << b.log2, b.comp as usize);
        let (dy, dc) = (p.bit_depth[0], p.bit_depth[1]);
        let max = (1 << dc) - 1;
        let mut y = part << LOG2_ROWS;
        let end = y + (1 << LOG2_ROWS);
        while y < end {
            // 4:4:4 only: luma's block is at the same place.
            let own = residual_at(p, comp, b.x as usize, b.y as usize + y);
            let luma = residual_at(p, 0, b.x as usize, b.y as usize + y);
            let to = recon_at(p, comp, b.x as usize, b.y as usize + y);
            let mut x = 0;
            while x < n {
                let l = (i32::from(*luma.add(x)) << dc) >> dy;
                let v = clip16(i32::from(*own.add(x)) + ((i32::from(b.res_scale) * l) >> 3));
                *to.add(x) = clip3(0, max, i32::from(*to.add(x)) + i32::from(v)) as u16;
                x += 1;
            }
            y += 1;
        }
    }
}

// ----------------------------------------------------------------------
// Intra prediction (8.4.4.2)
// ----------------------------------------------------------------------

/// Predicts a 4x4 tile of an intra block from the samples around it and
/// adds its residual, unless that is [`hevc_cross`]'s to do. The parts of a
/// block are its tiles, row by row.
///
/// # Safety
/// As [`hevc_inter_luma`]; the neighbours the command says are available
/// were finished by earlier launches, and so was the residual.
pub unsafe fn hevc_intra(p: &HevcPicture, item: u32) {
    unsafe {
        let (block, part, _) = part_of(p, item);
        let c = &*p.intra.add(block);
        let (comp, x, y) = (c.comp as usize, c.x as usize, c.y as usize);
        let depth = depth_of(p, comp);
        let max = (1 << depth) - 1;
        let stride = *p.width.get_unchecked(comp) as usize;
        let at = recon_at(p, comp, x, y);
        let r = residual_at(p, comp, x, y);
        let add = c.block != NO_BLOCK && c.flags & CROSS == 0;
        let wide = u32::from(c.log2) - 2;
        let tile = (4 * (part & ((1 << wide) - 1)), 4 * (part >> wide));
        intra_tile(c, depth, shifts(p, comp), at, stride, tile, |i, j, v| {
            let i = j * stride + i;
            *at.add(i) = if add {
                clip3(0, max, v + i32::from(*r.add(i))) as u16
            } else {
                v as u16
            };
        });
    }
}

/// The whole prediction of a block, over what is there.
#[inline(always)]
#[allow(dead_code)] // The encoder's.
pub(crate) unsafe fn intra_predict(p: &HevcPicture, c: &HevcIntra) {
    let comp = c.comp as usize;
    unsafe {
        let stride = *p.width.get_unchecked(comp) as usize;
        let dst = recon_at(p, comp, c.x as usize, c.y as usize);
        intra_block(
            c,
            depth_of(p, comp),
            shifts(p, comp),
            dst,
            stride,
            dst,
            stride,
        );
    }
}

/// The prediction of block `c` into `dst`, from the samples around `at` (the
/// two may be the same place: no sample of the block itself is read).
#[inline(always)]
#[allow(dead_code)] // The encoder's.
pub(crate) unsafe fn intra_block(
    c: &HevcIntra,
    depth: i32,
    shift: (u32, u32),
    at: *const u16,
    at_stride: usize,
    dst: *mut u16,
    stride: usize,
) {
    let n = 1usize << c.log2;
    let mut tile = (0, 0);
    while tile.1 < n {
        unsafe {
            intra_tile(c, depth, shift, at, at_stride, tile, |x, y, v| {
                *dst.add(y * stride + x) = v as u16;
            });
        }
        tile.0 += 4;
        if tile.0 == n {
            tile = (0, tile.1 + 4);
        }
    }
}

/// The samples an intra block is predicted from, as one line: from the
/// bottom of the left column up to the corner (at `corner`), then along the
/// row above. Each is found where it is when it is asked for, so that work
/// items that need a few read a few.
struct Around<'a> {
    c: &'a HevcIntra,
    /// The block's first sample.
    at: *const u16,
    stride: usize,
    corner: i32,
    /// log2 of the samples a bit of `left` and of `top` stands for.
    unit: (u32, u32),
    /// What there is without any neighbour.
    grey: i32,
    smooth: Smooth,
}

/// 8.4.4.2.3.
#[derive(Clone, Copy, PartialEq)]
enum Smooth {
    No,
    Yes,
    /// From these alone: bottom left, corner, top right.
    Strong(i32, i32, i32),
}

impl Around<'_> {
    /// Sample `i` of the line as it is before smoothing. Unavailable ones
    /// take the value before them, the first ones that of the first
    /// available (8.4.4.2.2).
    #[inline(always)]
    #[allow(
        clippy::manual_ilog2,
        reason = "the PTX is made without `core`, and `ilog2` has a panic for 0"
    )]
    unsafe fn raw(&self, i: i32) -> i32 {
        let (left, top) = (self.c.left, self.c.top);
        let at_corner = self.c.flags & CORNER != 0;
        // The nearest available one at or before `i`: `k` counts from the
        // corner, leftwards and upwards negative.
        let mut k = i - self.corner;
        let mut found = false;
        if k > 0 {
            let unit = (k - 1) as u32 >> self.unit.1;
            let m = top & (2u32 << unit).wrapping_sub(1);
            if m != 0 {
                let u = 31 - m.leading_zeros();
                if u != unit {
                    k = ((u + 1) << self.unit.1) as i32;
                }
                found = true;
            } else {
                k = 0;
            }
        }
        if !found && k == 0 {
            found = at_corner;
        }
        if !found {
            // Behind the corner, or never before it.
            let unit = if k < 0 {
                (-k - 1) as u32 >> self.unit.0
            } else {
                0
            };
            let m = left & (u32::MAX << unit);
            if m != 0 {
                let u = m.trailing_zeros();
                if u != unit || k == 0 {
                    k = -((u << self.unit.0) as i32) - 1;
                }
            } else if left != 0 {
                // The first available one, wherever it is.
                k = -(((32 - left.leading_zeros()) << self.unit.0) as i32);
            } else if at_corner {
                k = 0;
            } else if top != 0 {
                k = (top.trailing_zeros() << self.unit.1) as i32 + 1;
            } else {
                return self.grey;
            }
        }
        unsafe {
            if k < 0 {
                i32::from(*self.at.add((-k - 1) as usize * self.stride).sub(1))
            } else {
                i32::from(*self.at.sub(self.stride + 1).add(k as usize))
            }
        }
    }

    /// Sample `i` of the line.
    #[inline(always)]
    unsafe fn get(&self, i: i32) -> i32 {
        unsafe {
            match self.smooth {
                Smooth::Strong(bl, tl, tr) => {
                    let k = abs(i - self.corner);
                    let end = if i < self.corner { bl } else { tr };
                    ((64 - k) * tl + k * end + 32) >> 6
                }
                Smooth::Yes if i > 0 && i < 2 * self.corner => {
                    (self.raw(i - 1) + 2 * self.raw(i) + self.raw(i + 1) + 2) >> 2
                }
                _ => self.raw(i),
            }
        }
    }

    /// Sample `k` down the left column, -1 being the corner.
    #[inline(always)]
    unsafe fn left(&self, k: i32) -> i32 {
        unsafe { self.get(self.corner - 1 - k) }
    }

    /// Sample `k` of the row above, -1 being the corner.
    #[inline(always)]
    unsafe fn top(&self, k: i32) -> i32 {
        unsafe { self.get(self.corner + 1 + k) }
    }
}

/// The 4x4 samples from `(tx, ty)` on of the prediction of block `c`, from
/// the samples around `at`: `put(x, y, v)` once for each.
#[inline(always)]
pub(crate) unsafe fn intra_tile(
    c: &HevcIntra,
    depth: i32,
    (sx, sy): (u32, u32),
    at: *const u16,
    stride: usize,
    (tx, ty): (usize, usize),
    put: impl Fn(usize, usize, i32),
) {
    let log2 = u32::from(c.log2);
    let ni = 1i32 << log2;
    let mode = i32::from(c.mode);
    let (tx, ty) = (tx as i32, ty as i32);
    unsafe {
        let max = (1 << depth) - 1;
        let mut around = Around {
            c,
            at,
            stride,
            corner: 2 * ni,
            unit: (2 - sy, 2 - sx),
            grey: 1 << (depth - 1),
            smooth: Smooth::No,
        };
        if c.flags & SMOOTH != 0 && mode != 1 && ni != 4 {
            let from_vertical = abs(mode - 26);
            let from_horizontal = abs(mode - 10);
            let distance = if from_vertical < from_horizontal {
                from_vertical
            } else {
                from_horizontal
            };
            let threshold = if ni == 8 { 7 } else { i32::from(ni == 16) };
            if distance > threshold {
                around.smooth = Smooth::Yes;
                if c.flags & STRONG != 0 && ni == 32 {
                    let bl = around.raw(0);
                    let tl = around.raw(64);
                    let tr = around.raw(128);
                    let flat = 1 << (depth - 5);
                    if abs(tl + tr - 2 * around.raw(96)) < flat
                        && abs(tl + bl - 2 * around.raw(32)) < flat
                    {
                        around.smooth = Smooth::Strong(bl, tl, tr);
                    }
                }
            }
        }

        let edge = c.flags & BOUNDARY != 0 && ni < 32;
        if mode == 0 {
            let (tr, bl) = (around.top(ni), around.left(ni));
            let above = [
                around.top(tx),
                around.top(tx + 1),
                around.top(tx + 2),
                around.top(tx + 3),
            ];
            let mut y = ty;
            while y < ty + 4 {
                let l = around.left(y);
                let mut i = 0;
                while i < 4 {
                    let x = tx + i;
                    let t = *above.get_unchecked(i as usize);
                    let v = (ni - 1 - x) * l + (x + 1) * tr + (ni - 1 - y) * t + (y + 1) * bl + ni;
                    put(x as usize, y as usize, v >> (log2 + 1));
                    i += 1;
                }
                y += 1;
            }
            return;
        }
        if mode == 1 {
            let mut sum = ni;
            let mut k = 0;
            while k < ni {
                sum += around.left(k)
                    + around.left(k + 1)
                    + around.left(k + 2)
                    + around.left(k + 3)
                    + around.top(k)
                    + around.top(k + 1)
                    + around.top(k + 2)
                    + around.top(k + 3);
                k += 4;
            }
            let dc = sum >> (log2 + 1);
            let mut i = 0;
            while i < 16 {
                let (x, y) = (tx + (i & 3), ty + (i >> 2));
                let v = if !edge || (x > 0 && y > 0) {
                    dc
                } else if x > 0 {
                    (around.top(x) + 3 * dc + 2) >> 2
                } else if y > 0 {
                    (around.left(y) + 3 * dc + 2) >> 2
                } else {
                    (around.left(0) + 2 * dc + around.top(0) + 2) >> 2
                };
                put(x as usize, y as usize, v);
                i += 1;
            }
            return;
        }
        // Angular (8.4.4.2.6): `u` runs along the main reference (the row
        // above for vertical modes), `v` away from it.
        let vertical = mode >= 18;
        let angle = i32::from(*ANGLE.as_ptr().add(((mode - 2) & 63) as usize));
        let inverse = if angle < 0 {
            i32::from(*INVERSE_ANGLE.as_ptr().add(((mode - 11) & 15) as usize))
        } else {
            0
        };
        // Which way the main reference goes along the line.
        let way = if vertical { 1 } else { -1 };
        let corner = around.corner;
        let reference = |k: i32| {
            around.get(if k >= 0 {
                corner + way * k
            } else {
                corner - way * ((k * inverse + 128) >> 8)
            })
        };
        let (u0, v0) = if vertical { (tx, ty) } else { (ty, tx) };
        let mut v = v0;
        while v < v0 + 4 {
            let along = (v + 1) * angle;
            let (whole, part) = (along >> 5, along & 31);
            let k = u0 + whole + 1;
            let mut here = reference(k);
            let mut i = 0;
            while i < 4 {
                let u = u0 + i;
                let mut s = here;
                if angle == 0 {
                    if edge && u == 0 {
                        // The side reference's sample against the corner.
                        let side = around.get(corner - way * (v + 1));
                        s = clip3(0, max, here + ((side - around.get(corner)) >> 1));
                    }
                    if i < 3 {
                        here = reference(k + i + 1);
                    }
                } else if part != 0 {
                    here = reference(k + i + 1);
                    s = ((32 - part) * s + part * here + 16) >> 5;
                } else if i < 3 {
                    here = reference(k + i + 1);
                }
                let (x, y) = if vertical { (u, v) } else { (v, u) };
                put(x as usize, y as usize, s);
                i += 1;
            }
            v += 1;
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
pub(crate) unsafe fn deblock_luma(
    e: &HevcEdge,
    d: *mut u16,
    across: isize,
    along: isize,
    max: i32,
) {
    let (beta, tc) = (i32::from(e.beta), i32::from(e.tc));
    unsafe {
        // Line `l`, `k` samples to the right of / below the edge.
        let s = |l: isize, k: isize| i32::from(*d.offset(l * along + k * across));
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
pub(crate) unsafe fn deblock_chroma(
    e: &HevcEdge,
    d: *mut u16,
    across: isize,
    along: isize,
    max: i32,
) {
    let tc = i32::from(e.tc);
    unsafe {
        let mut l = 0;
        while l < e.lines as isize {
            let at = |k: isize| d.offset(l * along + k * across);
            let (p1, p0) = (i32::from(*at(-2)), i32::from(*at(-1)));
            let (q0, q1) = (i32::from(*at(0)), i32::from(*at(1)));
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
        let class = i32::from(*ctb.class.get_unchecked(comp));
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
                let v = i32::from(*src.offset(at));
                let mut offset = 0;
                let exempt = !p.exempt.is_null()
                    && *p
                        .exempt
                        .add(((y as usize) << sy >> 2) * blocks_wide + ((x as usize) << sx >> 2))
                        != 0;
                if kind == 1 && !exempt {
                    let k = ((v >> (depth - 5)) - class) & 31;
                    if k < 4 {
                        offset = i32::from(*offsets.get_unchecked(k as usize));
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
                        let a = i32::from(*src.offset(at + step));
                        let b = i32::from(*src.offset(at - step));
                        let e = sign(v - a) + sign(v - b);
                        if e != 0 {
                            // -2, -1, 1, 2 take SaoOffsetVal 1, 2, 3, 4.
                            let k = if e < 0 { e + 2 } else { e + 1 };
                            offset = i32::from(*offsets.get_unchecked(k as usize));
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
#[must_use]
pub fn pack_items(p: &HevcPack) -> u32 {
    let of = |c: usize| p.width[c].div_ceil(PACK_SAMPLES) * p.height[c];
    of(0) + of(1) + of(2)
}

/// Copies [`PACK_SAMPLES`] samples of a row into the packed picture the
/// decoder hands out.
///
/// # Safety
/// `p` describes a picture and a buffer its cropping window fits.
#[allow(
    clippy::cast_ptr_alignment,
    reason = "whole words are read and written only where both addresses are checked to be aligned"
)]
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
                let to = p.dst.add(first);
                if p.bytes == 1
                    && (src as usize).is_multiple_of(8)
                    && (to as usize).is_multiple_of(4)
                {
                    while i + 4 <= n as usize {
                        // Four samples at a time: their low bytes.
                        let v = *src.add(i).cast::<u64>();
                        let v = v & 0x00FF_00FF_00FF_00FF;
                        let v = v | v >> 8;
                        let v = (v as u32 & 0xFFFF) | ((v >> 32) as u32) << 16;
                        *to.add(i).cast::<u32>() = v;
                        i += 4;
                    }
                }
                let wide = p.dst.cast::<u16>().wrapping_add(first);
                if p.bytes == 2
                    && (src as usize).is_multiple_of(8)
                    && (wide as usize).is_multiple_of(8)
                {
                    while i + 4 <= n as usize {
                        *wide.add(i).cast::<u64>() = *src.add(i).cast::<u64>();
                        i += 4;
                    }
                }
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
            hevc_columns(HevcPicture),
            hevc_rows(HevcPicture),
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
