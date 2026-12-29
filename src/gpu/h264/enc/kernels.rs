//! The H.264 encoding kernels: loading the source, motion search, mode
//! decision, transforms and quantisation, intra macroblocks, boundary
//! strengths, and packing what the entropy coder needs.
//!
//! `core` only, as the decode kernels are, whose helpers and commands this
//! file uses through `super::h264_dec`: rivet's `cuda-kernels` crate includes
//! both files by path. A kernel is one work item's body; the items of a
//! launch are independent. Where a launch covers several stages (pyramid
//! levels, lists, passes), its first item says which: items of stage `s`
//! start at `s` times the stage's size, so one parameter block serves a
//! whole picture.
//!
//! Costs are integers: four times the SATD (half the absolute sum of 4x4
//! Hadamard transforms) plus lambda times quarter bits over sixteen.
//! Rate-distortion comparisons are `f32`, in squared error of samples.

use super::h264_dec;

#[path = "kernels/intra.rs"]
mod intra;
#[path = "kernels/motion.rs"]
mod motion;
#[path = "kernels/output.rs"]
mod output;
#[path = "kernels/residual.rs"]
mod residual;
#[path = "kernels/source.rs"]
mod source;

pub use intra::*;
pub use motion::*;
pub use output::*;
pub use residual::*;
pub use source::*;

use h264_dec::{DbMb, Mc, clip};

/// Every kernel with its parameter block, handed to `$m`.
macro_rules! h264_enc_kernels {
    ($m:ident, $($a:tt)*) => {
        $m! {
            $($a)*;
            h264_enc_load(Enc),
            h264_enc_adapt(Enc),
            h264_enc_halve(Enc),
            h264_enc_half_samples(Enc),
            h264_enc_coarse(Enc),
            h264_enc_coarsest(Enc),
            h264_enc_refine(Enc),
            h264_enc_full(Enc),
            h264_enc_sub(Enc), h264_enc_sub_best(Enc),
            h264_enc_bi(Enc),
            h264_enc_guess(Enc),
            h264_enc_decide(Enc),
            h264_enc_price(Enc),
            h264_enc_choose(Enc),
            h264_enc_commands(Enc),
            h264_enc_luma(Enc),
            h264_enc_chroma(Enc),
            h264_enc_settle(Enc),
            h264_enc_add(Enc),
            h264_enc_draft(Enc),
            h264_enc_try4(Enc),
            h264_enc_try8(Enc),
            h264_enc_try_chroma(Enc),
            h264_enc_pick(Enc),
            h264_enc_trial(Enc),
            h264_enc_commit(Enc),
            h264_enc_join(Enc),
            h264_enc_strengths(Enc),
            h264_enc_carry(Enc),
            h264_enc_sort(Enc),
            h264_enc_measure(Enc),
            h264_enc_place(Enc),
            h264_enc_write(Enc),
            h264_enc_inter(Pic),
            h264_enc_deblock_across(Pic),
            h264_enc_deblock_down(Pic),
            h264_enc_pack(Copy2),
        }
    };
}
pub(crate) use h264_enc_kernels;

/// How many pictures one launch can be for.
pub const PICTURES: usize = 4;

/// A launch's parameter block: several pictures that do not depend on each
/// other go through a kernel together. Most of a picture's launches are small
/// ones in a row, each waiting for the last, which leave a card almost idle;
/// and what a launch costs the CPU it then costs once.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Launch {
    /// Each picture's own parameter block.
    pub params: [*const u8; PICTURES],
    /// Where each one's items start among the launch's; past them all for a
    /// picture that is not there.
    pub starts: [u32; PICTURES],
    /// What its items count from.
    pub firsts: [u32; PICTURES],
}

impl Launch {
    /// The parameter block and the item that `item` of the launch is.
    ///
    /// # Safety
    /// The block is a `T`, for this item's picture.
    #[inline(always)]
    unsafe fn of<T>(&self, item: u32) -> (&T, u32) {
        let mut k = 0;
        let mut i = 1;
        while i < PICTURES {
            if item >= self.starts[i] {
                k = i;
            }
            i += 1;
        }
        // SAFETY: the caller's.
        let p = unsafe { &*self.params[k].cast::<T>() };
        (p, self.firsts[k].wrapping_add(item - self.starts[k]))
    }
}

/// Every kernel by the name it is launched by, with its own parameters.
mod single {
    pub use super::h264_dec::{
        Copy2, Pic, h264_deblock_across as h264_enc_deblock_across,
        h264_deblock_down as h264_enc_deblock_down, h264_inter as h264_enc_inter,
        h264_pack as h264_enc_pack,
    };
    pub use super::*;
}

macro_rules! launches {
    ($module:ident; $($name:ident($params:ident)),* $(,)?) => {
        $(
            /// The kernel of this name for several pictures.
            ///
            /// # Safety
            /// As the kernel, for each of them.
            pub unsafe fn $name(l: &super::Launch, item: u32) {
                // SAFETY: the caller's.
                unsafe {
                    let (p, item) = l.of::<$module::$params>(item);
                    $module::$name(p, item)
                }
            }
        )*
    };
}

/// The kernels as they are launched, for [`PICTURES`] at a time: whatever
/// their own parameters are, a launch's are a [`Launch`].
pub mod batch {
    use super::single;

    pub type Enc = super::Launch;
    pub type Pic = super::Launch;
    pub type Copy2 = super::Launch;

    super::h264_enc_kernels!(launches, single);
}

// ----------------------------------------------------------------------
// Parameters and records
// ----------------------------------------------------------------------

/// A vector, quarter samples unless said otherwise.
pub type Mv = [i16; 2];

/// One picture's launches. Sample buffers are laid out as the decoder's:
/// whole macroblocks, planes one after the other, no borders.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Enc {
    /// The picture as the caller handed it in.
    pub input: *const u8,
    /// The source.
    pub src: *mut u16,
    /// Its luma at 1/2, 1/4 and 1/8 size, one after the other.
    pub low: *mut u16,
    /// The reconstruction.
    pub cur: *mut u16,
    /// Its luma's full and half sample planes ([`SUB_PAD`]).
    pub half: *mut u16,
    /// Per list, the reference's `low`.
    pub low_ref: [*const u16; 2],
    /// Per list, the reference's `cur`.
    pub cur_ref: [*const u16; 2],
    /// Per list, the reference's `half`.
    pub half_ref: [*const u16; 2],
    /// Whole vectors at 1/8, 1/4 and 1/2 size: per list and level, one a
    /// macroblock.
    pub hints: *mut Mv,
    /// The best vector of each row of the first search.
    pub rows_best: *mut Best,
    /// What the nine vectors a step of [`h264_enc_sub`] tries cost, for each
    /// quarter of each rectangle: `((list * macroblocks + macroblock) *
    /// PARTS_ALL + part) * 9`.
    pub around: *mut u32,
    /// Nine a macroblock per list: the best vector of each [`RECTS`].
    pub best: *mut Best,
    /// Nine a macroblock: the cost of averaging the two lists' vectors.
    pub both: *mut u32,
    /// The intra estimate of each macroblock.
    pub guess: *mut u32,
    /// The motion field, and what the passes of `h264_enc_decide` make of
    /// it; the last is the picture's.
    pub motion: [*mut Motion; 3],
    /// The motion of list 1's picture.
    pub col: *const Motion,
    /// How each macroblock is coded.
    pub coded: *mut Coded,
    /// The rate-distortion change its luma and chroma residuals make.
    pub gain: *mut [f32; 2],
    /// What `h264_enc_choose` last weighed for a macroblock.
    pub weighed: *mut Weighed,
    /// Levels, `mb_coefs` a macroblock, blocks as the entropy coder has
    /// them. The DC levels of a chroma or `Intra_16x16` plane are at position
    /// 0 of its blocks.
    pub coef: *mut i16,
    /// Prediction commands, four a macroblock.
    pub mc: *mut Mc,
    /// Boundary strengths by macroblock.
    pub edges: *mut DbMb,
    /// The same in the order they are filtered in.
    pub sorted: *mut DbMb,
    /// Per macroblock, what the levels depend on: [`HAS_EDGE`] and so on.
    pub marks: *mut u8,
    /// Macroblock addresses, by intra level.
    pub intra_order: *const u32,
    /// How many there are, then where each level starts in them, and where
    /// the last one ends.
    pub intra_runs: *const u32,
    /// [`TRIED_ALL`] a macroblock: what the ways to predict it cost.
    pub tried: *mut f32,
    /// [`TILES`] a macroblock: its luma's samples and levels, each way it was
    /// coded, and room to work in.
    pub tiles: *mut u16,
    /// The same, by deblocking level.
    pub edge_order: *const u32,
    /// What the entropy coder reads of each macroblock before the rest.
    pub heads: *mut Head,
    /// The first payload word of each macroblock, in its row.
    pub place: *mut u32,
    /// The first payload word of each row, and of the one after the last.
    pub rows: *mut u32,
    /// The payload.
    pub words: *mut u16,
    /// Macroblocks across.
    pub mbw: u32,
    /// Macroblocks down.
    pub mbh: u32,
    /// Planes: 3, or 1.
    pub planes: u32,
    /// Where each plane starts, in samples.
    pub off: [u32; 3],
    /// Each plane's stride, and width.
    pub stride: [u32; 3],
    /// Each plane's height.
    pub height: [u32; 3],
    /// The width of the picture inside, per plane.
    pub seen_w: [u32; 3],
    /// Its height.
    pub seen_h: [u32; 3],
    /// Where each plane starts in `input`, in bytes.
    pub input_off: [u32; 3],
    /// Bytes per input sample.
    pub bytes: u32,
    /// The largest sample value.
    pub max: i32,
    /// `6 * (bit depth - 8)`.
    pub qp_bd: i32,
    /// A chroma macroblock's size in 4x4 blocks: 0 without chroma or where
    /// it is coded as luma.
    pub chroma_w: u32,
    /// See `chroma_w`.
    pub chroma_h: u32,
    /// Planes coded as luma: 1, or 3 (4:4:4).
    pub luma_planes: u32,
    /// Coefficients a macroblock has.
    pub mb_coefs: u32,
    /// Lists searched: 0, 1 or 2.
    pub lists: u32,
    /// 8-bit streams: transforms in 16-bit arithmetic.
    pub narrow: u32,
    /// The 8x8 transform may be used.
    pub t8x8: u32,
    /// The largest vertical vector either way, in quarter samples.
    pub mv_y: i32,
    /// The slice's quantiser.
    pub qp: i32,
    /// How far adaptive quantisation goes: steps per doubling of a
    /// macroblock's variance.
    pub adapt: f32,
    /// Costs of a bit at each quantiser, scaled to the depth.
    pub lambda: [Lambda; 52],
    /// The chroma quantiser of each luma one.
    pub qpc: [i8; 52],
}

/// What a bit is worth.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lambda {
    /// In SATD, times sixteen.
    pub satd: u32,
    /// In squared error.
    pub ssd: f32,
}

/// The best vector of one rectangle in one list.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Best {
    /// The vector.
    pub mv: Mv,
    /// Its cost, without any bits.
    pub cost: u32,
}

/// A skip or direct motion, and its cost.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Weighed {
    /// All list bits set for none yet.
    pub motion: Motion,
    /// Squared error and bits, in squared error.
    pub cost: f32,
}

/// A macroblock's motion, by 8x8 quarter.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Motion {
    /// Per quarter and list; zero where the list is not used.
    pub mv: [[Mv; 2]; 4],
    /// Which lists: bit 0, bit 1. None in an intra macroblock.
    /// (Not bytes: NVIDIA's compiler misreads a byte put on the stack in a pair.)
    pub dir: [u16; 4],
}

/// How a macroblock is coded.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Coded {
    /// The luma 4x4 blocks with coefficients, by raster; all of a quarter
    /// under the 8x8 transform.
    pub nz: u16,
    /// `K_*`.
    pub kind: u8,
    /// `transform_size_8x8_flag`.
    pub t8x8: u8,
    /// `CodedBlockPatternLuma`.
    pub cbp_luma: u8,
    /// `CodedBlockPatternChroma`.
    pub cbp_chroma: u8,
    /// The `Intra_16x16` mode.
    pub mode16: u8,
    /// `intra_chroma_pred_mode`.
    pub mode_c: u8,
    /// The 4x4 blocks' intra modes by raster, four bits each.
    pub modes: [u32; 2],
    /// The quarters whose co-located block stands still (B pictures).
    pub still: u8,
    /// The quantiser.
    pub qp: i8,
    /// Zero.
    pub pad: [u8; 2],
}

/// Inter, with its motion written out.
pub const K_INTER: u8 = 0;
/// `P_Skip` or `B_Skip`.
pub const K_SKIP: u8 = 1;
/// `B_Direct_16x16`.
pub const K_DIRECT: u8 = 2;
/// `Intra_4x4`.
pub const K_I4: u8 = 3;
/// `Intra_8x8`.
pub const K_I8: u8 = 4;
/// `Intra_16x16`.
pub const K_I16: u8 = 5;

/// [`Coded`] without what the payload has, and the payload's length.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Head {
    /// Bits 0-2 the kind, 3 the 8x8 transform, 4-7 and 8-9 the coded block
    /// patterns, 10-11 the `Intra_16x16` mode, 12-13 the chroma mode, 14 one
    /// motion for the whole macroblock, 16-23 the quarters' lists, 24-27
    /// [`Coded::still`].
    pub bits: u32,
    /// Words of payload.
    pub len: u16,
    /// The quantiser.
    pub qp: i16,
}

/// Some edge of the macroblock is filtered.
pub const HAS_EDGE: u8 = 1;
/// Its left edge is.
pub const HAS_LEFT: u8 = 2;
/// Its upper edge is.
pub const HAS_TOP: u8 = 4;
/// It is intra.
pub const IS_INTRA: u8 = 8;

/// In a macroblock's [`Enc::tried`]: its 4x4 blocks' costs, by raster, nine
/// modes each, in squared error;
pub const TRIED_4: u32 = 0;
/// its 8x8 blocks';
pub const TRIED_8: u32 = 144;
/// what each way to code its luma came to: by 4x4 blocks, by 8x8 ones, and
/// as `Intra_16x16` by each mode;
pub const TRIED_COST: u32 = 180;
/// the four modes of its subsampled chroma, as SATD, in luma's order;
pub const TRIED_CHROMA: u32 = 186;
/// its blocks' modes as its neighbours' see them, as `Coded::modes` has them;
pub const TRIED_SEEN: u32 = 190;
/// the blocks' modes of the first two of those ways;
pub const TRIED_MODES: u32 = 192;
/// the blocks with levels of all six, as `Coded::nz`;
pub const TRIED_NZ: u32 = 196;
/// what each of the last two planes asks of the coded block pattern.
pub const TRIED_CBP: u32 = 202;
/// How many there are.
pub const TRIED_ALL: u32 = 204;

/// Items of [`h264_enc_trial`] and [`h264_enc_commit`] from here on go by
/// colour.
pub const ROUGH: u32 = 1 << 31;
/// Without it, those with this are for the last two planes of 4:4:4.
pub const CODE: u32 = 1 << 30;
/// What there is to do to a macroblock in [`h264_enc_trial`].
pub const TRIALS: u32 = 8;
/// How many times a macroblock's luma is kept in [`Enc::tiles`].
pub const TILES: u32 = 7;

/// The border of the half-sample planes: beyond it every plane repeats its
/// outermost samples exactly, the six-tap filter reaching three out.
pub const SUB_PAD: i32 = 8;

/// The rectangles vectors are searched for, in 8x8 quarters: x, y, w, h.
/// The macroblock, its halves both ways, its quarters.
pub static RECTS: [[u8; 4]; 9] = [
    [0, 0, 2, 2],
    [0, 0, 2, 1],
    [0, 1, 2, 1],
    [0, 0, 1, 2],
    [1, 0, 1, 2],
    [0, 0, 1, 1],
    [1, 0, 1, 1],
    [0, 1, 1, 1],
    [1, 1, 1, 1],
];

impl Enc {
    /// Macroblocks in the picture.
    #[inline(always)]
    fn mbs(&self) -> u32 {
        self.mbw * self.mbh
    }

    /// The width and height of the luma plane.
    #[inline(always)]
    fn luma_size(&self) -> (i32, i32) {
        (self.stride[0] as i32, self.height[0] as i32)
    }

    /// Bits at `qp` in units of SATD costs.
    #[inline(always)]
    fn rate(&self, qp: i32, quarter_bits: u32) -> u32 {
        (self.lambda[(qp & 63) as usize % 52].satd * quarter_bits) >> 4
    }

    /// The first source sample of a plane's macroblock, from the plane
    /// buffer's start.
    #[inline(always)]
    fn mb_off(&self, plane: usize, mx: u32, my: u32) -> usize {
        let (w, h) = self.mb_size(plane);
        (self.off[plane] + my * h * self.stride[plane] + mx * w) as usize
    }

    /// A macroblock's size in a plane.
    #[inline(always)]
    fn mb_size(&self, plane: usize) -> (u32, u32) {
        if plane == 0 || self.luma_planes == 3 {
            (16, 16)
        } else {
            (self.chroma_w * 4, self.chroma_h * 4)
        }
    }
}

/// Quarter bits a vector difference takes with CABAC: a unary part up to
/// nine, then an Exp-Golomb suffix, and a sign. The shorter ones are priced
/// at what measured best over the test clips, somewhat below what they take:
/// a vector that follows the motion helps its neighbours' too.
#[inline(always)]
#[allow(
    clippy::manual_ilog2,
    reason = "the PTX is made without `core`, and `ilog2` has a panic for 0"
)]
fn mvd_bits(d: i32) -> u32 {
    let a = h264_dec::abs(d) as u32;
    if a == 0 {
        return 2;
    }
    if a < 9 {
        return 3 + 3 * a;
    }
    let k = 31 - (a - 1).leading_zeros();
    39 + 8 * (k - 1)
}

/// The same for both components.
#[inline(always)]
fn mv_bits(mv: Mv, pred: Mv) -> u32 {
    mvd_bits(i32::from(mv[0]) - i32::from(pred[0]))
        + mvd_bits(i32::from(mv[1]) - i32::from(pred[1]))
}

/// The middle one.
#[inline(always)]
fn median(a: i32, b: i32, c: i32) -> i32 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    clip(c, lo, hi)
}
