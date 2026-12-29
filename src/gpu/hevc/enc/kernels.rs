//! The H.265 encoder's kernels: what one work item does, and what it reads
//! and writes.
//!
//! Built natively and, by rivet's `cuda-kernels` crate, for an NVIDIA card,
//! like the decoder's (`hevc_dec`), whose helpers these call wherever a
//! decoder would do the same: `core` only, no item depending on another of
//! its launch, no panic left after optimisation.
//!
//! Costs are `f32`: squared error (or SATD) plus a Lagrangian times
//! estimated bits. Samples are integers throughout, so what a decoder must
//! reproduce does not depend on how a card rounds.
//!
//! Clause numbers are ITU-T H.265's.

#[cfg(doc)]
use super::hevc_dec;
use super::hevc_dec::{HevcPicture, HevcSao};

// (The paths are spelled out because `cuda-kernels` includes this file under
// another name, and the default ones would depend on it.)
#[path = "kernels/cost.rs"]
pub(crate) mod cost;
#[path = "kernels/decide.rs"]
mod decide;
#[path = "kernels/filter.rs"]
mod filter;
#[path = "kernels/intra.rs"]
mod intra;
#[path = "kernels/motion.rs"]
mod motion;
#[path = "kernels/pack.rs"]
mod pack;
#[path = "kernels/recon.rs"]
mod recon;
#[path = "kernels/source.rs"]
mod source;
#[path = "kernels/task.rs"]
mod task;
#[path = "kernels/transform.rs"]
pub(crate) mod transform;
#[path = "kernels/trial.rs"]
mod trial;

pub use decide::*;
pub use filter::*;
pub use intra::*;
pub use motion::*;
pub use pack::*;
pub use recon::*;
pub use source::*;
pub use task::*;
pub use trial::*;

/// A motion vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct HevcEncVector {
    /// Horizontal; whole luma samples in the coarse fields, quarters after.
    pub x: i16,
    /// Vertical.
    pub y: i16,
}

/// What the searches read of a reference, luma only and at 8 bits.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncLow {
    /// Its source at half, quarter and eighth size.
    pub planes: [*const u16; 3],
    /// It, finished, at every quarter of a sample: 16 planes of the
    /// picture's size, plane `4 * y + x` between by so many quarters. A
    /// prediction is looked up there, not computed, wherever it is only
    /// weighed.
    pub between: *const u8,
}

/// The best vector of a block into one reference.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncFound {
    /// Quarter samples.
    pub mv: HevcEncVector,
    /// SATD plus the vector's bits.
    pub cost: f32,
}

/// No reference, in [`HevcEncMotion::refs`].
pub const NO_REF: u16 = super::hevc_dec::NO_REF as u16;

/// Whole motion of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcEncMotion {
    /// Per list, zero where the list is not used.
    pub mv: [HevcEncVector; 2],
    /// Per list: the reference index, or `NO_REF`. Not bytes, though they
    /// would do: motion is copied 16 bits at a time, and NVIDIA's compiler
    /// (seen with drivers 580 and 595) gets a byte wrong that is read back
    /// from the stack where 16 bits were just put.
    pub refs: [u16; 2],
}

/// What intra prediction would do for a block.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncGuess {
    /// Squared error plus bits.
    pub cost: f32,
    /// Luma modes: one, or four of [`NXN`].
    pub modes: [u8; 4],
    /// [`WHOLE`], [`QUARTERS`] or [`NXN`].
    pub shape: u8,
    /// `intra_chroma_pred_mode`.
    pub chroma: u8,
    /// Unused.
    pub spare: [u8; 2],
}

/// The luma modes to weigh for a transform block, and what they came to.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncModes {
    /// SATD plus bits, the least first.
    pub satd: [f32; MODES_TRIED],
    /// The modes these are of.
    pub modes: [u32; MODES_TRIED],
    /// What coding the block costs with the best one, its bits included.
    pub cost: f32,
    /// That one.
    pub mode: u32,
    /// What it costs with the mode of the block of twice the size around
    /// it, without the mode's bits.
    pub quarter: f32,
}

/// The best way to leave a block without a residual.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncSkip {
    /// The motion of that: its own, or a neighbour's.
    pub motion: HevcEncMotion,
    /// The squared error and bits.
    pub cost: f32,
    /// The bits of the block's own motion, for a unit with a residual.
    pub bits: f32,
}

/// How many modes are worth a transform.
pub const MODES_TRIED: usize = 3;

/// What became of 4x4 coefficients.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncGroup {
    /// Squared error plus bits as quantised, in the coefficients' scale.
    pub cost: f32,
    /// The squared error of leaving them all.
    pub left: f32,
    /// 0 when no level is left; else `1 << 16`, the last row that has one
    /// times 256, and the last column.
    pub far: u32,
}

/// [`HevcEncUnit::shape`]: one transform block.
pub const WHOLE: u8 = 0;
/// [`HevcEncUnit::shape`]: four transform blocks.
pub const QUARTERS: u8 = 1;
/// [`HevcEncUnit::shape`]: `PART_NxN`, four luma predictions as well.
pub const NXN: u8 = 2;

/// [`HevcEncUnit::kind`]: predicted from other pictures.
pub const INTER: u8 = 0;
/// [`HevcEncUnit::kind`]: predicted from the samples around.
pub const INTRA: u8 = 1;

/// A coding unit, repeated for every 8x8 luma samples it covers (but
/// `shape`, which only the first holds once an inter unit is coded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcEncUnit {
    /// Its motion; no reference in either list for an intra unit.
    pub motion: HevcEncMotion,
    /// log2 of the size, 3 to 5.
    pub log2: u8,
    /// [`INTER`] or [`INTRA`].
    pub kind: u8,
    /// Intra luma modes.
    pub modes: [u8; 4],
    /// [`WHOLE`], [`QUARTERS`] or [`NXN`].
    pub shape: u8,
    /// `intra_chroma_pred_mode`.
    pub chroma: u8,
}

/// An intra transform block to code, in the order of dependencies. A chroma
/// one is Cb's and Cr's both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HevcEncTask {
    /// Position in the component's samples.
    pub x: u32,
    /// See `x`.
    pub y: u32,
    /// log2 of the size, 2 to 5.
    pub log2: u32,
    /// 0 for luma, 1 for chroma.
    pub comp: u32,
    /// The samples left of it that are there, from its first row down.
    pub left: u32,
    /// Those above, from its first column on.
    pub top: u32,
    /// The first of its places in the coefficient arrays.
    pub place: u32,
    /// Where its coded block flag goes in [`HevcEncPicture::cbf`]; that is
    /// also where its unit is, and which of the unit's blocks it is.
    pub cbf: u32,
    /// Luma's mode, as far as the source tells.
    pub mode: u32,
}

/// The numbers of a CTB and component in [`HevcEncPicture::tally`], from
/// [`TALLY_PARTS`] parts of it each: count and sum of the errors, for four
/// kinds of sample per edge class, and for 32 bands.
pub const TALLY: usize = TALLY_PARTS as usize * 2 * (4 * 4 + 32);
/// See [`TALLY`].
pub const TALLY_PARTS: u32 = 4;

/// The rows of the coarse search's square.
pub const COARSE_ROWS: u32 = 33;
/// The candidates a kernel weighs for a block, at most.
pub const SLOTS: usize = 25;
/// Intra blocks of one launch, at most.
pub const TASKS: u32 = 512;
/// The samples of a block's residuals on trial: six of 32x32, or ten of
/// 16x16.
pub const TASK_SAMPLES: usize = 6 << 10;
/// The samples around a block, twice: `8 * n + 8` for one of 32, or for two
/// of 16.
pub const TASK_LINES: usize = 272;

/// The coded block flags of 8x8 luma samples: four per component.
pub const CBF_CELL: usize = 12;

/// The parameter block of every kernel here.
///
/// Per-size arrays are indexed by log2 of the coding unit's size less 3 and
/// hold a value per block of that size, in raster order, partial blocks
/// along the right and lower edges included.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct HevcEncPicture {
    /// The picture as the decode kernels see it. `refs` is list 0's
    /// pictures, then list 1's.
    pub pic: HevcPicture,
    /// The caller's picture, planar.
    pub input: *const u8,
    /// The source, padded to the coded size.
    pub src: [*mut u16; 3],
    /// Its luma at 8 bits.
    pub src8: *mut u8,
    /// That at half, quarter and eighth size.
    pub low: [*mut u16; 3],
    /// The same of the references, in the order of `pic.refs`.
    pub ref_low: *const HevcEncLow,
    /// What [`HevcEncLow::between`] is going to be of this picture.
    pub between: *mut u8,
    /// The picture between its columns at 14 bits, by 1 to 3 quarters.
    pub halfway: *mut i16,
    /// The coarse vectors, reference after reference, whole samples, for
    /// every 16, 32 and 64 luma samples.
    pub coarse: [*mut HevcEncVector; 3],
    /// The best of each row of a search's square.
    pub rows: *mut HevcEncFound,
    /// What the 8x8 blocks of a block differ by for each candidate, by
    /// candidate, then block; only between a launch and the next.
    pub satd: *mut u16,
    /// The same as squared error.
    pub squares: *mut u32,
    /// Per size: the search's results, reference after reference.
    pub found: [*mut HevcEncFound; 3],
    /// Per size: the best motion.
    pub motion: [*mut HevcEncMotion; 3],
    /// Per size: what the block costs left as predicted.
    pub skip: [*mut HevcEncSkip; 3],
    /// Per size: what the block costs with its motion.
    pub inter: [*mut f32; 3],
    /// Per transform size from 4x4: the samples around each block of the
    /// source, `8 * n + 8` each (see `kernels/intra.rs`).
    pub lines: [*mut u16; 4],
    /// The same: the modes worth a try.
    pub modes: [*mut HevcEncModes; 4],
    /// The same: residuals being tried, block after block.
    pub trial_residual: [*mut i16; 4],
    /// Their coefficients.
    pub trial_work: [*mut i16; 4],
    /// What becomes of these.
    pub trial_groups: [*mut HevcEncGroup; 4],
    /// Per size: what intra prediction would do.
    pub guess: [*mut HevcEncGuess; 3],
    /// Per size: the cheapest cost of the block's area.
    pub best: [*mut f32; 3],
    /// Per size: [`SPLIT`], or the kind of unit to be.
    pub choice: [*mut u8; 3],
    /// The coding units, by 8x8 luma samples.
    pub units: *mut HevcEncUnit,
    /// Motion that would be better, by the same.
    pub next: *mut HevcEncMotion,
    /// Coded block flags, [`CBF_CELL`] per 8x8 luma samples.
    pub cbf: *mut u8,
    /// Coefficient levels, by component. A CTB's are together, inside it in
    /// z-order by 8x8 luma samples; so every transform block's are.
    pub levels: [*mut i16; 3],
    /// Scaled coefficients, in the same places.
    pub work: [*mut i16; 3],
    /// Residuals, in the same places.
    pub residual: [*mut i16; 3],
    /// What became of `work`'s coefficients, by component and 4x4 of them.
    pub groups: [*mut HevcEncGroup; 3],
    /// Luma's levels with every unit's transform in quarters, whose
    /// coefficients are in the largest size's `trial_work`.
    pub quarter_levels: *mut i16,
    /// Intra blocks to code.
    pub tasks: *const HevcEncTask,
    /// The samples around a launch's blocks, [`TASK_LINES`] each.
    pub task_lines: *mut u16,
    /// Residuals of these, [`TASK_SAMPLES`] each.
    pub task_residual: *mut i16,
    /// Their coefficients.
    pub task_work: *mut i16,
    /// These quantised.
    pub task_levels: *mut i16,
    /// What becomes of them, by 4x4.
    pub task_groups: *mut HevcEncGroup,
    /// What SAO could mend, [`TALLY`] numbers per CTB and component.
    pub tally: *mut i32,
    /// The SAO parameters.
    pub sao: *mut HevcSao,
    /// Where each CTB's part of `packed` is, in words; after them the
    /// lengths of the CTB rows and the length of the whole.
    pub offsets: *mut u32,
    /// The levels as they are handed to the CPU.
    pub packed: *mut u16,
    /// Reference pictures per list.
    pub refs: [u32; 2],
    /// Bytes per sample of `input`.
    pub bytes: u32,
    /// The picture's size as the caller has it, per component.
    pub shown_width: [u32; 3],
    /// See `shown_width`.
    pub shown_height: [u32; 3],
    /// `qP`, with the bit depth's offset, per component.
    pub qp: [u32; 3],
    /// Deblocking: `beta`, `tC` for bS 1 and 2, chroma's `tC`.
    pub beta: u32,
    /// See `beta`.
    pub tc: [u32; 3],
    /// The Lagrangian against squared error.
    pub lambda: f32,
    /// Chroma's own: its quantiser is finer at high QP.
    pub lambda_chroma: f32,
    /// The one against SATD, which is of samples at 8 bits.
    pub lambda_satd: f32,
    /// SAO's.
    pub lambda_sao: f32,
    /// What this launch does: log2 of the block size, or the pyramid's
    /// level.
    pub log2: u32,
    /// The step of a kernel that has several, or which of the blocks take
    /// part.
    pub pass: u32,
}

/// [`HevcEncPicture::choice`]: four smaller ones.
pub const SPLIT: u8 = 2;

/// Blocks of `1 << log2` samples along `n`.
#[inline(always)]
pub(crate) fn blocks(n: u32, log2: u32) -> u32 {
    (n + (1 << log2) - 1) >> log2
}

/// Units of 8x8 luma samples per row.
#[inline(always)]
fn cells_wide(p: &HevcEncPicture) -> usize {
    (p.pic.width[0] >> 3) as usize
}

/// Units of 8x8 luma samples in the picture.
#[inline(always)]
pub(crate) fn cells(p: &HevcEncPicture) -> u32 {
    (p.pic.width[0] >> 3) * (p.pic.height[0] >> 3)
}

/// A block of a unit's size, `1 << log2`.
#[derive(Clone, Copy)]
pub(crate) struct Block {
    /// log2 of the size, less 3.
    pub k: usize,
    pub log2: u32,
    /// Position in blocks.
    pub bx: u32,
    pub by: u32,
    /// Position in samples.
    pub x: u32,
    pub y: u32,
    /// Its number in the arrays of its size.
    pub index: usize,
    /// Blocks per row.
    pub wide: u32,
}

#[inline(always)]
pub(crate) fn block(p: &HevcEncPicture, log2: u32, bx: u32, by: u32) -> Block {
    let wide = blocks(p.pic.width[0], log2);
    Block {
        k: (log2 - 3) as usize,
        log2,
        bx,
        by,
        x: bx << log2,
        y: by << log2,
        index: (by * wide + bx) as usize,
        wide,
    }
}

impl Block {
    /// Whether all of it is in the picture.
    #[inline(always)]
    pub fn whole(&self, p: &HevcEncPicture) -> bool {
        self.x + (1 << self.log2) <= p.pic.width[0] && self.y + (1 << self.log2) <= p.pic.height[0]
    }

    /// Calls `f` with the number of every 8x8 luma samples in it.
    #[inline(always)]
    pub fn cells(&self, p: &HevcEncPicture, mut f: impl FnMut(usize)) {
        let n = 1usize << self.k;
        let wide = cells_wide(p);
        let first = (self.y >> 3) as usize * wide + (self.x >> 3) as usize;
        let mut i = 0;
        while i < n * n {
            f(first + (i >> self.k) * wide + (i & (n - 1)));
            i += 1;
        }
    }
}

/// The items of a kernel that has one per block of each unit size.
#[inline(always)]
#[must_use]
pub fn every_block(p: &HevcEncPicture) -> u32 {
    let of = |log2| blocks(p.pic.width[0], log2) * blocks(p.pic.height[0], log2);
    of(3) + of(4) + if p.pic.log2_ctb > 4 { of(5) } else { 0 }
}

/// Item `item` of them.
#[inline(always)]
pub(crate) fn block_of_all(p: &HevcEncPicture, item: u32) -> Option<Block> {
    let mut item = item;
    let mut log2 = 3;
    while log2 <= p.pic.log2_ctb {
        let wide = blocks(p.pic.width[0], log2).max(1);
        let n = wide * blocks(p.pic.height[0], log2);
        if item < n {
            return Some(block(p, log2, item % wide, item / wide));
        }
        item -= n;
        log2 += 1;
    }
    None
}

/// The items of a kernel that has one per 8x8 luma samples for each unit
/// size.
#[inline(always)]
#[must_use]
pub fn every_tile(p: &HevcEncPicture) -> u32 {
    cells(p) * (p.pic.log2_ctb - 2)
}

/// Item `item` of them: the block, the 8x8 samples' number and position.
#[inline(always)]
pub(crate) fn tile_of_all(p: &HevcEncPicture, item: u32) -> (Block, usize, (u32, u32)) {
    let n = cells(p).max(1);
    tile_of(p, 3 + item / n, item % n)
}

/// The same for 8x8 samples `cell` and blocks of `1 << log2`.
#[inline(always)]
pub(crate) fn tile_of(p: &HevcEncPicture, log2: u32, cell: u32) -> (Block, usize, (u32, u32)) {
    let wide = (p.pic.width[0] >> 3).max(1);
    let (cx, cy) = (cell % wide, cell / wide);
    let k = log2 - 3;
    (
        block(p, log2, cx >> k, cy >> k),
        cell as usize,
        (8 * cx, 8 * cy),
    )
}

/// The three low bits of `v` with zeros between them.
#[inline(always)]
pub(crate) fn spread(v: u32) -> u32 {
    (v & 1) | ((v & 2) << 1) | ((v & 4) << 2)
}

/// Whether the 4x4 block at (`xn`, `yn`) is decoded before the one at (`x`,
/// `y`), luma samples (6.4.1, for one slice and one tile).
#[inline(always)]
pub(crate) fn decoded_before(
    log2_ctb: u32,
    (w, h): (i32, i32),
    x: i32,
    y: i32,
    xn: i32,
    yn: i32,
) -> bool {
    if xn < 0 || yn < 0 || xn >= w || yn >= h {
        return false;
    }
    let (cx, cy, nx, ny) = (x >> log2_ctb, y >> log2_ctb, xn >> log2_ctb, yn >> log2_ctb);
    if (nx, ny) != (cx, cy) {
        return ny < cy || (ny == cy && nx < cx);
    }
    let m = (1 << log2_ctb) - 1;
    let z = |x: i32, y: i32| spread(((x & m) >> 2) as u32) | spread(((y & m) >> 2) as u32) << 1;
    z(xn, yn) < z(x, y)
}

/// How many samples left of the block of `n` luma samples at (`x`, `y`),
/// from its first row down, and above it, from its first column on, are
/// decoded before it. There are no gaps in them, and where there are both,
/// there is the corner.
#[inline(always)]
pub(crate) fn neighbours(log2_ctb: u32, size: (i32, i32), x: i32, y: i32, n: i32) -> (u32, u32) {
    let least = |a: i32, b: i32| if a < b { a } else { b };
    // The block below the one on the left, and the one right of that above,
    // are decoded before this one whole, or not at all.
    let below = if decoded_before(log2_ctb, size, x, y, x - 1, y + n) {
        least(n, size.1 - y - n)
    } else {
        0
    };
    let right = if decoded_before(log2_ctb, size, x, y, x + n, y - 1) {
        least(n, size.0 - x - n)
    } else {
        0
    };
    (
        if x > 0 { n + below } else { 0 } as u32,
        if y > 0 { n + right } else { 0 } as u32,
    )
}

/// Where the coefficients of the unit at (`x`, `y`) luma samples begin, for
/// luma; chroma's are at `>> (shift_x + shift_y)`.
#[inline(always)]
pub(crate) fn place(log2_ctb: u32, ctbs_wide: u32, x: u32, y: u32) -> u32 {
    let m = (1 << log2_ctb) - 1;
    let ctb = (y >> log2_ctb) * ctbs_wide + (x >> log2_ctb);
    let z = spread((x & m) >> 2) | spread((y & m) >> 2) << 1;
    (ctb << (2 * log2_ctb)) + (z << 4)
}

/// Calls macro `$m` with every kernel and its parameter block.
macro_rules! hevc_enc_kernels {
    ($m:ident, $($a:tt)*) => {
        $m! { $($a)*;
            hevc_enc_load(HevcEncPicture),
            hevc_enc_shrink(HevcEncPicture),
            hevc_enc_rows_between(HevcEncPicture),
            hevc_enc_between(HevcEncPicture),
            hevc_enc_coarse_rows(HevcEncPicture),
            hevc_enc_coarse(HevcEncPicture),
            hevc_enc_refine_rows(HevcEncPicture),
            hevc_enc_refine(HevcEncPicture),
            hevc_enc_start(HevcEncPicture),
            hevc_enc_window(HevcEncPicture),
            hevc_enc_fraction(HevcEncPicture),
            hevc_enc_choose(HevcEncPicture),
            hevc_enc_both(HevcEncPicture),
            hevc_enc_combine(HevcEncPicture),
            hevc_enc_smooth_tiles(HevcEncPicture),
            hevc_enc_smooth(HevcEncPicture),
            hevc_enc_skip_tiles(HevcEncPicture),
            hevc_enc_skip(HevcEncPicture),
            hevc_enc_inter_residual(HevcEncPicture),
            hevc_enc_try_inter(HevcEncPicture),
            hevc_enc_lines(HevcEncPicture),
            hevc_enc_mode_tiles(HevcEncPicture),
            hevc_enc_modes(HevcEncPicture),
            hevc_enc_intra_residual(HevcEncPicture),
            hevc_enc_tried(HevcEncPicture),
            hevc_enc_guess(HevcEncPicture),
            hevc_enc_trial_forward(HevcEncPicture),
            hevc_enc_trial_quantise(HevcEncPicture),
            hevc_enc_decide(HevcEncPicture),
            hevc_enc_spread(HevcEncPicture),
            hevc_enc_propose_tiles(HevcEncPicture),
            hevc_enc_propose(HevcEncPicture),
            hevc_enc_adopt(HevcEncPicture),
            hevc_enc_predict_luma(HevcEncPicture),
            hevc_enc_predict_chroma(HevcEncPicture),
            hevc_enc_residual(HevcEncPicture),
            hevc_enc_forward(HevcEncPicture),
            hevc_enc_quantise(HevcEncPicture),
            hevc_enc_shape(HevcEncPicture),
            hevc_enc_rebuild(HevcEncPicture),
            hevc_enc_task_lines(HevcEncPicture),
            hevc_enc_task_try(HevcEncPicture),
            hevc_enc_task_forward(HevcEncPicture),
            hevc_enc_task_quantise(HevcEncPicture),
            hevc_enc_task_rebuild(HevcEncPicture),
            hevc_enc_deblock(HevcEncPicture),
            hevc_enc_sao(HevcEncPicture),
            hevc_enc_tally(HevcEncPicture),
            hevc_enc_measure(HevcEncPicture),
            hevc_enc_count(HevcEncPicture),
            hevc_enc_place(HevcEncPicture),
            hevc_enc_total(HevcEncPicture),
            hevc_enc_pack(HevcEncPicture),
        }
    };
}
pub(crate) use hevc_enc_kernels;
