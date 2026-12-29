//! Motion: a hierarchical search in all references at once, and the choice
//! between references, lists and both.
//!
//! The pyramids are of source pictures (a reference's is there already when
//! it was coded); from the full size on the search is in the reconstructed
//! references, in the planes `hevc_enc_between` made of them.
//!
//! No item does more than compare a few dozen small blocks: one kernel has an
//! item for every 8x8 samples and writes what they differ by for every
//! candidate of the block they are in, the next adds that up per block and
//! chooses. Both find the candidates in the same way, from what neither of
//! them writes.

use super::super::hevc_dec::{abs, clip3};
use super::cost::{same_motion, satd8, sizes, vector_bits};
use super::source::low_size;
use super::{
    Block, COARSE_ROWS, HevcEncFound, HevcEncMotion, HevcEncPicture, HevcEncVector, NO_REF,
    block_of_all, blocks, cells, tile_of, tile_of_all,
};

/// A cost no real one reaches.
pub(crate) const NEVER: f32 = 1e30;

const ZERO: HevcEncVector = HevcEncVector { x: 0, y: 0 };

// ----------------------------------------------------------------------
// The coarse search
// ----------------------------------------------------------------------

/// How far the first search goes, in samples at an eighth of the size.
const REACH: i32 = COARSE_ROWS as i32 / 2;
/// How often a finer level's search may move on by one.
const DESCENT: i32 = 4;
/// The furthest a vector gets, in quarter samples: the first search, the
/// descents at a quarter and at half the size, and per unit size `WINDOW`
/// whole samples, less than one in fractions and a half in rounding.
pub const LONGEST: u16 = 4 * (8 * REACH + 4 * DESCENT + 2 * DESCENT + 3 * (WINDOW + 2)) as u16;
/// How far 16x16 luma samples are searched for on their own, in samples at
/// half the size.
const NEAR: i32 = NEAR_ROWS as i32 / 2;
/// The rows of that.
pub const NEAR_ROWS: u32 = 17;

/// log2 of the luma samples a cell of [`HevcEncPicture::coarse`]`[level]`
/// covers.
#[inline(always)]
#[must_use]
pub fn coarse_log2(level: u32) -> u32 {
    4 + level
}

/// The cells of that level.
#[inline(always)]
pub(crate) fn field_size(p: &HevcEncPicture, level: u32) -> (u32, u32) {
    (
        blocks(p.pic.width[0], coarse_log2(level)),
        blocks(p.pic.height[0], coarse_log2(level)),
    )
}

/// The sum of absolute differences of a cell at pyramid level `level`,
/// moved by (`dx`, `dy`) samples there in reference `r`.
#[inline(always)]
unsafe fn low_sad(
    p: &HevcEncPicture,
    level: u32,
    r: u32,
    (cx, cy): (u32, u32),
    dx: i32,
    dy: i32,
) -> i32 {
    unsafe {
        let (w, h) = low_size(p, level);
        let (w, h) = (w as i32, h as i32);
        let cur = *p.low.get_unchecked(level as usize);
        let of = &*p.ref_low.add(r as usize);
        let of = *of.planes.get_unchecked(level as usize);
        let (x0, y0) = ((cx * 8) as i32, (cy * 8) as i32);
        let mut sad = 0;
        let mut y = y0;
        while y < y0 + 8 && y < h {
            let a = cur.add((y * w) as usize);
            let b = of.add((clip3(0, h - 1, y + dy) * w) as usize);
            let mut x = x0;
            while x < x0 + 8 && x < w {
                let r = *b.add(clip3(0, w - 1, x + dx) as usize);
                sad += abs(i32::from(*a.add(x as usize)) - i32::from(r));
                x += 1;
            }
            y += 1;
        }
        sad
    }
}

/// [`low_sad`] of a cell for every `dx` from `-(N / 2)` on at once, each
/// sample read once.
/// The arrays are indexed by constants alone, and so stay in registers.
macro_rules! row_sads {
    ($name:ident, $n:literal, $wide:literal, [$($d:literal)*]) => {
        #[inline(always)]
        unsafe fn $name(
            p: &HevcEncPicture,
            level: u32,
            r: u32,
            (cx, cy): (u32, u32),
            dy: i32,
        ) -> [i32; $n] {
            unsafe {
                let (w, h) = low_size(p, level);
                let (w, h) = (w as i32, h as i32);
                let cur = *p.low.get_unchecked(level as usize);
                let of = &*p.ref_low.add(r as usize);
                let of = *of.planes.get_unchecked(level as usize);
                let (x0, y0) = ((cx * 8) as i32, (cy * 8) as i32);
                let mut sad = [0; $n];
                let mut y = y0;
                while y < y0 + 8 && y < h {
                    let a = cur.add((y * w) as usize);
                    let b = of.add((clip3(0, h - 1, y + dy) * w) as usize);
                    // Past the edge there is nothing to compare.
                    let there = |i: i32| x0 + i < w;
                    let at = |i: i32| {
                        if there(i) { i32::from(*a.add((x0 + i) as usize)) } else { 0 }
                    };
                    let a = [at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)];
                    let near: [i32; $wide] = core::array::from_fn(|i| {
                        let x = x0 + i as i32 - $n / 2;
                        i32::from(*b.add(clip3(0, w - 1, x) as usize))
                    });
                    $(
                        let of = |i: usize| {
                            if there(i as i32) { abs(a[i] - near[$d + i]) } else { 0 }
                        };
                        sad[$d] += of(0) + of(1) + of(2) + of(3) + of(4) + of(5) + of(6) + of(7);
                    )*
                    y += 1;
                }
                sad
            }
        }
    };
}

row_sads!(near_sads, 17, 24, [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16]);
row_sads!(far_sads, 33, 40, [
    0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16
    17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
]);

/// Every reference together, one after the other in each launch.
#[inline(always)]
fn all_refs(p: &HevcEncPicture) -> u32 {
    p.refs[0] + p.refs[1]
}

/// The items of [`hevc_enc_coarse_rows`] (`rows`) or [`hevc_enc_coarse`].
#[inline(always)]
#[must_use]
pub fn coarse_items(p: &HevcEncPicture, rows: bool) -> u32 {
    let (w, h) = field_size(p, 2);
    w * h * all_refs(p) * if rows { COARSE_ROWS } else { 1 }
}

/// Searches a cell of 64x64 luma samples in a reference along one row of the
/// square of `REACH` samples at an eighth of the size.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_coarse_rows(p: &HevcEncPicture, item: u32) {
    let (wide, high) = field_size(p, 2);
    let (cell, dy) = (item / COARSE_ROWS, (item % COARSE_ROWS) as i32 - REACH);
    let area = (wide * high).max(1);
    let (r, at) = (cell / area, cell % area);
    let at = (at % wide.max(1), at / wide.max(1));
    unsafe {
        let sads = far_sads(p, 2, r, at, dy);
        let mut best = (NEVER, 0);
        let mut dx = -REACH;
        while dx <= REACH {
            let far = (i32::from(dx != 0) + i32::from(dy != 0)) as f32;
            let cost = *sads.get_unchecked((dx + REACH) as usize) as f32
                + p.lambda_satd * (far * 2.0 + 0.125 * (abs(dx) + abs(dy)) as f32);
            if cost < best.0 {
                best = (cost, dx);
            }
            dx += 1;
        }
        *p.rows.add(item as usize) = HevcEncFound {
            mv: HevcEncVector {
                x: best.1 as i16,
                y: dy as i16,
            },
            cost: best.0,
        };
    }
}

/// The best of `count` rows from `first`.
#[inline(always)]
unsafe fn best_row(p: &HevcEncPicture, first: usize, count: usize) -> (f32, i32, i32) {
    let mut best = (NEVER, 0, 0);
    let mut i = 0;
    while i < count {
        let row = unsafe { &*p.rows.add(first + i) };
        if row.cost < best.0 {
            best = (row.cost, i32::from(row.mv.x), i32::from(row.mv.y));
        }
        i += 1;
    }
    best
}

/// The best of what [`hevc_enc_coarse_rows`] found for a cell.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_coarse(p: &HevcEncPicture, item: u32) {
    unsafe {
        let rows = COARSE_ROWS as usize;
        let best = best_row(p, item as usize * rows, rows);
        *p.coarse[2].add(item as usize) = HevcEncVector {
            x: (best.1 * 8) as i16,
            y: (best.2 * 8) as i16,
        };
    }
}

/// The vectors a field holds around cell (`cx`, `cy`): `k` counts the cell
/// itself, then the eight around it; none outside the picture.
#[inline(always)]
unsafe fn around(
    field: *const HevcEncVector,
    (wide, high): (u32, u32),
    cx: u32,
    cy: u32,
    k: u32,
) -> Option<HevcEncVector> {
    // The cell, its sides, its corners.
    let (dx, dy) = match k {
        0 => (0, 0),
        1 => (-1, 0),
        2 => (1, 0),
        3 => (0, -1),
        4 => (0, 1),
        5 => (-1, -1),
        6 => (1, -1),
        7 => (-1, 1),
        _ => (1, 1),
    };
    let (x, y) = (cx as i32 + dx, cy as i32 + dy);
    if x < 0 || y < 0 || x >= wide as i32 || y >= high as i32 {
        return None;
    }
    Some(unsafe { *field.add((y as u32 * wide + x as u32) as usize) })
}

/// The items of [`hevc_enc_refine_rows`] (`rows`), or of [`hevc_enc_refine`]
/// for level `level`.
#[inline(always)]
#[must_use]
pub fn refine_items(p: &HevcEncPicture, level: u32, rows: bool) -> u32 {
    let (w, h) = field_size(p, level);
    w * h * all_refs(p) * if rows { NEAR_ROWS } else { 1 }
}

/// Searches a cell of 16x16 luma samples along one row of the square of
/// `NEAR` samples at half the size: small things that move unlike what is
/// around them are nowhere in the vectors of coarser levels.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_refine_rows(p: &HevcEncPicture, item: u32) {
    let (wide, high) = field_size(p, 0);
    let (cell, dy) = (item / NEAR_ROWS, (item % NEAR_ROWS) as i32 - NEAR);
    let area = (wide * high).max(1);
    let (r, at) = (cell / area, cell % area);
    let at = (at % wide.max(1), at / wide.max(1));
    unsafe {
        let sads = near_sads(p, 0, r, at, dy);
        let mut best = (NEVER, 0);
        let mut dx = -NEAR;
        while dx <= NEAR {
            let sad = *sads.get_unchecked((dx + NEAR) as usize);
            let cost = sad as f32 + p.lambda_satd * 4.0;
            if cost < best.0 {
                best = (cost, dx);
            }
            dx += 1;
        }
        *p.rows.add(item as usize) = HevcEncFound {
            mv: HevcEncVector {
                x: best.1 as i16,
                y: dy as i16,
            },
            cost: best.0,
        };
    }
}

/// Refines the vectors of level `p.log2` + 1 at level `p.log2`: the best of
/// those around, for the last level also of what [`hevc_enc_refine_rows`]
/// found, and where descending from it ends.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_refine(p: &HevcEncPicture, item: u32) {
    let level = p.log2;
    let (wide, high) = field_size(p, level);
    let area = (wide * high).max(1);
    let (r, at) = (item / area, item % area);
    let (cx, cy) = (at % wide.max(1), at / wide.max(1));
    unsafe {
        let up = field_size(p, level + 1);
        let above = (*p.coarse.get_unchecked(level as usize + 1))
            .add((r * up.0 * up.1) as usize)
            .cast_const();
        let mut best = (NEVER, 0, 0);
        let mut k = 0;
        while k < 10 {
            let v = if k == 9 {
                Some(ZERO)
            } else {
                around(above, up, cx >> 1, cy >> 1, k)
            };
            if let Some(v) = v {
                let (dx, dy) = (i32::from(v.x) >> (level + 1), i32::from(v.y) >> (level + 1));
                // Neighbours mostly agree.
                if k == 0 || dx != best.1 || dy != best.2 {
                    let own = if k == 0 { 0.0 } else { 2.0 };
                    let cost = low_sad(p, level, r, (cx, cy), dx, dy) as f32 + p.lambda_satd * own;
                    if cost < best.0 {
                        best = (cost, dx, dy);
                    }
                }
            }
            k += 1;
        }
        if level == 0 {
            let rows = NEAR_ROWS as usize;
            let near = best_row(p, item as usize * rows, rows);
            if near.0 < best.0 {
                best = near;
            }
        }
        let mut step = 0;
        while step < DESCENT {
            let from = best;
            let mut k = 0;
            while k < 9 {
                let (dx, dy) = (from.1 + k % 3 - 1, from.2 + k / 3 - 1);
                if k != 4 {
                    let cost = low_sad(p, level, r, (cx, cy), dx, dy) as f32 + p.lambda_satd * 2.0;
                    if cost < best.0 {
                        best = (cost, dx, dy);
                    }
                }
                k += 1;
            }
            if best.1 == from.1 && best.2 == from.2 {
                break;
            }
            step += 1;
        }
        *(*p.coarse.get_unchecked(level as usize)).add(item as usize) = HevcEncVector {
            x: (best.1 << (level + 1)) as i16,
            y: (best.2 << (level + 1)) as i16,
        };
    }
}

// ----------------------------------------------------------------------
// Prediction, looked up
// ----------------------------------------------------------------------

/// A reference seen from a block that moved.
#[derive(Clone, Copy)]
struct Moved {
    /// The plane between the samples by as much as the vector is.
    plane: *const u8,
    /// Its whole samples.
    dx: i32,
    dy: i32,
}

#[inline(always)]
unsafe fn moved(p: &HevcEncPicture, r: u32, mx: i32, my: i32) -> Moved {
    unsafe {
        let area = p.pic.width[0] as usize * p.pic.height[0] as usize;
        let of = (*p.ref_low.add(r as usize)).between;
        Moved {
            plane: of.add(((my & 3) * 4 + (mx & 3)) as usize * area),
            dx: mx >> 2,
            dy: my >> 2,
        }
    }
}

/// Eight samples of 8 bits, the first in the lowest bits.
#[derive(Clone, Copy)]
pub(crate) struct Eight(pub u64);

impl Eight {
    /// Those from `x` on in a row of a plane, all inside. (Rows are a
    /// multiple of eight long, and begin at one.)
    #[inline(always)]
    #[allow(
        clippy::cast_ptr_alignment,
        reason = "rows begin at a multiple of eight samples, and `x` is one or is rounded to one"
    )]
    pub unsafe fn load(row: *const u8, x: usize) -> Eight {
        let past = (x & 7) as u32;
        unsafe {
            let first = row.add(x & !7).cast::<u64>();
            let second = row.add((x + 7) & !7).cast::<u64>();
            let (a, b) = (u64::from_le(*first), u64::from_le(*second));
            // Aligned, both are the same, and `b` is shifted out.
            Eight(a >> (8 * past) | (b << 8) << (56 - 8 * past))
        }
    }

    /// The means of two, rounded up.
    #[inline(always)]
    pub fn mean(self, b: Eight) -> Eight {
        Eight((self.0 | b.0) - (((self.0 ^ b.0) >> 1) & 0x7f7f_7f7f_7f7f_7f7f))
    }

    /// Four of them: from the first on, or from the fifth.
    #[inline(always)]
    pub fn four(self, second: bool) -> [i32; 4] {
        let v = if second { self.0 >> 32 } else { self.0 } as u32;
        let of = |i: u32| (v >> (8 * i) & 255) as i32;
        [of(0), of(1), of(2), of(3)]
    }

    /// Each less that of `b`, two in a number: 0 and 4, 1 and 5 and so on.
    #[inline(always)]
    pub fn less(self, b: Eight) -> [i32; 4] {
        let pair = |v: u64, i: u32| {
            let (low, high) = (v as u32, (v >> 32) as u32);
            ((low >> (8 * i) & 255) | (high >> (8 * i) & 255) << 16) as i32
        };
        let of = |i: u32| pair(self.0, i) - pair(b.0, i);
        [of(0), of(1), of(2), of(3)]
    }
}

impl Moved {
    /// The eight samples from (`x`, `y`) on; outside the picture the nearest
    /// inside.
    #[inline(always)]
    unsafe fn row(&self, p: &HevcEncPicture, x: i32, y: i32) -> Eight {
        let (w, h) = (p.pic.width[0] as i32, p.pic.height[0] as i32);
        unsafe {
            let row = self.plane.add((clip3(0, h - 1, y + self.dy) * w) as usize);
            let x = x + self.dx;
            if x >= 0 && x + 8 <= w {
                return Eight::load(row, x as usize);
            }
            let mut v = 0;
            let mut i = 0;
            while i < 8 {
                v |= u64::from(*row.add(clip3(0, w - 1, x + i) as usize)) << (8 * i);
                i += 1;
            }
            Eight(v)
        }
    }
}

/// What a motion predicts, at 8 bits. Of two references the mean: a decoder
/// takes it before it rounds them, which can make a difference of one.
#[derive(Clone, Copy)]
pub(crate) struct Prediction {
    a: Moved,
    b: Moved,
    both: bool,
}

#[inline(always)]
pub(crate) unsafe fn prediction(p: &HevcEncPicture, m: &HevcEncMotion) -> Prediction {
    unsafe {
        let of = |list: usize| {
            let (r, mv) = if list == 0 {
                (u32::from(m.refs[0]), m.mv[0])
            } else {
                (u32::from(m.refs[1]) + p.refs[0], m.mv[1])
            };
            moved(p, r, i32::from(mv.x), i32::from(mv.y))
        };
        let (l0, l1) = (m.refs[0] != NO_REF, m.refs[1] != NO_REF);
        let a = of(usize::from(!l0));
        Prediction {
            a,
            b: if l0 && l1 { of(1) } else { a },
            both: l0 && l1,
        }
    }
}

impl Prediction {
    /// Whether the 8x8 samples at (`x`, `y`) come from inside the first
    /// reference. Outside, what a decoder interpolates is all the same.
    #[inline(always)]
    pub fn inside(&self, p: &HevcEncPicture, x: i32, y: i32) -> bool {
        let (x, y) = (x + self.a.dx, y + self.a.dy);
        let (w, h) = (p.pic.width[0] as i32, p.pic.height[0] as i32);
        x >= 0 && y >= 0 && x + 8 <= w && y + 8 <= h
    }

    /// The eight samples from (`x`, `y`) on.
    #[inline(always)]
    pub unsafe fn row(&self, p: &HevcEncPicture, x: i32, y: i32) -> Eight {
        unsafe {
            let a = self.a.row(p, x, y);
            if self.both {
                a.mean(self.b.row(p, x, y))
            } else {
                a
            }
        }
    }
}

/// Eight samples of the source at 8 bits; `x` is a multiple of 8.
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "rows begin at a multiple of eight samples, and `x` is one or is rounded to one"
)]
unsafe fn source(p: &HevcEncPicture, x: i32, y: i32) -> Eight {
    unsafe {
        let row = p.src8.add(y as usize * p.pic.width[0] as usize);
        Eight(u64::from_le(*row.add(x as usize).cast::<u64>()))
    }
}

/// The squared error of the 8x8 samples at (`x`, `y`).
#[inline(always)]
pub(crate) unsafe fn tile_squares(p: &HevcEncPicture, at: (u32, u32), m: &Prediction) -> u32 {
    let (x, y) = (at.0 as i32, at.1 as i32);
    let mut s = 0;
    let mut j = 0;
    while j < 8 {
        let d = unsafe { source(p, x, y + j).less(m.row(p, x, y + j)) };
        let of = |v: i32| {
            let low = i32::from(v as i16);
            let high = (v - low) >> 16;
            low * low + high * high
        };
        s += of(d[0]) + of(d[1]) + of(d[2]) + of(d[3]);
        j += 1;
    }
    s as u32
}

/// Their SATD.
#[inline(always)]
pub(crate) unsafe fn motion_satd(p: &HevcEncPicture, at: (u32, u32), m: &HevcEncMotion) -> u16 {
    let (x, y) = (at.0 as i32, at.1 as i32);
    unsafe {
        let m = prediction(p, m);
        satd8(|j| source(p, x, y + j).less(m.row(p, x, y + j))) as u16
    }
}

/// What a block's 8x8 samples differ by for a candidate, added up: row
/// `row` of [`HevcEncPicture::satd`], whose rows are `wide` long.
#[inline(always)]
pub(crate) unsafe fn sum_satd(p: &HevcEncPicture, b: &Block, row: usize, wide: usize) -> f32 {
    let mut sum = 0u32;
    b.cells(p, |c| {
        sum += u32::from(unsafe { *p.satd.add(row * wide + c) });
    });
    sum as f32
}

/// The same of [`HevcEncPicture::squares`], in squared samples of the
/// picture's depth.
#[inline(always)]
pub(crate) unsafe fn sum_squares(p: &HevcEncPicture, b: &Block, row: usize, wide: usize) -> f32 {
    let mut sum = 0u32;
    b.cells(p, |c| {
        sum += unsafe { *p.squares.add(row * wide + c) };
    });
    sum as f32 * (1u32 << (2 * (p.pic.bit_depth[0] - 8))) as f32
}

// ----------------------------------------------------------------------
// The search at full size
// ----------------------------------------------------------------------

/// How far the whole samples around the best start are searched.
const WINDOW: i32 = 2;
/// The candidates of the search's steps ([`HevcEncPicture::pass`]): starts,
/// the window, halves and quarters.
const COUNTS: [u32; 4] = [11, 25, 9, 8];

/// A block being searched for in a reference.
struct Searched {
    /// Its place in the arrays of its size.
    at: usize,
    r: u32,
    /// The vector it starts from; that of the block it is in, if it is.
    own: HevcEncVector,
    from: HevcEncVector,
    /// The cell its middle is in.
    cell: (u32, u32),
}

#[inline(always)]
unsafe fn searched(p: &HevcEncPicture, b: Block, r: u32) -> Searched {
    unsafe {
        let (w, h) = (p.pic.width[0], p.pic.height[0]);
        let size = field_size(p, 0);
        let half = 1 << (b.log2 - 1);
        let (cx, cy) = ((b.x + half) >> 4, (b.y + half) >> 4);
        let cell = (
            if cx < size.0 { cx } else { size.0 - 1 },
            if cy < size.1 { cy } else { size.1 - 1 },
        );
        let field = p.coarse[0].add((r * size.0 * size.1) as usize);
        let own = *field.add((cell.1 * size.0 + cell.0) as usize);
        let own = HevcEncVector {
            x: own.x << 2,
            y: own.y << 2,
        };
        // The vector of the enclosing block, which neighbours most likely
        // share: what the bits are counted from.
        let from = if b.log2 < p.pic.log2_ctb {
            let up = blocks(w, b.log2 + 1);
            let at = (r * blocks(h, b.log2 + 1) + (b.by >> 1)) * up + (b.bx >> 1);
            (*(*p.found.get_unchecked(b.k + 1)).add(at as usize)).mv
        } else {
            own
        };
        Searched {
            at: (r * blocks(h, b.log2) * b.wide) as usize + b.index,
            r,
            own,
            from,
            cell,
        }
    }
}

impl Searched {
    /// Candidate `c` of step `step`, given the best before it.
    #[inline(always)]
    unsafe fn candidate(
        &self,
        p: &HevcEncPicture,
        step: u32,
        c: u32,
        best: HevcEncVector,
    ) -> Option<(i32, i32)> {
        let c = c as i32;
        let (bx, by) = (i32::from(best.x), i32::from(best.y));
        if step == 0 {
            let size = field_size(p, 0);
            let v = if c == 9 {
                Some(ZERO)
            } else if c == 10 {
                Some(HevcEncVector {
                    x: (self.from.x + 2) >> 2,
                    y: (self.from.y + 2) >> 2,
                })
            } else {
                unsafe {
                    let field = p.coarse[0].add((self.r * size.0 * size.1) as usize);
                    around(field, size, self.cell.0, self.cell.1, c as u32)
                }
            };
            v.map(|v| (4 * i32::from(v.x), 4 * i32::from(v.y)))
        } else if step == 1 {
            let side = 2 * WINDOW + 1;
            Some((bx + 4 * (c % side - WINDOW), by + 4 * (c / side - WINDOW)))
        } else {
            // The best itself is known by the last step.
            let c = if step == 3 && c >= 4 { c + 1 } else { c };
            let far = if step == 2 { 2 } else { 1 };
            Some((bx + far * (c % 3 - 1), by + far * (c / 3 - 1)))
        }
    }
}

/// The items of the search's tile kernels for a unit size, all references.
#[inline(always)]
#[must_use]
pub fn search_tiles(p: &HevcEncPicture) -> u32 {
    cells(p) * all_refs(p)
}

#[inline(always)]
unsafe fn search_tile(p: &HevcEncPicture, item: u32, step: u32) {
    let n = cells(p).max(1);
    let r = item / n;
    let (b, cell, at) = tile_of(p, p.log2, item % n);
    if !b.whole(p) {
        return;
    }
    unsafe {
        let s = searched(p, b, r);
        let best = (*(*p.found.get_unchecked(b.k)).add(s.at)).mv;
        let count = *COUNTS.as_ptr().add(step as usize);
        let mut c = 0;
        while c < count {
            if let Some((mx, my)) = s.candidate(p, step, c, best) {
                let m = moved(p, r, mx, my);
                let (x, y) = (at.0 as i32, at.1 as i32);
                let of = |j: i32| source(p, x, y + j).less(m.row(p, x, y + j));
                let v = if step < 2 {
                    // Whole samples: plain differences.
                    let mut sad = 0;
                    let mut j = 0;
                    while j < 8 {
                        let d = of(j);
                        sad += sizes(d[0]) + sizes(d[1]) + sizes(d[2]) + sizes(d[3]);
                        j += 1;
                    }
                    sad
                } else {
                    satd8(of)
                } as u16;
                *p.satd.add(((r * count + c) * n) as usize + cell) = v;
            }
            c += 1;
        }
    }
}

/// What 8x8 samples of a block of `1 << p.log2` differ by from a reference
/// at the vectors its search may start with: those around it in the finest
/// coarse field, none, and the enclosing block's.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_start(p: &HevcEncPicture, item: u32) {
    unsafe { search_tile(p, item, 0) }
}

/// The same for the whole samples around the best of these.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_window(p: &HevcEncPicture, item: u32) {
    unsafe { search_tile(p, item, 1) }
}

/// The same by SATD for the halves (`p.pass` 2) or the quarters (3) around.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_fraction(p: &HevcEncPicture, item: u32) {
    unsafe { search_tile(p, item, if p.pass == 2 { 2 } else { 3 }) }
}

/// Chooses the best vector of a block of `1 << p.log2` in a reference by
/// what the launch before found for step `p.pass`.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_choose(p: &HevcEncPicture, item: u32) {
    let step = p.pass & 3;
    let wide = blocks(p.pic.width[0], p.log2).max(1);
    let of = (wide * blocks(p.pic.height[0], p.log2)).max(1);
    let (r, at) = (item / of, item % of);
    let b = super::block(p, p.log2, at % wide, at / wide);
    unsafe {
        let s = searched(p, b, r);
        let out = (*p.found.get_unchecked(b.k)).add(s.at);
        if !b.whole(p) {
            // No unit of this size here; smaller ones look at its vector.
            *out = HevcEncFound {
                mv: s.own,
                cost: NEVER,
            };
            return;
        }
        let before = *out;
        let mut best = if step == 3 {
            (before.cost, i32::from(before.mv.x), i32::from(before.mv.y))
        } else {
            (NEVER, 0, 0)
        };
        let count = *COUNTS.as_ptr().add(step as usize);
        let n = cells(p) as usize;
        let mut c = 0;
        while c < count {
            if let Some((mx, my)) = s.candidate(p, step, c, before.mv) {
                let v = HevcEncVector {
                    x: mx as i16,
                    y: my as i16,
                };
                let cost = sum_satd(p, &b, (r * count + c) as usize, n)
                    + p.lambda_satd * vector_bits(v, s.from) as f32;
                if cost < best.0 {
                    best = (cost, mx, my);
                }
            }
            c += 1;
        }
        *out = HevcEncFound {
            mv: HevcEncVector {
                x: best.1 as i16,
                y: best.2 as i16,
            },
            cost: best.0,
        };
    }
}

// ----------------------------------------------------------------------
// Between references, and between neighbours
// ----------------------------------------------------------------------

/// The best of each list for a block, and their costs.
#[inline(always)]
unsafe fn best_of_lists(p: &HevcEncPicture, b: &Block) -> (HevcEncMotion, [f32; 2]) {
    let area = b.wide * blocks(p.pic.height[0], b.log2);
    let of = |list: usize| {
        let (count, first) = if list == 0 {
            (p.refs[0], 0)
        } else {
            (p.refs[1], p.refs[0])
        };
        let mut best = (NEVER, ZERO, NO_REF);
        let mut r = 0;
        while r < count {
            let f = unsafe {
                *(*p.found.get_unchecked(b.k)).add(((first + r) * area) as usize + b.index)
            };
            let c = f.cost + p.lambda_satd * r as f32;
            if c < best.0 || r == 0 {
                best = (c, f.mv, r as u16);
            }
            r += 1;
        }
        best
    };
    let (a, b) = (of(0), of(1));
    (
        HevcEncMotion {
            mv: [a.1, b.1],
            refs: [a.2, b.2],
        },
        [a.0, b.0],
    )
}

/// For pictures with two lists: what 8x8 samples of a block, of every size,
/// differ by from the mean of the best of both.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_both(p: &HevcEncPicture, item: u32) {
    let (b, _, at) = tile_of_all(p, item);
    if b.whole(p) {
        unsafe {
            let (both, _) = best_of_lists(p, &b);
            *p.satd.add(item as usize) = motion_satd(p, at, &both);
        }
    }
}

/// Chooses a block's motion among the references searched: the best of list
/// 0, the best of list 1, or both together.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_combine(p: &HevcEncPicture, item: u32) {
    let Some(b) = block_of_all(p, item) else {
        return;
    };
    unsafe {
        let (both, cost) = best_of_lists(p, &b);
        let mut m = HevcEncMotion {
            mv: [both.mv[0], ZERO],
            refs: [both.refs[0], NO_REF],
        };
        if both.refs[1] != NO_REF && b.whole(p) {
            let mut best = cost[0];
            if cost[1] < best {
                best = cost[1];
                m = HevcEncMotion {
                    mv: [ZERO, both.mv[1]],
                    refs: [NO_REF, both.refs[1]],
                };
            }
            // Two vectors, each counted from its own neighbourhood's by now:
            // only a constant for the second.
            let cells = cells(p) as usize;
            if sum_satd(p, &b, b.k, cells) + p.lambda_satd * 4.0 < best {
                m = both;
            }
        }
        *(*p.motion.get_unchecked(b.k)).add(b.index) = m;
    }
}

/// The bits of an inter unit that spells out its motion, but for the vector
/// differences and the references.
const UNIT_BITS: f32 = 4.0;

/// The bits of `m`, given the motion to the left and above.
#[inline(always)]
pub(crate) fn motion_bits(
    p: &HevcEncPicture,
    m: &HevcEncMotion,
    near: [Option<HevcEncMotion>; 2],
) -> f32 {
    let mut bits = UNIT_BITS;
    let mut list = 0;
    while list < 2 {
        let r = if list == 0 { m.refs[0] } else { m.refs[1] };
        if r != NO_REF {
            let mv = if list == 0 { m.mv[0] } else { m.mv[1] };
            let mut least = vector_bits(mv, ZERO);
            let mut i = 0;
            while i < 2 {
                if let Some(q) = if i == 0 { near[0] } else { near[1] } {
                    let (qr, qv) = if list == 0 {
                        (q.refs[0], q.mv[0])
                    } else {
                        (q.refs[1], q.mv[1])
                    };
                    if qr == r {
                        let b = vector_bits(mv, qv);
                        least = if b < least { b } else { least };
                    }
                }
                i += 1;
            }
            bits += least as f32;
            if p.refs[0] > 1 {
                bits += 1.0 + i32::from(r != 0) as f32;
            }
        }
        list += 1;
    }
    bits
}

/// The merge candidate that stands in where neighbours offer none
/// (8.5.3.2.5): no motion, from the first picture of every list.
#[inline(always)]
pub(crate) fn still(p: &HevcEncPicture) -> HevcEncMotion {
    HevcEncMotion {
        mv: [ZERO; 2],
        refs: [0, if p.refs[1] > 0 { 0 } else { NO_REF }],
    }
}

/// The bits of naming a neighbour to move like.
pub(crate) const MERGE_BITS: f32 = 1.5;
/// The same for a unit without a residual, which is all such a unit says.
pub(crate) const SKIP_BITS: f32 = 2.5;

/// The motion of the block beside `b` by (`dx`, `dy`) blocks.
#[inline(always)]
pub(crate) unsafe fn beside(
    p: &HevcEncPicture,
    b: &Block,
    dx: i32,
    dy: i32,
) -> Option<HevcEncMotion> {
    let (x, y) = (b.bx as i32 + dx, b.by as i32 + dy);
    let high = blocks(p.pic.height[0], b.log2) as i32;
    if x < 0 || y < 0 || x >= b.wide as i32 || y >= high {
        return None;
    }
    let field = unsafe { *p.motion.get_unchecked(b.k) };
    Some(unsafe { *field.offset((y * b.wide as i32 + x) as isize) })
}

/// The motions [`hevc_enc_smooth`] weighs: the block's own, those of its
/// sides, which have the other colour, and none.
#[inline(always)]
unsafe fn smooth_candidate(p: &HevcEncPicture, b: &Block, c: usize) -> Option<HevcEncMotion> {
    unsafe {
        match c {
            0 => beside(p, b, 0, 0),
            1 => beside(p, b, -1, 0),
            2 => beside(p, b, 0, -1),
            3 => beside(p, b, 1, 0),
            4 => beside(p, b, 0, 1),
            _ => Some(still(p)),
        }
    }
}

/// How many there are.
const SMOOTHS: usize = 6;

/// What 8x8 samples of a block, of every size, differ by for each motion
/// [`hevc_enc_smooth`] weighs, for the blocks of colour `p.pass`.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_smooth_tiles(p: &HevcEncPicture, item: u32) {
    let (b, _, at) = tile_of_all(p, item);
    if (b.bx + b.by) & 1 != p.pass || !b.whole(p) {
        return;
    }
    unsafe {
        let all = super::every_tile(p) as usize;
        let own = beside(p, &b, 0, 0);
        let mut c = 0;
        while c < SMOOTHS {
            if let Some(m) = smooth_candidate(p, &b, c)
                && (c == 0 || own.is_some_and(|q| !same_motion(&q, &m)))
            {
                *p.satd.add(c * all + item as usize) = motion_satd(p, at, &m);
            }
            c += 1;
        }
    }
}

/// Lets the blocks of one colour of a chequerboard take the motion of one
/// around them where that, being cheap to name, is the better choice.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_smooth(p: &HevcEncPicture, item: u32) {
    let Some(b) = block_of_all(p, item) else {
        return;
    };
    if (b.bx + b.by) & 1 != p.pass || !b.whole(p) {
        return;
    }
    unsafe {
        let field = (*p.motion.get_unchecked(b.k)).add(b.index);
        let own = *field;
        let near = [beside(p, &b, -1, 0), beside(p, &b, 0, -1)];
        let still = still(p);
        let n = cells(p) as usize;
        let mut best = (NEVER, own);
        let mut c = 0;
        while c < SMOOTHS {
            if let Some(m) = smooth_candidate(p, &b, c)
                && (c == 0 || !same_motion(&own, &m))
            {
                let like = |q: Option<HevcEncMotion>| q.is_some_and(|q| same_motion(&q, &m));
                let bits = if like(near[0]) || like(near[1]) || same_motion(&m, &still) {
                    MERGE_BITS
                } else {
                    motion_bits(p, &m, near)
                };
                let row = c * (p.pic.log2_ctb - 2) as usize + b.k;
                let cost = sum_satd(p, &b, row, n) + p.lambda_satd * bits;
                if cost < best.0 {
                    best = (cost, m);
                }
            }
            c += 1;
        }
        *field = best.1;
    }
}
