//! Coding the inter units decided on: prediction by the decoder's own
//! functions, residual, reconstruction.

use core::mem::MaybeUninit;

use super::super::hevc_dec::{HevcInter, inter_component};
use super::motion::prediction;
use super::transform::{Tu, add_row, forward_column, put_four, put_less, quantise_group, settle};
use super::{CBF_CELL, HevcEncPicture, INTER, NO_REF, QUARTERS, WHOLE, cells, cells_wide, place};

/// The inter prediction of the 8x8 luma samples that are `cell`, if they are
/// an inter unit's, as the decoder's functions take it, in `to`.
///
/// Its two references are bytes, and are put there one by one: NVIDIA's
/// compiler can get a byte wrong that is read back from the stack where 16
/// bits were just put.
#[inline(always)]
unsafe fn inter(p: &HevcEncPicture, cell: usize, to: &mut MaybeUninit<HevcInter>) -> bool {
    let wide = cells_wide(p).max(1);
    let u = unsafe { &*p.units.add(cell) };
    if u.kind != INTER {
        return false;
    }
    let second = u.motion.refs[1];
    let second = if second == NO_REF {
        second as u8
    } else {
        second as u8 + p.refs[0] as u8
    };
    to.write(HevcInter {
        x: (cell % wide * 8) as u16,
        y: (cell / wide * 8) as u16,
        w: 8,
        h: 8,
        refs: [0; 2],
        mv: [
            [u.motion.mv[0].x, u.motion.mv[0].y],
            [u.motion.mv[1].x, u.motion.mv[1].y],
        ],
        weight: 0,
    });
    unsafe {
        let refs = (&raw mut (*to.as_mut_ptr()).refs).cast::<u8>();
        refs.write_volatile(u.motion.refs[0] as u8);
        refs.add(1).write_volatile(second);
    }
    true
}

/// Predicts 8x8 luma samples of an inter unit.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_predict_luma(p: &HevcEncPicture, item: u32) {
    unsafe {
        let mut b = MaybeUninit::uninit();
        if !inter(p, item as usize, &mut b) {
            return;
        }
        let b = b.assume_init_ref();
        // From one reference, and inside it, the samples between its own
        // are the prediction itself, at 8 bits.
        let m = &(*p.units.add(item as usize)).motion;
        let one = m.refs[0] == NO_REF || m.refs[1] == NO_REF;
        let m = prediction(p, m);
        if p.pic.bit_depth[0] > 8 || !one || !m.inside(p, i32::from(b.x), i32::from(b.y)) {
            inter_component::<8>(&p.pic, b, 0);
            return;
        }
        let w = p.pic.width[0] as usize;
        let to = p.pic.recon[0].add(b.y as usize * w + b.x as usize);
        let mut j = 0;
        while j < 8 {
            let v = m.row(p, i32::from(b.x), i32::from(b.y) + j as i32);
            put_four(to.add(j * w), v.four(false));
            put_four(to.add(j * w + 4), v.four(true));
            j += 1;
        }
    }
}

/// Predicts 4x4 chroma samples of an inter unit: Cb's, then Cr's.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_predict_chroma(p: &HevcEncPicture, item: u32) {
    let cells = cells(p).max(1);
    let (comp, cell) = (1 + item / cells, item % cells);
    unsafe {
        let mut b = MaybeUninit::uninit();
        if inter(p, cell as usize, &mut b) {
            inter_component::<4>(&p.pic, b.assume_init_ref(), comp as usize);
        }
    }
}

/// A transform block of the inter unit that covers a cell, 8x8 luma samples
/// or their 4x4 of chroma.
struct Part {
    t: Tu,
    /// Which of the block's cells this is, in raster order.
    at: usize,
    /// Where its flag goes.
    cbf: usize,
    /// Its first sample.
    x: usize,
    y: usize,
}

/// The one that component `comp` of cell `cell` is in, its unit's transform
/// split or not. For 8x8 luma samples that are split it is the first of
/// their four.
#[inline(always)]
unsafe fn part(p: &HevcEncPicture, cell: usize, comp: usize, split: bool) -> Option<Part> {
    unsafe {
        let wide = cells_wide(p).max(1);
        let (cx, cy) = (cell % wide, cell / wide);
        let u = &*p.units.add(cell);
        if u.kind != INTER {
            return None;
        }
        // log2 of the unit's and the block's cells per side.
        let unit = u.log2 as usize - 3;
        let side = if split && unit > 0 { unit - 1 } else { unit };
        let (ux, uy) = (cx >> unit << unit, cy >> unit << unit);
        let (bx, by) = (cx >> side << side, cy >> side << side);
        let which = if side < unit {
            ((by - uy) >> side) * 2 + ((bx - ux) >> side)
        } else {
            0
        };
        // Of the block's samples; 8x8 luma samples in quarters have less.
        let small = split && unit == 0 && comp == 0;
        let log2 = side as u32 + if comp == 0 { 3 } else { 2 } - u32::from(small);
        let down = 2 * u32::from(comp != 0);
        let first = place(
            p.pic.log2_ctb,
            p.pic.ctbs_wide,
            8 * bx as u32,
            8 * by as u32,
        ) >> down;
        let first = first as usize;
        let quarters = split && comp == 0;
        let largest = p.pic.log2_ctb as usize - 2;
        let t = if quarters {
            Tu {
                residual: (*p.trial_residual.get_unchecked(largest)).add(first),
                work: (*p.trial_work.get_unchecked(largest)).add(first),
                levels: p.quarter_levels.add(first),
                groups: (*p.trial_groups.get_unchecked(largest)).add(first >> 4),
                log2,
                comp: 0,
                dst: false,
            }
        } else {
            component(p, comp, first, log2)
        };
        let shift = 3 - usize::from(comp != 0);
        Some(Part {
            t,
            at: ((cy - by) << side) + (cx - bx),
            cbf: (uy * wide + ux) * CBF_CELL + 4 * comp + which,
            x: bx << shift,
            y: by << shift,
        })
    }
}

/// The transform block of component `comp` whose coefficients begin at
/// `first` in the arrays for what is really coded.
#[inline(always)]
unsafe fn component(p: &HevcEncPicture, comp: usize, first: usize, log2: u32) -> Tu {
    unsafe {
        Tu {
            residual: (*p.residual.get_unchecked(comp)).add(first),
            work: (*p.work.get_unchecked(comp)).add(first),
            levels: (*p.levels.get_unchecked(comp)).add(first),
            groups: (*p.groups.get_unchecked(comp)).add(first >> 4),
            log2,
            comp: comp as u32,
            dst: false,
        }
    }
}

impl Tu {
    /// The 4x4 that are number `i` of the 8x8 this is the first quarter of.
    #[inline(always)]
    unsafe fn next(&self, i: usize) -> Tu {
        unsafe {
            Tu {
                residual: self.residual.add(16 * i),
                work: self.work.add(16 * i),
                levels: self.levels.add(16 * i),
                groups: self.groups.add(i),
                ..*self
            }
        }
    }
}

/// Which component and cell item `item` of a launch is about, that has `per`
/// items for each: Cb's cells, then Cr's (`chroma`), or luma's twice, the
/// second time with the transform in quarters.
#[inline(always)]
fn which(p: &HevcEncPicture, item: u32, per: u32, chroma: bool) -> (usize, bool, usize, usize) {
    let of = (cells(p) * per).max(1);
    let (second, item) = (item >= of, item % of);
    let comp = if chroma { 1 + usize::from(second) } else { 0 };
    (
        comp,
        !chroma && second,
        (item / per) as usize,
        (item % per) as usize,
    )
}

/// Whether the transforms of the unit that covers `cell` are in quarters,
/// once `hevc_enc_shape` has said so.
#[inline(always)]
unsafe fn in_quarters(p: &HevcEncPicture, cell: usize) -> bool {
    unsafe {
        let wide = cells_wide(p).max(1);
        let k = (*p.units.add(cell)).log2 as usize - 3;
        let first = ((cell / wide) >> k << k) * wide + ((cell % wide) >> k << k);
        (*p.units.add(first)).shape == QUARTERS
    }
}

/// The residuals of inter units: with `p.pass` 0 luma's, laid out both for
/// one transform and for four, with 1 chroma's as `hevc_enc_shape` wants
/// them. Two items per 8x8 luma samples.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_residual(p: &HevcEncPicture, item: u32) {
    let chroma = p.pass != 0;
    let (comp, second, cell, _) = which(p, item, 1, chroma);
    unsafe {
        let split = if chroma { in_quarters(p, cell) } else { second };
        let Some(b) = part(p, cell, comp, split) else {
            return;
        };
        let wide = cells_wide(p).max(1);
        // Samples of the cell along a side, and its first.
        let c = if chroma { 4 } else { 8 };
        let (x, y) = (cell % wide * c, cell / wide * c);
        let stride = *p.pic.width.get_unchecked(comp) as usize;
        let src = p.src.get_unchecked(comp).add(y * stride + x);
        let rec = p.pic.recon.get_unchecked(comp).add(y * stride + x);
        let n = 1usize << b.t.log2;
        let (ox, oy) = (x - b.x, y - b.y);
        let mut i = 0;
        while i < c * c {
            let (dx, dy) = (i % c, i / c);
            let to = if n < c {
                // The four 4x4 of the cell, one after the other.
                16 * (2 * (dy / 4) + dx / 4) + 4 * (dy % 4)
            } else {
                (oy + dy) * n + ox + dx
            };
            let rec = rec.add(dy * stride + dx);
            let v = [
                i32::from(*rec),
                i32::from(*rec.add(1)),
                i32::from(*rec.add(2)),
                i32::from(*rec.add(3)),
            ];
            put_less(
                b.t.residual.cast_mut().add(to),
                src.add(dy * stride + dx),
                v,
            );
            i += 4;
        }
    }
}

/// Transforms them, a column or two an item: 8 items per 8x8 luma samples
/// and way (`p.pass` 0), 4 per 4x4 chroma samples (1).
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_forward(p: &HevcEncPicture, item: u32) {
    let chroma = p.pass != 0;
    let per = if chroma { 4 } else { 8 };
    let (comp, second, cell, j) = which(p, item, per, chroma);
    unsafe {
        let split = if chroma { in_quarters(p, cell) } else { second };
        let Some(b) = part(p, cell, comp, split) else {
            return;
        };
        if comp == 0 && b.t.log2 == 2 {
            let t = b.t.next(j >> 1);
            forward_column(p, &t, 2 * (j & 1));
            forward_column(p, &t, 2 * (j & 1) + 1);
        } else {
            let c = b.at * per as usize + j;
            if c < 1 << b.t.log2 {
                forward_column(p, &b.t, c);
            }
        }
    }
}

/// Quantises them, 4x4 an item: 4 items per 8x8 luma samples and way
/// (`p.pass` 0), one per 4x4 chroma samples (1).
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_quantise(p: &HevcEncPicture, item: u32) {
    let chroma = p.pass != 0;
    let (comp, second, cell, i) = which(p, item, if chroma { 1 } else { 4 }, chroma);
    unsafe {
        let split = if chroma { in_quarters(p, cell) } else { second };
        let Some(b) = part(p, cell, comp, split) else {
            return;
        };
        if chroma {
            quantise_group(p, &b.t, b.at, 0);
        } else if b.t.log2 == 2 {
            quantise_group(p, &b.t.next(i), 0, 0);
        } else {
            let k = b.t.log2 as usize - 3;
            let (x, y) = (b.at & ((1 << k) - 1), b.at >> k);
            let g = ((2 * y + (i >> 1)) << (k + 1)) + 2 * x + (i & 1);
            quantise_group(p, &b.t, g, 0);
        }
    }
}

/// The bits of splitting a transform, more than not.
const SPLIT_BITS: f32 = 5.0;

/// Chooses between one luma transform and four for the inter unit that
/// begins at 8x8 luma samples `item`.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_shape(p: &HevcEncPicture, item: u32) {
    let cell = item as usize;
    unsafe {
        let wide = cells_wide(p).max(1);
        let u = p.units.add(cell);
        let k = (*u).log2 as usize - 3;
        let m = (1 << k) - 1;
        if (cell % wide) & m != 0 || (cell / wide) & m != 0 {
            return;
        }
        let Some(b) = part(p, cell, 0, false) else {
            return;
        };
        let whole = settle(p, &b.t);
        let mut split = false;
        if whole.coded {
            let mut cost = p.lambda * SPLIT_BITS;
            let mut i = 0;
            while i < 4 {
                let half = if k > 0 { 1 << (k - 1) } else { 0 };
                let at = cell + (i >> 1) * half * wide + (i & 1) * half;
                if let Some(q) = part(p, at, 0, true) {
                    let t = if k > 0 { q.t } else { q.t.next(i) };
                    cost += settle(p, &t).cost;
                }
                i += 1;
            }
            split = cost < whole.cost;
        }
        (*u).shape = if split { QUARTERS } else { WHOLE };
    }
}

/// The items of [`hevc_enc_rebuild`].
#[inline(always)]
#[must_use]
pub fn rebuild_items(p: &HevcEncPicture) -> u32 {
    16 * cells(p)
}

/// Adds the residuals that the levels make to the prediction, a row or two
/// of a transform block an item, writes the coded block flags, and puts
/// luma's levels where they belong when they are in quarters: 8 items per
/// 8x8 luma samples, then 4 per 4x4 of Cb and of Cr.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_rebuild(p: &HevcEncPicture, item: u32) {
    let luma = 8 * cells(p);
    let (comp, cell, j) = if item < luma {
        (0, (item >> 3) as usize, (item & 7) as usize)
    } else {
        let (comp, _, cell, j) = which(p, item - luma, 4, true);
        (comp, cell, j)
    };
    unsafe {
        let split = in_quarters(p, cell);
        let Some(b) = part(p, cell, comp, split) else {
            return;
        };
        let n = 1usize << b.t.log2;
        let stride = *p.pic.width.get_unchecked(comp) as usize;
        let to = p.pic.recon.get_unchecked(comp).add(b.y * stride + b.x);
        if split && comp == 0 {
            // They are in the same places, but for the array.
            let wide = cells_wide(p).max(1);
            let (x, y) = ((cell % wide * 8) as u32, (cell / wide * 8) as u32);
            let at = place(p.pic.log2_ctb, p.pic.ctbs_wide, x, y) as usize + 8 * j;
            let mut i = at;
            while i < at + 8 {
                *p.levels[0].add(i) = *p.quarter_levels.add(i);
                i += 1;
            }
        }
        if comp == 0 && n == 4 {
            let i = j >> 1;
            let t = b.t.next(i);
            let c = settle(p, &t);
            let mut y = 2 * (j & 1);
            let end = y + 2;
            if y == 0 {
                *p.cbf.add(b.cbf + i) = u8::from(c.coded);
            }
            while y < end && c.coded {
                let to = to.add(((i >> 1) * 4 + y) * stride + (i & 1) * 4);
                add_row(p, &t, &c, y, 0..4, to);
                y += 1;
            }
            return;
        }
        let y = b.at * if comp == 0 { 8 } else { 4 } + j;
        if y < n {
            let c = settle(p, &b.t);
            if y == 0 {
                *p.cbf.add(b.cbf) = u8::from(c.coded);
            }
            if c.coded {
                add_row(p, &b.t, &c, y, 0..n, to.add(y * stride));
            }
        }
    }
}
