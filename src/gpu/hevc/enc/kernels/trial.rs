//! Residuals on trial: what blocks of the whole picture would cost, for
//! several transform sizes in one launch.

use super::motion::prediction;
use super::transform::{Tu, forward_column, put_less, quantise_group, scan_of};
use super::{HevcEncPicture, MODES_TRIED, block, cells, tile_of_all};

/// The step of the kernels below that tries inter prediction.
pub const TRY_INTER: u32 = 8;

/// The transform block that is number `index` of those of `4 << s` samples.
#[inline(always)]
pub(crate) unsafe fn trial(p: &HevcEncPicture, s: usize, index: usize, intra: bool) -> Tu {
    let log2 = s as u32 + 2;
    let at = index << (2 * log2);
    unsafe {
        Tu {
            residual: (*p.trial_residual.get_unchecked(s)).add(at),
            work: (*p.trial_work.get_unchecked(s)).add(at),
            levels: core::ptr::null_mut(),
            groups: (*p.trial_groups.get_unchecked(s)).add(at >> 4),
            log2,
            comp: 0,
            dst: s == 0 && intra,
        }
    }
}

/// The intra mode tried for that block in step `p.pass`: one of its own, or
/// that of the block it is a quarter of.
#[inline(always)]
pub(crate) unsafe fn tried_mode(
    p: &HevcEncPicture,
    s: usize,
    index: usize,
    (bx, by): (u32, u32),
) -> u32 {
    unsafe {
        if (p.pass as usize) < MODES_TRIED {
            let m = &*(*p.modes.get_unchecked(s)).add(index);
            *m.modes.get_unchecked(p.pass as usize)
        } else {
            let up = block(p, s as u32 + 3, bx >> 1, by >> 1);
            (*(*p.modes.get_unchecked(s + 1)).add(up.index)).mode
        }
    }
}

/// What 8x8 samples of a block, of every unit size, differ by from its
/// motion's prediction.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_inter_residual(p: &HevcEncPicture, item: u32) {
    let (b, _, (x, y)) = tile_of_all(p, item);
    if !b.whole(p) {
        return;
    }
    unsafe {
        let m = prediction(p, &*(*p.motion.get_unchecked(b.k)).add(b.index));
        let up = p.pic.bit_depth[0] - 8;
        let w = p.pic.width[0] as usize;
        let src = p.src[0].add(y as usize * w + x as usize);
        let n = 1usize << b.log2;
        let to = (*p.trial_residual.get_unchecked(b.k + 1))
            .add((b.index << (2 * b.log2)) + (y - b.y) as usize * n + (x - b.x) as usize);
        let mut j = 0;
        while j < 8 {
            let v = m.row(p, x as i32, y as i32 + j as i32);
            let up = |v: [i32; 4]| [v[0] << up, v[1] << up, v[2] << up, v[3] << up];
            let (src, to) = (src.add(j * w), to.add(j * n));
            put_less(to, src, up(v.four(false)));
            put_less(to.add(4), src.add(4), up(v.four(true)));
            j += 1;
        }
    }
}

/// The items of [`hevc_enc_trial_forward`] and [`hevc_enc_trial_quantise`]
/// per 8x8 samples and transform size.
pub const TRIAL_FORWARD: u32 = 8;
/// See [`TRIAL_FORWARD`].
pub const TRIAL_QUANTISE: u32 = 4;

/// The block of transform size `s`, `at` + 3 its log2, that 8x8 samples are
/// in, when it is all in the picture: its number, its position in blocks,
/// and which of its 8x8 samples these are in raster order.
#[inline(always)]
fn around(p: &HevcEncPicture, s: u32, cell: u32) -> Option<(usize, (u32, u32), u32)> {
    let wide = (p.pic.width[0] >> 3).max(1);
    let (cx, cy) = (cell % wide, cell / wide);
    let k = s - 1;
    let b = block(p, s + 2, cx >> k, cy >> k);
    if !b.whole(p) {
        return None;
    }
    let m = (1 << k) - 1;
    Some((b.index, (b.bx, b.by), ((cy & m) << k) + (cx & m)))
}

/// Transforms residuals on trial: columns of coefficients. The items of one
/// transform size after the other's, [`TRIAL_FORWARD`] per 8x8 samples.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_trial_forward(p: &HevcEncPicture, item: u32) {
    let of = (cells(p) * TRIAL_FORWARD).max(1);
    let (s, item) = (item / of, item % of);
    let (cell, j) = (item / TRIAL_FORWARD, item % TRIAL_FORWARD);
    let intra = p.pass != TRY_INTER;
    unsafe {
        if s == 0 {
            // Four blocks of four columns.
            let t = trial(p, 0, quarter(p, cell, j >> 1), intra);
            let c = 2 * (j as usize & 1);
            forward_column(p, &t, c);
            forward_column(p, &t, c + 1);
        } else if let Some((index, _, at)) = around(p, s, cell) {
            let c = (8 * at + j) as usize;
            if c < 4 << s {
                forward_column(p, &trial(p, s as usize, index, intra), c);
            }
        }
    }
}

/// The number of the 4x4 samples that are number `i` of 8x8 samples `cell`.
#[inline(always)]
pub(crate) fn quarter(p: &HevcEncPicture, cell: u32, i: u32) -> usize {
    let (x, y) = quarter_at(p, cell, i);
    (y * (p.pic.width[0] >> 2) + x) as usize
}

/// Its position in blocks of 4x4.
#[inline(always)]
pub(crate) fn quarter_at(p: &HevcEncPicture, cell: u32, i: u32) -> (u32, u32) {
    let wide = (p.pic.width[0] >> 3).max(1);
    (2 * (cell % wide) + (i & 1), 2 * (cell / wide) + (i >> 1))
}

/// Quantises the coefficients on trial, 4x4 of them. The items of one
/// transform size after the other's, [`TRIAL_QUANTISE`] per 8x8 samples.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_trial_quantise(p: &HevcEncPicture, item: u32) {
    let of = (cells(p) * TRIAL_QUANTISE).max(1);
    let (s, item) = (item / of, item % of);
    let (cell, i) = (item / TRIAL_QUANTISE, item % TRIAL_QUANTISE);
    let intra = p.pass != TRY_INTER;
    unsafe {
        let (index, at, group) = if s == 0 {
            (quarter(p, cell, i), quarter_at(p, cell, i), 0)
        } else if let Some((index, at, within)) = around(p, s, cell) {
            let k = s - 1;
            let (x, y) = (within & ((1 << k) - 1), within >> k);
            let g = ((2 * y + (i >> 1)) << s) + 2 * x + (i & 1);
            (index, at, g)
        } else {
            return;
        };
        let scan = if intra {
            scan_of(0, s + 2, tried_mode(p, s as usize, index, at) as u8)
        } else {
            0
        };
        quantise_group(p, &trial(p, s as usize, index, intra), group as usize, scan);
    }
}
