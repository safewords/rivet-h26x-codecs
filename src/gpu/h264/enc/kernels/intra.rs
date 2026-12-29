//! Intra macroblocks: an estimate from the source for the choice against
//! inter, and the real thing.
//!
//! Which prediction a macroblock has is decided for all of a picture's at
//! once, before any of them is reconstructed. [`h264_enc_draft`] first codes
//! each block on its own, predicted from the source around it, which gives
//! every block neighbours with about the noise they will have;
//! [`h264_enc_try4`] and its kin then weigh every mode of every size against
//! those, and [`h264_enc_pick`] adds them up. What has to wait for its
//! neighbours, level by level, is only the coding itself: [`h264_enc_trial`]
//! codes what was left to choose from, a thread each, with its samples in
//! registers, and [`h264_enc_commit`] copies the cheapest into the picture.

use super::h264_dec::{A_LEFT, A_TL, A_TOP, A_TR, abs, at, clip, split};
use super::motion::hadamard;
use super::residual::{
    ORDER4, Quantised, chroma_add, chroma_levels, code8_alone, each, fetch4, fetch8, forward4,
    forward8, hadamard4, keep4, lambda, plane_qp, quantise_dc, quantise4, restore_dc16, restore4,
    restore8_alone, weigh8,
};
use super::source::four_aligned;
use super::{
    CODE, Enc, IS_INTRA, K_I4, K_I8, K_I16, ROUGH, TILES, TRIALS, TRIED_4, TRIED_8, TRIED_ALL,
    TRIED_CBP, TRIED_CHROMA, TRIED_COST, TRIED_MODES, TRIED_NZ, TRIED_SEEN,
};

/// What of the neighbourhood of block `(bx, by)`, `n` 4x4 blocks wide, of a
/// macroblock has been decoded before it (6.4.11).
#[inline(always)]
fn available(p: &Enc, (mx, my): (u32, u32), (bx, by): (usize, usize), n: usize) -> u32 {
    let (left, top) = (bx > 0 || mx > 0, by > 0 || my > 0);
    let right = if by == 0 {
        my > 0 && (bx + n < 4 || mx + 1 < p.mbw)
    } else if n == 2 {
        bx == 0
    } else {
        // The blocks whose upper right one comes later, or never.
        0xA8A0u32 >> ((by * 4 + bx) & 31) & 1 == 0
    };
    (if top { A_TOP } else { 0 })
        | (if left { A_LEFT } else { 0 })
        | (if top && left { A_TL } else { 0 })
        | (if right { A_TR } else { 0 })
}

/// Whether an `Intra_4x4` or 8x8 mode has the samples it reads.
#[inline(always)]
fn allowed(mode: u32, avail: u32) -> bool {
    let needs = match mode {
        0 | 3 | 7 => A_TOP,
        1 | 8 => A_LEFT,
        2 => 0,
        _ => A_TOP | A_LEFT | A_TL,
    };
    avail & needs == needs
}

/// Around a block: from the lowest sample on its left (at 15 less the size
/// less one) up to the corner (at 16), then along the top (from 17 on).
type Edge = [i32; 64];

/// Where the samples around a block are.
#[derive(Clone, Copy)]
struct Beside {
    /// The one above its first.
    top: *const u16,
    /// The one to the left of its first, and how far apart those below are.
    left: *const u16,
    down: isize,
    /// The one above that.
    corner: *const u16,
}

impl Beside {
    /// Around `at` in one picture.
    #[inline(always)]
    fn new(at: *const u16, stride: isize) -> Beside {
        Beside {
            top: at.wrapping_offset(-stride),
            left: at.wrapping_sub(1),
            down: stride,
            corner: at.wrapping_offset(-stride - 1),
        }
    }
}

/// The samples around a 4x4 block; what is not there is zero.
#[inline(always)]
unsafe fn edge4(from: Beside, avail: u32) -> Edge {
    let mut e = [0i32; 64];
    // SAFETY: what is available is inside the picture.
    unsafe {
        if avail & A_TOP != 0 {
            each!(X in 4, { e[17 + X] = at(from.top, X as isize) });
            if avail & A_TR != 0 {
                each!(X in 4, { e[21 + X] = at(from.top, 4 + X as isize) });
            } else {
                each!(X in 4, { e[21 + X] = e[20] });
            }
        }
        if avail & A_LEFT != 0 {
            each!(Y in 4, { e[15 - Y] = at(from.left, Y as isize * from.down) });
        }
        if avail & A_TL != 0 {
            e[16] = at(from.corner, 0);
        }
    }
    e
}

/// Those around an 8x8 block, filtered (8.3.2.2.1).
#[inline(always)]
unsafe fn edge8(from: Beside, avail: u32) -> Edge {
    let (top, left, tl) = (avail & A_TOP != 0, avail & A_LEFT != 0, avail & A_TL != 0);
    let mut e = [0i32; 64];
    let mut f = [0i32; 64];
    // SAFETY: what is available is inside the picture.
    unsafe {
        if top {
            each!(X in 8, { e[17 + X] = at(from.top, X as isize) });
            if avail & A_TR != 0 {
                each!(X in 8, { e[25 + X] = at(from.top, 8 + X as isize) });
            } else {
                each!(X in 8, { e[25 + X] = e[24] });
            }
        }
        if left {
            each!(Y in 8, { e[15 - Y] = at(from.left, Y as isize * from.down) });
        }
        if tl {
            e[16] = at(from.corner, 0);
        }
    }
    // The ends, and the sides of a corner that is not there, repeat the
    // sample itself.
    let three = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    if top {
        f[17] = three(if tl { e[16] } else { e[17] }, e[17], e[18]);
        each!(X in 8, {
            if X != 0 {
                f[17 + X] = three(e[16 + X], e[17 + X], e[18 + X]);
            }
        });
        each!(X in 8, {
            if X != 7 {
                f[25 + X] = three(e[24 + X], e[25 + X], e[26 + X]);
            }
        });
        f[32] = three(e[31], e[32], e[32]);
    }
    if left {
        f[15] = three(e[14], e[15], if tl { e[16] } else { e[15] });
        each!(Y in 8, {
            if Y != 0 && Y != 7 {
                f[15 - Y] = three(e[14 - Y], e[15 - Y], e[16 - Y]);
            }
        });
        f[8] = three(e[8], e[8], e[9]);
    }
    if tl {
        f[16] = match (left, top) {
            (false, false) => e[16],
            _ => three(
                if left { e[15] } else { e[16] },
                e[16],
                if top { e[17] } else { e[16] },
            ),
        };
    }
    f
}

/// Every value an `Intra_4x4` or 8x8 mode predicts from the samples around a
/// block: those themselves, at their places in an [`Edge`]; the three-tap
/// filter around each; the average of each and the next; and one DC.
type Values = [i32; 96];

/// Where the filtered ones start, the one around place 7 first.
const FILTERED: usize = 34;
/// Where the averages do, that of places 8 and 9 first.
const AVERAGED: usize = 60;
/// Where the DC is.
const MEAN: usize = 84;

/// Which of the [`Values`] sample `(x, y)` of a block `n` across is by
/// `mode` (8.3.1.2, 8.3.2.2).
const fn value(n: i32, mode: u32, x: i32, y: i32) -> usize {
    const fn top(x: i32) -> usize {
        (17 + x) as usize
    }
    const fn left(y: i32) -> usize {
        (15 - y) as usize
    }
    const fn f3(i: i32) -> usize {
        FILTERED + i as usize - 7
    }
    const fn f2(i: i32) -> usize {
        AVERAGED + i as usize - 8
    }
    match mode {
        0 => top(x),
        1 => left(y),
        2 => MEAN,
        // The last sample's filter repeats the last one there is.
        3 => f3(18 + x + y),
        4 => f3(16 + x - y),
        5 => {
            let z = 2 * x - y;
            let i = 16 + x - (y >> 1);
            if z >= 0 && z & 1 == 0 {
                f2(i)
            } else if z >= -1 {
                f3(i)
            } else {
                f3(17 - y + 2 * x)
            }
        }
        6 => {
            let z = 2 * y - x;
            let i = 15 - (y - (x >> 1));
            if z >= 0 && z & 1 == 0 {
                f2(i)
            } else if z >= -1 {
                f3(i + 1)
            } else {
                f3(15 + x - 2 * y)
            }
        }
        7 => {
            let i = 17 + x + (y >> 1);
            if y & 1 == 0 { f2(i) } else { f3(i + 1) }
        }
        _ => {
            let z = x + 2 * y;
            let i = 14 - (y + (x >> 1));
            if z > 2 * n - 3 {
                left(n - 1)
            } else if z & 1 == 0 {
                f2(i)
            } else {
                // The last one's repeats the last there is.
                f3(i)
            }
        }
    }
}

/// [`value`] of every sample of an 8x8 block, a byte each, eight to a word.
const fn values() -> [[u64; 8]; 9] {
    let n = 8;
    let mut all = [[0; 8]; 9];
    let mut mode = 0;
    while mode < 9 {
        let mut i = 0;
        while i < n * n {
            let v = value(n, mode as u32, i % n, i / n) as u64;
            all[mode][i as usize / 8] |= v << (8 * (i % 8));
            i += 1;
        }
        mode += 1;
    }
    all
}

static VALUES8: [[u64; 8]; 9] = values();

/// The [`Values`] of a block `n` across.
#[inline(always)]
fn around(e: &Edge, n: usize, avail: u32, mid: i32) -> Values {
    let mut v = [0i32; 96];
    let mut e = *e;
    e[15 - n] = e[16 - n];
    e[17 + 2 * n] = e[16 + 2 * n];
    each!(HIGH in 4, {
        each!(LOW in 8, {
            const J: usize = 8 + HIGH * 8 + LOW;
            if J > 15 - n && J < 17 + 2 * n {
                v[J] = e[J];
                v[FILTERED + J - 7] = (e[J - 1] + 2 * e[J] + e[J + 1] + 2) >> 2;
            }
            if J > 15 - n && J < 16 + 2 * n {
                v[AVERAGED + J - 8] = (e[J] + e[J + 1] + 1) >> 1;
            }
        });
    });
    let (mut top, mut left) = (0, 0);
    each!(I in 8, {
        if I < n {
            top += e[17 + I];
            left += e[15 - I];
        }
    });
    v[MEAN] = average(top, left, if n == 8 { 3 } else { 2 }, avail, mid);
    v
}

/// The 4x4 prediction by `mode`.
#[inline(always)]
fn gather4(v: &Values, mode: u32) -> [i32; 16] {
    let mut s = [0i32; 16];
    macro_rules! by_mode {
        ($($mode:literal)*) => {
            match mode {
                $($mode => each!(I in 16, {
                    s[I] = v[const { value(4, $mode, I as i32 % 4, I as i32 / 4) }];
                }),)*
                _ => {}
            }
        };
    }
    by_mode!(0 1 2 3 4 5 6 7 8);
    s
}

/// `$body` for each sample `$i` of an 8x8 block, with `$s` its prediction by
/// `$mode`. What differs from mode to mode is only where a sample comes
/// from, so that threads side by side can have different ones and go on
/// together.
macro_rules! each_predicted {
    ($i:ident, $s:ident = $values:ident by $mode:expr, $body:block) => {{
        let from = &VALUES8[$mode as usize % 9];
        each!(ROW in 8, {
            let word = from[ROW];
            each!(COLUMN in 8, {
                const $i: usize = ROW * 8 + COLUMN;
                let $s = $values[((word >> (8 * COLUMN)) as u32 & 127) as usize % 96];
                $body
            });
        });
    }};
}

/// Source less the prediction by `mode`, 8x8.
#[inline(always)]
unsafe fn less8(src: *const u16, stride: usize, v: &Values, mode: u32) -> [i32; 64] {
    let mut d = [0i32; 64];
    each_predicted!(I, s = v by mode, {
        // SAFETY: the caller's.
        d[I] = unsafe { i32::from(*src.add((I / 8) * stride + I % 8)) } - s;
    });
    d
}

/// The average the DC mode predicts from the sums of the `1 << log` samples
/// on either side.
#[inline(always)]
fn average(top: i32, left: i32, log: u32, avail: u32, mid: i32) -> i32 {
    let half = 1 << log >> 1;
    match (avail & A_TOP != 0, avail & A_LEFT != 0) {
        (true, true) => (top + left + 2 * half) >> (log + 1),
        (true, false) => (top + half) >> log,
        (false, true) => (left + half) >> log,
        (false, false) => mid,
    }
}

/// Source less the prediction `s`.
#[inline(always)]
unsafe fn less4(src: *const u16, stride: usize, s: &[i32; 16]) -> [i32; 16] {
    let mut d = [0i32; 16];
    each!(Y in 4, {
        // SAFETY: the caller's.
        let v = unsafe { four_aligned(src.add(Y * stride)) };
        each!(X in 4, { d[Y * 4 + X] = v[X] - s[Y * 4 + X] });
    });
    d
}

/// A 16x16 or chroma prediction: what it needs of the samples around, summed
/// up but for what single rows and columns repeat.
#[derive(Clone, Copy)]
struct Whole {
    /// As luma's modes: vertical, horizontal, DC, plane.
    mode: u32,
    /// The average of a 16x16 DC; the plane's constant.
    a: i32,
    /// The plane's slope to the right.
    b: i32,
    /// Its slope down.
    c: i32,
}

impl Whole {
    /// From the samples around `from`, `w` across and `h` down.
    #[inline(always)]
    unsafe fn new(
        from: *const u16,
        stride: isize,
        (w, h): (isize, isize),
        mode: u32,
        avail: u32,
        mid: i32,
    ) -> Whole {
        // SAFETY: what is available is inside the picture; a mode is only
        // used where what it reads is.
        let top = |x: isize| unsafe { at(from, x - stride) };
        let left = |y: isize| unsafe { at(from, y * stride - 1) };
        let mut p = Whole {
            mode,
            a: mid,
            b: 0,
            c: 0,
        };
        if mode == 2 && w == 16 {
            let (mut t, mut l) = (0, 0);
            if avail & A_TOP != 0 {
                each!(I in 16, { t += top(I as isize) });
            }
            if avail & A_LEFT != 0 {
                each!(I in 16, { l += left(I as isize) });
            }
            p.a = average(t, l, 4, avail, mid);
        }
        if mode == 3 {
            let scale = |n: isize, g: i32| {
                if n == 16 {
                    (5 * g + 32) >> 6
                } else {
                    (34 * g + 32) >> 6
                }
            };
            // From the corner (-1) on, both ways.
            let (mut b, mut c) = (0, 0);
            each!(I in 8, {
                let i = I as isize;
                if i < w / 2 {
                    b += (i as i32 + 1) * (top(w / 2 + i) - top(w / 2 - 2 - i));
                }
                if i < h / 2 {
                    c += (i as i32 + 1) * (left(h / 2 + i) - left(h / 2 - 2 - i));
                }
            });
            p.b = scale(w, b);
            p.c = scale(h, c);
            p.a = 16 * (left(h - 1) + top(w - 1))
                - p.b * (w as i32 / 2 - 1)
                - p.c * (h as i32 / 2 - 1)
                + 16;
        }
        p
    }

    /// The 4x4 block at `(bx, by)`.
    #[inline(always)]
    unsafe fn block(
        &self,
        from: *const u16,
        stride: isize,
        luma: bool,
        (bx, by): (usize, usize),
        avail: u32,
        max: i32,
    ) -> [i32; 16] {
        let (x, y) = (bx as isize * 4, by as isize * 4);
        // SAFETY: as `new`.
        let top = |i: isize| unsafe { at(from, x + i - stride) };
        let left = |i: isize| unsafe { at(from, (y + i) * stride - 1) };
        let mut s = [0i32; 16];
        match self.mode {
            0 => {
                let t = [top(0), top(1), top(2), top(3)];
                each!(I in 16, { s[I] = t[I % 4] });
            }
            1 => {
                let l = [left(0), left(1), left(2), left(3)];
                each!(I in 16, { s[I] = l[I / 4] });
            }
            2 => {
                let mut dc = self.a;
                if !luma {
                    // Off the diagonal a chroma block prefers one side.
                    let mut from = avail;
                    if avail & (A_TOP | A_LEFT) == A_TOP | A_LEFT {
                        if bx > 0 && by == 0 {
                            from = A_TOP;
                        } else if bx == 0 && by > 0 {
                            from = A_LEFT;
                        }
                    }
                    let (mut t, mut l) = (0, 0);
                    if from & A_TOP != 0 {
                        t = top(0) + top(1) + top(2) + top(3);
                    }
                    if from & A_LEFT != 0 {
                        l = left(0) + left(1) + left(2) + left(3);
                    }
                    dc = average(t, l, 2, from, self.a);
                }
                each!(I in 16, { s[I] = dc });
            }
            _ => {
                let start = self.a + self.b * x as i32 + self.c * y as i32;
                each!(I in 16, {
                    let v = start + self.b * (I as i32 % 4) + self.c * (I as i32 / 4);
                    s[I] = clip(v >> 5, 0, max);
                });
            }
        }
        s
    }
}

/// Whether a 16x16 or chroma mode, in luma's numbering, has its samples.
#[inline(always)]
fn whole_allowed(mode: u32, avail: u32) -> bool {
    allowed([0, 1, 2, 4][mode as usize & 3], avail)
}

/// Four times the SATD of a macroblock's `columns x rows` blocks predicted
/// whole by `mode`, from the picture at `from`.
#[inline(always)]
unsafe fn whole(
    p: &Enc,
    from: *const u16,
    o: usize,
    stride: usize,
    (columns, rows): (usize, usize),
    mode: u32,
    avail: u32,
) -> u32 {
    let mut sum = 0;
    // SAFETY: the caller's.
    unsafe {
        let from = from.add(o);
        let size = (columns as isize * 4, rows as isize * 4);
        let w = Whole::new(from, stride as isize, size, mode, avail, (p.max + 1) >> 1);
        let mut b = 0;
        while b < columns * rows {
            let at = (b % columns, b / columns);
            let s = w.block(from, stride as isize, columns == 4, at, avail, p.max);
            let k = o + at.1 * 4 * stride + at.0 * 4;
            sum += hadamard(&less4(p.src.add(k), stride, &s));
            b += 1;
        }
    }
    2 * sum
}

/// The `Intra_4x4` mode of the least SATD against the source `o` samples in,
/// predicted from the source, and four times that SATD with its bits.
#[inline(always)]
unsafe fn nearest(p: &Enc, o: usize, avail: u32, qp: i32) -> (u32, u32) {
    let stride = p.stride[0] as usize;
    let mid = (p.max + 1) >> 1;
    // SAFETY: the source.
    let e = unsafe { edge4(Beside::new(p.src.add(o), stride as isize), avail) };
    let v = around(&e, 4, avail, mid);
    let (dc, others) = (p.rate(qp, 6), p.rate(qp, 12));
    let mut best = (u32::MAX, 2);
    macro_rules! attempt {
        ($($mode:literal)*) => {
            $(if allowed($mode, avail) {
                let mut s = [0i32; 16];
                each!(I in 16, { s[I] = v[const { value(4, $mode, I as i32 % 4, I as i32 / 4) }] });
                // SAFETY: as above.
                let d = unsafe { less4(p.src.add(o), stride, &s) };
                let c = 2 * hadamard(&d) + if $mode == 2 { dc } else { others };
                if c < best.0 {
                    best = (c, $mode);
                }
            })*
        };
    }
    attempt!(0 1 2 3 4 5 6 7 8);
    best
}

/// What coding a macroblock intra would cost, about: as `Best::cost` with
/// all bits, predicted from the source around it. An item a macroblock.
///
/// # Safety
/// `p` describes live buffers, the source being loaded.
pub unsafe fn h264_enc_guess(p: &Enc, item: u32) {
    let (my, mx) = split(item, p.mbw);
    let stride = p.stride[0] as usize;
    let base = p.mb_off(0, mx, my);
    let around = available(p, (mx, my), (0, 0), 1);
    // SAFETY: the source, here and below.
    unsafe {
        let mut best = u32::MAX;
        let mut mode = 0;
        while mode < 4 {
            if whole_allowed(mode, around) {
                let w = whole(p, p.src, base, stride, (4, 4), mode, around);
                let c = w + p.rate(p.qp, 32);
                if c < best {
                    best = c;
                }
            }
            mode += 1;
        }
        let mut sum = p.rate(p.qp, 40);
        let mut b = 0;
        while b < 16 {
            let (bx, by) = (b & 3, b >> 2);
            let avail = available(p, (mx, my), (bx, by), 1);
            sum += nearest(p, base + by * 4 * stride + bx * 4, avail, p.qp).0;
            b += 1;
        }
        *p.guess.add(item as usize) = (if sum < best { sum } else { best }) * 23 / 20;
    }
}

// ----------------------------------------------------------------------
// The decision
// ----------------------------------------------------------------------

/// The macroblock at position `at` of the intra ones, and its place.
#[inline(always)]
unsafe fn listed(p: &Enc, at: u32) -> (u32, (u32, u32)) {
    // SAFETY: the caller's.
    let mb = unsafe { *p.intra_order.add(at as usize) };
    let (my, mx) = split(mb, p.mbw);
    (mb, (mx, my))
}

/// How many intra macroblocks the picture has.
#[inline(always)]
unsafe fn listed_count(p: &Enc) -> u32 {
    // SAFETY: the caller's.
    unsafe { *p.intra_runs }
}

/// A macroblock's [`Enc::tried`].
#[inline(always)]
unsafe fn tried(p: &Enc, mb: u32) -> *mut f32 {
    // SAFETY: the caller's.
    unsafe { p.tried.add((mb * TRIED_ALL) as usize) }
}

/// Codes a 4x4 block of an intra macroblock from the source around it, for
/// the ones beside it to be weighed against; its subsampled chroma is just
/// the source. Item `20 * position + part`: 16 blocks, then quarters of the
/// chroma.
///
/// # Safety
/// `p` describes live buffers; the inter macroblocks are reconstructed.
pub unsafe fn h264_enc_draft(p: &Enc, item: u32) {
    let (at, part) = split(item, 20);
    // SAFETY: this block's.
    unsafe {
        let (mb, (mx, my)) = listed(p, at);
        if part >= 16 {
            if p.chroma_w == 0 {
                return;
            }
            let quarter = part as usize & 3;
            let stride = p.stride[1] as usize;
            let rows = p.chroma_h as usize * 2;
            let base = p.mb_off(1 + (quarter >> 1), mx, my) + (quarter & 1) * rows * stride;
            let mut i = 0;
            while i < rows * 8 {
                let k = base + (i >> 3) * stride + (i & 7);
                *p.cur.add(k) = *p.src.add(k);
                i += 1;
            }
            return;
        }
        let (bx, by) = (part as usize & 3, part as usize >> 2);
        let stride = p.stride[0] as usize;
        let o = p.mb_off(0, mx, my) + by * 4 * stride + bx * 4;
        let avail = available(p, (mx, my), (bx, by), 1);
        let qp = i32::from((*p.coded.add(mb as usize)).qp);
        let (_, mode) = nearest(p, o, avail, qp);
        let e = edge4(Beside::new(p.src.add(o), stride as isize), avail);
        let s = gather4(&around(&e, 4, avail, (p.max + 1) >> 1), mode);
        code4(
            p,
            0,
            o,
            qp,
            &s,
            (p.cur.add(o), stride),
            core::ptr::null_mut(),
        );
    }
}

/// Codes a 4x4 block of the source, `o` samples in, predicted as `s`:
/// samples to `to`, rows `down` apart, and levels unless there is nowhere to
/// put them.
#[inline(always)]
unsafe fn code4(
    p: &Enc,
    plane: usize,
    o: usize,
    qp: i32,
    s: &[i32; 16],
    (to, down): (*mut u16, usize),
    levels: *mut i16,
) -> Quantised {
    let q = plane_qp(p, qp, plane);
    // SAFETY: the caller's.
    unsafe {
        let mut d = less4(p.src.add(o), p.stride[plane] as usize, s);
        forward4(&mut d);
        let c = quantise4(&mut d, false, q, lambda(p, qp));
        if !levels.is_null() {
            keep4(levels, &d);
        }
        // (Without levels there is only the prediction.)
        if c.any {
            restore4(&mut d, q, None, p.narrow != 0);
        }
        each!(I in 16, {
            *to.add((I / 4) * down + I % 4) = clip(s[I] + d[I], 0, p.max) as u16;
        });
        c
    }
}

/// Weighs one mode of one 4x4 block. Items go by mode, macroblock and
/// block, so that threads side by side do the same.
///
/// # Safety
/// `p` describes live buffers, the drafts being done.
pub unsafe fn h264_enc_try4(p: &Enc, item: u32) {
    // SAFETY: this item's cost; finished drafts.
    unsafe {
        let (mode, i) = split(item, listed_count(p) * 16);
        let (at, b) = (i >> 4, i & 15);
        let (mb, (mx, my)) = listed(p, at);
        let (bx, by) = (b as usize & 3, b as usize >> 2);
        let avail = available(p, (mx, my), (bx, by), 1);
        let mut cost = f32::MAX;
        if allowed(mode, avail) {
            let stride = p.stride[0] as usize;
            let o = p.mb_off(0, mx, my) + by * 4 * stride + bx * 4;
            let qp = i32::from((*p.coded.add(mb as usize)).qp);
            let e = edge4(Beside::new(p.cur.add(o), stride as isize), avail);
            let s = gather4(&around(&e, 4, avail, (p.max + 1) >> 1), mode);
            let mut d = less4(p.src.add(o), stride, &s);
            forward4(&mut d);
            cost = quantise4(&mut d, false, qp + p.qp_bd, lambda(p, qp)).cost;
        }
        *tried(p, mb).add((TRIED_4 + b * 9 + mode) as usize) = cost;
    }
}

/// The same for 8x8 blocks.
///
/// # Safety
/// As [`h264_enc_try4`].
pub unsafe fn h264_enc_try8(p: &Enc, item: u32) {
    // SAFETY: this item's cost; finished drafts.
    unsafe {
        let (mode, i) = split(item, listed_count(p) * 4);
        let (at, b) = (i >> 2, i & 3);
        let (mb, (mx, my)) = listed(p, at);
        let (bx, by) = (b as usize & 1, b as usize >> 1);
        let avail = available(p, (mx, my), (bx * 2, by * 2), 2);
        let mut cost = f32::MAX;
        if allowed(mode, avail) {
            let stride = p.stride[0] as usize;
            let o = p.mb_off(0, mx, my) + by * 8 * stride + bx * 8;
            let qp = i32::from((*p.coded.add(mb as usize)).qp);
            let e = edge8(Beside::new(p.cur.add(o), stride as isize), avail);
            let v = around(&e, 8, avail, (p.max + 1) >> 1);
            let mut d = less8(p.src.add(o), stride, &v, mode);
            forward8(&mut d);
            cost = weigh8(&d, qp + p.qp_bd, lambda(p, qp)).cost;
        }
        *tried(p, mb).add((TRIED_8 + b * 9 + mode) as usize) = cost;
    }
}

/// The bits of a second-level (DC) level.
#[inline(always)]
#[allow(
    clippy::manual_ilog2,
    reason = "the PTX is made without `core`, and `ilog2` has a panic for 0"
)]
fn dc_bits(l: i32) -> f32 {
    if l == 0 {
        0.4
    } else {
        2.5 + 2.0 * (31 - (abs(l) as u32).leading_zeros()) as f32
    }
}

/// The second-level transform of a 16x16 luma block's DC values.
#[inline(always)]
fn forward_dc16(dc: &mut [i32; 16]) {
    each!(I in 4, {
        const R: usize = I * 4;
        let v = hadamard4([dc[R], dc[R + 1], dc[R + 2], dc[R + 3]]);
        each!(K in 4, { dc[R + K] = v[K] });
    });
    each!(I in 4, {
        let v = hadamard4([dc[I], dc[I + 4], dc[I + 8], dc[I + 12]]);
        each!(K in 4, { dc[I + 4 * K] = v[K] });
    });
}

/// Weighs a mode of the subsampled chroma. Items go by mode, then
/// macroblock.
///
/// # Safety
/// As [`h264_enc_try4`].
pub unsafe fn h264_enc_try_chroma(p: &Enc, item: u32) {
    // SAFETY: this item's cost; finished drafts.
    unsafe {
        let (mode, at) = split(item, listed_count(p));
        let (mb, (mx, my)) = listed(p, at);
        let avail = available(p, (mx, my), (0, 0), 1);
        let qp = i32::from((*p.coded.add(mb as usize)).qp);
        let mut cost = f32::MAX;
        if whole_allowed(mode, avail) {
            let shape = (2, p.chroma_h as usize & 7);
            let stride = p.stride[1] as usize;
            let c = p.rate(qp, if mode == 2 { 2 } else { 10 })
                + whole(p, p.cur, p.mb_off(1, mx, my), stride, shape, mode, avail)
                + whole(p, p.cur, p.mb_off(2, mx, my), stride, shape, mode, avail);
            cost = c as f32;
        }
        *tried(p, mb).add((TRIED_CHROMA + mode) as usize) = cost;
    }
}

/// The mode of 4x4 block `i` in `modes`.
#[inline(always)]
fn mode_of(modes: &[u32; 2], i: usize) -> u32 {
    modes[(i >> 3) & 1] >> (4 * (i & 7)) & 15
}

/// The mode an `Intra_4x4` or 8x8 block at `(bx, by)` is predicted to have
/// (8.3.1.1): the smaller of its left and upper neighbours', which in an
/// inter macroblock count as DC. Another intra one's are what it was last
/// coded with, or, if `!known`, DC as well.
#[inline(always)]
unsafe fn predicted(
    p: &Enc,
    (mx, my): (u32, u32),
    (bx, by): (usize, usize),
    own: &[u32; 2],
    known: bool,
) -> u32 {
    let mb = my * p.mbw + mx;
    // SAFETY: a macroblock of the picture.
    let of = |mb: u32, i: usize| unsafe {
        if known && *p.marks.add(mb as usize) & IS_INTRA != 0 {
            let words = tried(p, mb).add(TRIED_SEEN as usize) as *const u32;
            *words.add(i >> 3) >> (4 * (i as u32 & 7)) & 15
        } else {
            2
        }
    };
    let left = if bx > 0 {
        mode_of(own, by * 4 + bx - 1)
    } else if mx > 0 {
        of(mb - 1, by * 4 + 3)
    } else {
        return 2;
    };
    let top = if by > 0 {
        mode_of(own, by * 4 + bx - 4)
    } else if my > 0 {
        of(mb - p.mbw, 12 + bx)
    } else {
        return 2;
    };
    if left < top { left } else { top }
}

/// The bits that say a block's mode, given the `likely` one.
#[inline(always)]
fn mode_bits(mode: u32, likely: u32) -> f32 {
    if mode == likely { 0.6 } else { 3.5 }
}

/// The two cheapest of a block's nine modes, whose costs are at `of`.
#[inline(always)]
unsafe fn cheapest(of: *const f32, likely: u32, lam: f32) -> [u32; 2] {
    let (mut a, mut b) = ((2, f32::MAX), (2, f32::MAX));
    let mut attempt = |mode: u32, c: f32| {
        let c = c + lam * mode_bits(mode, likely);
        if c < a.1 {
            b = a;
            a = (mode, c);
        } else if c < b.1 {
            b = (mode, c);
        }
    };
    // SAFETY: the caller's.
    each!(MODE in 8, { attempt(MODE as u32, unsafe { *of.add(MODE) }) });
    // SAFETY: as above.
    attempt(8, unsafe { *of.add(8) });
    [a.0, b.0]
}

/// The least of the four costs at `of`, and its place.
#[inline(always)]
unsafe fn least(of: *const f32) -> (u32, f32) {
    let mut best = (2, f32::MAX);
    each!(MODE in 4, {
        // SAFETY: the caller's.
        let c = unsafe { *of.add(MODE) };
        if c < best.1 {
            best = (MODE as u32, c);
        }
    });
    best
}

/// `modes` with the 4x4 block at raster `r`, or the 8x8 one that starts
/// there, having `mode`.
#[inline(always)]
fn with_mode(modes: [u32; 2], r: usize, big: bool, mode: u32) -> [u32; 2] {
    let shift = 4 * (r as u32 & 7);
    // Rows of an 8x8 block share a word.
    let ones = if big { 0x0011_0011 } else { 1 } << shift;
    let set = |w: u32| (w & !(15 * ones)) | (mode * ones);
    if r < 8 {
        [set(modes[0]), modes[1]]
    } else {
        [modes[0], set(modes[1])]
    }
}

/// Gives an intra macroblock the chroma mode that costs least, and its
/// blocks modes for the neighbours to go by until they are tried together.
/// An item a macroblock, by position.
///
/// # Safety
/// `p` describes live buffers, all modes being weighed.
pub unsafe fn h264_enc_pick(p: &Enc, item: u32) {
    // SAFETY: this macroblock's.
    unsafe {
        let (mb, place) = listed(p, item);
        let t = tried(p, mb);
        let coded = p.coded.add(mb as usize);
        let lam = lambda(p, i32::from((*coded).qp));
        let mut own = [0x2222_2222u32; 2];
        let mut b = 0;
        while b < 16 {
            let r = ORDER4[b & 15] as usize;
            let likely = predicted(p, place, (r & 3, r >> 2), &own, false);
            let [mode, _] = cheapest(t.add(TRIED_4 as usize + r * 9), likely, lam);
            own = with_mode(own, r, false, mode);
            b += 1;
        }
        see(p, mb, own);
        if p.chroma_w != 0 {
            // DC, horizontal, vertical, plane.
            let mode = least(t.add(TRIED_CHROMA as usize)).0;
            (*coded).mode_c = [2u8, 1, 0, 3][mode as usize & 3];
        }
    }
}

/// Leaves a macroblock's modes for its neighbours.
#[inline(always)]
unsafe fn see(p: &Enc, mb: u32, modes: [u32; 2]) {
    // SAFETY: the caller's.
    unsafe {
        let seen = tried(p, mb).add(TRIED_SEEN as usize).cast::<u32>();
        *seen = modes[0];
        *seen.add(1) = modes[1];
    }
}

// ----------------------------------------------------------------------
// The coding
// ----------------------------------------------------------------------

/// The macroblock an item of [`h264_enc_trial`] and [`h264_enc_commit`] is
/// for, if any, and which of `parts` things to do to it: threads go in
/// groups of 32 that do the same to 32 macroblocks. The bits of an item from
/// 16 up are a level, whose macroblocks [`Enc::intra_runs`] has; or, from
/// [`ROUGH`] on, bits 28 and 29 are a colour, no macroblock's neighbours
/// having its own, and all of the picture's are gone through.
#[inline(always)]
unsafe fn turn(p: &Enc, item: u32, parts: u32) -> Option<(u32, (u32, u32), u32)> {
    let rough = item >= ROUGH;
    let i = item & if rough { 0x0fff_ffff } else { 0xffff };
    let (group, lane) = (i >> 5, i & 31);
    let (more, part) = split(group, parts);
    let mut at = more * 32 + lane;
    // SAFETY: the caller's.
    unsafe {
        let mut end = listed_count(p);
        if !rough {
            let run = p.intra_runs.add(1 + (item >> 16 & 0xfff) as usize);
            at += *run;
            end = *run.add(1);
        }
        if at >= end {
            return None;
        }
        let (mb, place) = listed(p, at);
        if rough && (place.0 + 2 * place.1) & 3 != item >> 28 & 3 {
            return None;
        }
        Some((mb, place, part))
    }
}

/// Where a macroblock's luma is kept as part `which` of a trial left it: 256
/// samples, and as many levels. One more is for what a trial tries.
#[inline(always)]
unsafe fn tile(p: &Enc, mb: u32, which: u32) -> (*mut u16, *mut i16) {
    // SAFETY: the caller's.
    unsafe {
        let samples = p.tiles.add(((mb * TILES + which) * 512) as usize);
        (samples, samples.add(256).cast::<i16>())
    }
}

/// Codes an intra macroblock one of the ways it can be. Its luma goes to a
/// side: what comes of it by 4x4 blocks, by 8x8 ones, and by each
/// `Intra_16x16` mode; its two planes of chroma go where they belong. See
/// [`turn`] for the items, of [`TRIALS`] parts.
///
/// With [`CODE`] there is nothing to try: the last two planes of 4:4:4 are
/// coded in place the way the first was decided to be, each by one of three
/// parts, one for each kind.
///
/// All of a group's threads do the same part, so a card has the whole
/// macroblock in the time of its longest.
///
/// # Safety
/// `p` describes live buffers; the macroblocks to the left, above left, above
/// and above right of this one are reconstructed, or roughly so.
pub unsafe fn h264_enc_trial(p: &Enc, item: u32) {
    // SAFETY: this macroblock's, and neighbours nobody writes.
    unsafe {
        let code = item < ROUGH && item & CODE != 0;
        let parts = if code { 6 } else { TRIALS };
        let Some((mb, place, part)) = turn(p, item, parts) else {
            return;
        };
        let coded = p.coded.add(mb as usize);
        let qp = i32::from((*coded).qp);
        let t = tried(p, mb);
        if !code && part >= TRIALS - 2 {
            if p.chroma_w != 0 {
                let c = part as usize & 1;
                let mode = [2u32, 1, 0, 3][(*coded).mode_c as usize & 3];
                *t.add(TRIED_CBP as usize + c) = f32::from(code_chroma(p, place, c, qp, mode));
            }
            return;
        }
        let (mut plane, mut way, mut modes) = (0, part, None);
        let mut mode16 = part.wrapping_sub(2) & 3;
        let (samples, mut levels) = tile(p, mb, part);
        let mut to = (samples, 16);
        if code {
            let (k, w) = split(part, 3);
            // (No plane is past the third.)
            (plane, way) = (k as usize % 2 + 1, w);
            if way != kind_way((*coded).kind) {
                return;
            }
            modes = Some((*coded).modes);
            mode16 = u32::from((*coded).mode16);
            to = (
                p.cur.add(p.mb_off(plane, place.0, place.1)),
                p.stride[plane] as usize,
            );
            levels = p.coef.add((mb * p.mb_coefs) as usize + plane * 256);
        } else {
            let avail = available(p, place, (0, 0), 1);
            let can = match way {
                0 => true,
                1 => p.t8x8 != 0,
                _ => whole_allowed(mode16, avail),
            };
            if !can {
                *t.add((TRIED_COST + part) as usize) = f32::MAX;
                return;
            }
        }
        let c = match way {
            0 => code_4x4(p, place, plane, qp, modes, to, levels),
            1 => code_8x8(p, place, plane, qp, modes, to, levels),
            _ => code_16x16(p, place, plane, qp, mode16, to, levels),
        };
        if code {
            *t.add(TRIED_CBP as usize + plane - 1) = f32::from(quarters(c.nz, way == 2));
            return;
        }
        // Which kind it is takes a bit where there is a choice of size.
        *t.add((TRIED_COST + part) as usize) = c.cost + if way < 2 { lambda(p, qp) } else { 0.0 };
        *t.add((TRIED_NZ + part) as usize) = f32::from_bits(c.nz);
        if way < 2 {
            let at = t.add((TRIED_MODES + 2 * way) as usize).cast::<u32>();
            *at = c.modes[0];
            *at.add(1) = c.modes[1];
        }
    }
}

/// The part of [`h264_enc_trial`] that codes a macroblock of this kind.
#[inline(always)]
fn kind_way(kind: u8) -> u32 {
    if kind == K_I4 {
        0
    } else if kind == K_I8 {
        1
    } else {
        2
    }
}

/// Decides how an intra macroblock is predicted, by what its trials came to,
/// and puts that in the picture. See [`turn`] for the items, of four parts:
/// the rows of blocks.
///
/// # Safety
/// As [`h264_enc_trial`], the same macroblock's being done.
pub unsafe fn h264_enc_commit(p: &Enc, item: u32) {
    // SAFETY: this macroblock's.
    unsafe {
        let Some((mb, place, part)) = turn(p, item, 4) else {
            return;
        };
        let t: *const f32 = tried(p, mb);
        // The kinds with one mode for all go first in a tie, then 8x8.
        let costs = t.add(TRIED_COST as usize);
        let (mode16, mut cost) = least(costs.add(2));
        let mut which = mode16 + 2;
        if *costs.add(1) < cost {
            (which, cost) = (1, *costs.add(1));
        }
        if *costs < cost {
            which = 0;
        }
        let (samples, levels) = tile(p, mb, which);
        let to = p.cur.add(p.mb_off(0, place.0, place.1));
        let stride = p.stride[0] as usize;
        let coef = p.coef.add((mb * p.mb_coefs) as usize);
        let mut y = part as usize * 4;
        while y < part as usize * 4 + 4 {
            each!(X in 16, { *to.add(y * stride + X) = *samples.add(y * 16 + X) });
            each!(X in 16, { *coef.add(y * 16 + X) = *levels.add(y * 16 + X) });
            y += 1;
        }
        if part != 0 {
            return;
        }
        let whole = which > 1;
        let mut modes = [0x2222_2222; 2];
        if !whole {
            let from = t.add((TRIED_MODES + 2 * which) as usize).cast::<u32>();
            modes = [*from, *from.add(1)];
        }
        let nz = (*t.add((TRIED_NZ + which) as usize)).to_bits();
        see(p, mb, modes);
        let kind = match which {
            0 => K_I4,
            1 => K_I8,
            _ => K_I16,
        };
        let coded = p.coded.add(mb as usize);
        (*coded).kind = kind;
        (*coded).t8x8 = u8::from(kind == K_I8);
        (*coded).mode16 = mode16 as u8;
        (*coded).modes = modes;
        (*coded).nz = nz as u16;
        (*coded).cbp_luma = quarters(nz, whole);
        if p.chroma_w != 0 {
            let (a, b) = (*t.add(TRIED_CBP as usize), *t.add(TRIED_CBP as usize + 1));
            (*coded).cbp_chroma = if a > b { a } else { b } as u8;
        }
        // The strengths do not depend on it, only which edges are.
        (*p.edges.add(mb as usize)).flags = u8::from(kind == K_I8);
    }
}

/// `CodedBlockPatternLuma` of the 4x4 blocks with levels, or of an
/// `Intra_16x16` macroblock's.
#[inline(always)]
fn quarters(nz: u32, whole: bool) -> u8 {
    let mut cbp = 0;
    each!(Q in 4, {
        if nz & (0x33 << ((Q & 1) * 2 + (Q >> 1) * 8)) != 0 {
            cbp |= 1 << Q;
        }
    });
    if whole && nz != 0 { 15 } else { cbp }
}

/// Joins what the other planes coded as luma ask of the coded block pattern
/// to the first's.
/// An item a macroblock, by position.
///
/// # Safety
/// `p` describes live buffers, the intra macroblocks being coded.
pub unsafe fn h264_enc_join(p: &Enc, item: u32) {
    // SAFETY: this macroblock's.
    unsafe {
        let (mb, _) = listed(p, item);
        let t = tried(p, mb).add(TRIED_CBP as usize);
        let (a, b) = (*t as u8, *t.add(1) as u8);
        let coded = p.coded.add(mb as usize);
        (*coded).cbp_luma |= a | b;
    }
}

/// What coding a plane by blocks gave.
struct ByBlocks {
    /// The 4x4 blocks with levels, by raster.
    nz: u32,
    /// The blocks' modes.
    modes: [u32; 2],
    /// Squared error and bits, in squared error.
    cost: f32,
}

/// What is beside the block at `(bx, by)` of a macroblock: its own samples
/// where those are at `to`, others' where they are in the picture, `at`
/// being its first there.
#[inline(always)]
fn beside(
    at: *const u16,
    stride: usize,
    (to, down): (*const u16, usize),
    (bx, by): (usize, usize),
) -> Beside {
    let (x, y) = (bx * 4, by * 4);
    let mut b = Beside::new(at.wrapping_add(y * stride + x), stride as isize);
    let own = to.wrapping_add(y * down + x);
    if by > 0 {
        b.top = own.wrapping_sub(down);
        if bx > 0 {
            b.corner = own.wrapping_sub(down + 1);
        }
    }
    if bx > 0 {
        b.left = own.wrapping_sub(1);
        b.down = down as isize;
    }
    b
}

/// Codes one plane of a macroblock by 4x4 blocks, by `modes` or the cheapest
/// for where they are: the samples to `to`, rows that far apart, and the
/// levels.
#[inline(always)]
unsafe fn code_4x4(
    p: &Enc,
    (mx, my): (u32, u32),
    plane: usize,
    qp: i32,
    modes: Option<[u32; 2]>,
    to: (*mut u16, usize),
    levels: *mut i16,
) -> ByBlocks {
    let stride = p.stride[plane] as usize;
    let base = p.mb_off(plane, mx, my);
    let mb = my * p.mbw + mx;
    let lam = lambda(p, qp);
    let mut all = ByBlocks {
        nz: 0,
        modes: modes.unwrap_or([0x2222_2222; 2]),
        cost: 0.0,
    };
    let mut b = 0;
    while b < 16 {
        let r = ORDER4[b & 15] as usize;
        let (bx, by) = (r & 3, r >> 2);
        let avail = available(p, (mx, my), (bx, by), 1);
        let o = by * 4 * stride + bx * 4;
        // SAFETY: this macroblock's, and finished neighbours.
        unsafe {
            let from = beside(p.cur.add(base), stride, (to.0, to.1), (bx, by));
            let e = edge4(from, avail);
            let mut mode = mode_of(&all.modes, r);
            if modes.is_none() {
                let likely = predicted(p, (mx, my), (bx, by), &all.modes, true);
                let costs = tried(p, mb).add(TRIED_4 as usize + r * 9);
                mode = cheapest(costs, likely, lam)[0];
                all.modes = with_mode(all.modes, r, false, mode);
                all.cost += lam * mode_bits(mode, likely);
            }
            let s = gather4(&around(&e, 4, avail, (p.max + 1) >> 1), mode);
            let to = (to.0.add(by * 4 * to.1 + bx * 4), to.1);
            let c = code4(p, plane, base + o, qp, &s, to, levels.add(r * 16));
            all.cost += c.cost;
            if c.any {
                all.nz |= 1 << r;
            }
        }
        b += 1;
    }
    all
}

/// The same by 8x8 blocks.
#[inline(always)]
unsafe fn code_8x8(
    p: &Enc,
    (mx, my): (u32, u32),
    plane: usize,
    qp: i32,
    modes: Option<[u32; 2]>,
    to: (*mut u16, usize),
    levels: *mut i16,
) -> ByBlocks {
    let stride = p.stride[plane] as usize;
    let base = p.mb_off(plane, mx, my);
    let mb = my * p.mbw + mx;
    let q = plane_qp(p, qp, plane);
    let lam = lambda(p, qp);
    let mut all = ByBlocks {
        nz: 0,
        modes: modes.unwrap_or([0x2222_2222; 2]),
        cost: 0.0,
    };
    let mut b = 0;
    while b < 4 {
        let (bx, by) = ((b & 1) * 2, (b >> 1) * 2);
        let r = by * 4 + bx;
        let avail = available(p, (mx, my), (bx, by), 2);
        let o = base + by * 4 * stride + bx * 4;
        // SAFETY: this macroblock's, and finished neighbours.
        unsafe {
            let from = beside(p.cur.add(base), stride, (to.0, to.1), (bx, by));
            let e = edge8(from, avail);
            let mut likely = 9;
            let mut two = [mode_of(&all.modes, r); 2];
            if modes.is_none() {
                likely = predicted(p, (mx, my), (bx, by), &all.modes, true);
                two = cheapest(tried(p, mb).add(TRIED_8 as usize + b * 9), likely, lam);
            }
            let v = around(&e, 8, avail, (p.max + 1) >> 1);
            let own = to.0.add(by * 4 * to.1 + bx * 4);
            let mut best = f32::MAX;
            let mut mode = 2;
            let mut any = false;
            // Which of the two it is, what is beside it now decides: not even
            // the picture's other macroblocks were final when they were tried.
            let mut i = 0;
            while i < 2 {
                let m = two[i & 1];
                if i == 0 || (m != two[0] && p.lists == 0) {
                    let from = &VALUES8[m as usize % 9];
                    let kept = if i == 0 {
                        levels.add(b * 64)
                    } else {
                        tile(p, mb, TILES - 1).1.add(b * 64)
                    };
                    let source = |y: usize| {
                        let word = from[y & 7];
                        let own = p.src.add(o + y * stride);
                        let mut row = [0i32; 8];
                        each!(X in 8, {
                            row[X] = i32::from(*own.add(X))
                                - v[((word >> (8 * X)) as u32 & 127) as usize % 96];
                        });
                        row
                    };
                    let c = code8_alone(source, q, lam, kept);
                    let cost = c.cost + lam * mode_bits(m, likely);
                    if cost < best {
                        best = cost;
                        mode = m;
                        any = c.any;
                        if i == 1 {
                            let d = fetch8(kept);
                            each!(I in 64, { *levels.add(b * 64 + I) = d[I] as i16 });
                        }
                        let put = |y: usize, row: [i32; 8]| {
                            let word = from[y & 7];
                            let to = own.add(y * to.1);
                            each!(X in 8, {
                                let s = v[((word >> (8 * X)) as u32 & 127) as usize % 96];
                                *to.add(X) = clip(s + row[X], 0, p.max) as u16;
                            });
                        };
                        if any {
                            restore8_alone(kept, q, p.narrow != 0, put);
                        } else {
                            let mut y = 0;
                            while y < 8 {
                                put(y, [0; 8]);
                                y += 1;
                            }
                        }
                    }
                }
                i += 1;
            }
            all.modes = with_mode(all.modes, r, true, mode);
            all.cost += best;
            if any {
                all.nz |= 0x33 << r;
            }
        }
        b += 1;
    }
    all
}

/// Codes one plane as `Intra_16x16` by `mode`, which is allowed: the samples to
/// `to`, rows that far apart, and the levels. The blocks said to have some
/// are those that do besides the DC.
#[inline(always)]
unsafe fn code_16x16(
    p: &Enc,
    (mx, my): (u32, u32),
    plane: usize,
    qp: i32,
    mode: u32,
    to: (*mut u16, usize),
    levels: *mut i16,
) -> ByBlocks {
    let stride = p.stride[plane] as usize;
    let base = p.mb_off(plane, mx, my);
    let (q, lam) = (plane_qp(p, qp, plane), lambda(p, qp));
    let avail = available(p, (mx, my), (0, 0), 1);
    let mut dc = [0i32; 16];
    let mut all = ByBlocks {
        nz: 0,
        modes: [0x2222_2222; 2],
        cost: lam * 3.0,
    };
    // SAFETY: this macroblock's, and finished neighbours.
    unsafe {
        let from = p.cur.add(base);
        let mid = (p.max + 1) >> 1;
        let w = Whole::new(from, stride as isize, (16, 16), mode, avail, mid);
        let mut b = 0;
        while b < 16 {
            let at = (b & 3, b >> 2);
            let s = w.block(from, stride as isize, true, at, avail, p.max);
            let o = base + at.1 * 4 * stride + at.0 * 4;
            let mut d = less4(p.src.add(o), stride, &s);
            forward4(&mut d);
            dc[b & 15] = d[0];
            let c = quantise4(&mut d, true, q, lam);
            all.cost += c.cost;
            if c.any {
                all.nz |= 1 << b;
            }
            d[0] = 0;
            keep4(levels.add(b * 16), &d);
            b += 1;
        }
        let plain = dc;
        forward_dc16(&mut dc);
        each!(I in 16, {
            dc[I] = quantise_dc(dc[I], q, 2, 4);
            all.cost += lam * dc_bits(dc[I]);
            *levels.add(I * 16) = clip(dc[I], -32768, 32767) as i16;
        });
        restore_dc16(&mut dc, q);
        each!(I in 16, {
            // A coefficient is four of what the inverse takes, and the
            // square of its error 16 of the samples'.
            let e = plain[I] as f32 - dc[I] as f32 * 0.25;
            all.cost += e * e * 0.0625;
        });
        // The neighbours' samples are still what they were.
        let mut b = 0;
        while b < 16 {
            let at = (b & 3, b >> 2);
            let s = w.block(from, stride as isize, true, at, avail, p.max);
            let mut d = fetch4(levels.add(b * 16));
            restore4(&mut d, q, Some(dc[b & 15]), p.narrow != 0);
            let own = to.0.add(at.1 * 4 * to.1 + at.0 * 4);
            each!(I in 16, {
                *own.add((I / 4) * to.1 + I % 4) = clip(s[I] + d[I], 0, p.max) as u16;
            });
            b += 1;
        }
    }
    all
}

/// Codes one plane of its subsampled chroma: what it asks of the coded block
/// pattern.
#[inline(always)]
unsafe fn code_chroma(p: &Enc, (mx, my): (u32, u32), c: usize, qp: i32, mode: u32) -> u8 {
    let stride = p.stride[1] as usize;
    let base = p.mb_off(1 + c, mx, my);
    let avail = available(p, (mx, my), (0, 0), 1);
    let rows = p.chroma_h as usize & 7;
    // SAFETY: as [`code_16x16`].
    unsafe {
        let from = p.cur.add(base);
        let size = (8, rows as isize * 4);
        let w = Whole::new(from, stride as isize, size, mode, avail, (p.max + 1) >> 1);
        let mut b = 0;
        while b < 2 * rows {
            let at = (b & 1, b >> 1);
            let s = w.block(from, stride as isize, false, at, avail, p.max);
            let o = base + at.1 * 4 * stride + at.0 * 4;
            each!(I in 16, {
                *p.cur.add(o + (I / 4) * stride + I % 4) = s[I] as u16;
            });
            b += 1;
        }
        let mb = my * p.mbw + mx;
        let (cbp, _) = chroma_levels(p, mb, c, qp, 4);
        chroma_add(p, mb, c, qp, cbp);
        cbp
    }
}
