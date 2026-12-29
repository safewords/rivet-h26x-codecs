//! Transforms, quantisation, and what inter macroblocks make of them.

use super::h264_dec::{abs, clip, fdct4, idct4, idct8, reg, split};
use super::motion::Grid;
use super::source::four_aligned;
use super::{Coded, Enc, K_DIRECT, K_INTER, K_SKIP};

/// `$body` for each `$i` below 2, 4, 8, 16 or 64, a constant in it. An array
/// that is only read and written at constant places stays in registers on a
/// card, where a thread's own memory is as far away as the picture; a loop
/// does not promise that.
macro_rules! each {
    ($i:ident in 2, $body:block) => {{
        each!(@ $i, $body, 0, 1);
    }};
    ($i:ident in 4, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3);
    }};
    ($i:ident in 5, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3, 4);
    }};
    ($i:ident in 7, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3, 4, 5, 6);
    }};
    ($i:ident in 9, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3, 4, 5, 6, 7, 8);
    }};
    ($i:ident in 25, $body:block) => {{
        each!(HIGH in 5, {
            each!(LOW in 5, {
                const $i: usize = HIGH * 5 + LOW;
                $body
            })
        });
    }};
    ($i:ident in 8, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3, 4, 5, 6, 7);
    }};
    ($i:ident in 13, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
    }};
    ($i:ident in 16, $body:block) => {{
        each!(@ $i, $body, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }};
    ($i:ident in 64, $body:block) => {{
        each!(HIGH in 8, {
            each!(LOW in 8, {
                const $i: usize = HIGH * 8 + LOW;
                $body
            })
        });
    }};
    (@ $i:ident, $body:block, $($n:literal),*) => {
        $({
            const $i: usize = $n;
            $body
        })*
    };
}
pub(super) use each;

/// The forward multipliers of a 4x4 transform, by quantiser and class of
/// position (both even, one odd, both odd).
static MF4: [[u16; 3]; 6] = [
    [13107, 8066, 5243],
    [11916, 7490, 4660],
    [10082, 6554, 4194],
    [9362, 5825, 3647],
    [8192, 5243, 3355],
    [7282, 4559, 2893],
];

/// Their inverse (8.5.9's normAdjust4x4).
static SCALE4: [[u8; 3]; 6] = [
    [10, 13, 16],
    [11, 14, 18],
    [13, 16, 20],
    [14, 18, 23],
    [16, 20, 25],
    [18, 23, 29],
];

/// The 8x8 transform's, by [`CLASS8`].
static MF8: [[u16; 6]; 6] = [
    [13107, 11428, 20972, 12222, 16777, 15481],
    [11916, 10826, 19174, 11058, 14980, 14290],
    [10082, 8943, 15978, 9675, 12710, 11985],
    [9362, 8228, 14913, 8931, 11984, 11259],
    [8192, 7346, 13159, 7740, 10486, 9777],
    [7282, 6428, 11570, 6830, 9118, 8640],
];

/// normAdjust8x8.
static SCALE8: [[u8; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// The class of an 8x8 coefficient, by the low two bits of its row and
/// column.
const CLASS8: [u8; 16] = [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1];

/// Frame scans.
const ZIGZAG4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
#[rustfmt::skip]
const ZIGZAG8: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// One over the squared length of each row of the transforms, whose
/// products turn a coefficient's squared error into the samples'.
const NORM4: [f32; 4] = [0.25, 0.1, 0.25, 0.1];
const NORM8: [f32; 8] = [
    0.125,
    0.110_726_64,
    0.2,
    0.110_726_64,
    0.125,
    0.110_726_64,
    0.2,
    0.110_726_64,
];

/// The luma-style 4x4 blocks in coding order, as raster positions.
pub(super) static ORDER4: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// Both dimensions of the forward 4x4 transform.
#[inline(always)]
pub(super) fn forward4(d: &mut [i32; 16]) {
    each!(I in 4, {
        const R: usize = I * 4;
        let f = fdct4([d[R], d[R + 1], d[R + 2], d[R + 3]]);
        d[R] = f[0];
        d[R + 1] = f[1];
        d[R + 2] = f[2];
        d[R + 3] = f[3];
    });
    each!(I in 4, {
        let f = fdct4([d[I], d[4 + I], d[8 + I], d[12 + I]]);
        d[I] = f[0];
        d[4 + I] = f[1];
        d[8 + I] = f[2];
        d[12 + I] = f[3];
    });
}

/// One dimension of the forward 8x8 transform.
#[inline(always)]
fn fdct8(x: [i32; 8]) -> [i32; 8] {
    let (a0, a1, a2, a3) = (x[0] + x[7], x[1] + x[6], x[2] + x[5], x[3] + x[4]);
    let (a4, a5, a6, a7) = (x[0] - x[7], x[1] - x[6], x[2] - x[5], x[3] - x[4]);
    let (b0, b1, b2, b3) = (a0 + a3, a1 + a2, a0 - a3, a1 - a2);
    let b4 = a5 + a6 + ((a4 >> 1) + a4);
    let b5 = a4 - a7 - ((a6 >> 1) + a6);
    let b6 = a4 + a7 - ((a5 >> 1) + a5);
    let b7 = a5 - a6 + ((a7 >> 1) + a7);
    [
        b0 + b1,
        b4 + (b7 >> 2),
        b2 + (b3 >> 1),
        b5 + (b6 >> 2),
        b0 - b1,
        b6 - (b5 >> 2),
        (b2 >> 1) - b3,
        (b4 >> 2) - b7,
    ]
}

/// Eight values of `d` from `o` on, `step` apart.
#[inline(always)]
fn eight(d: &[i32; 64], o: usize, step: usize) -> [i32; 8] {
    [
        d[o],
        d[o + step],
        d[o + 2 * step],
        d[o + 3 * step],
        d[o + 4 * step],
        d[o + 5 * step],
        d[o + 6 * step],
        d[o + 7 * step],
    ]
}

/// Both dimensions of the forward 8x8 transform.
#[inline(always)]
pub(super) fn forward8(d: &mut [i32; 64]) {
    each!(I in 8, {
        let v = fdct8(eight(d, I * 8, 1));
        each!(K in 8, { d[I * 8 + K] = v[K] });
    });
    each!(I in 8, {
        let v = fdct8(eight(d, I, 8));
        each!(K in 8, { d[K * 8 + I] = v[K] });
    });
}

/// What a quantised block costs.
#[derive(Clone, Copy)]
pub(super) struct Quantised {
    /// Its squared error and bits, in squared error.
    pub cost: f32,
    /// What leaving it out would cost.
    pub zero: f32,
    /// Whether a level is not zero.
    pub any: bool,
}

/// One or the other, both being there by then: no branch for the threads of a
/// group to part at.
#[inline(always)]
fn pick<T: Copy>(c: bool, a: T, b: T) -> T {
    if c { a } else { b }
}

/// The bits of a level's magnitude and sign, about what CABAC spends.
#[inline(always)]
#[allow(
    clippy::manual_ilog2,
    reason = "the PTX is made without `core`, and `ilog2` has a panic for 0"
)]
fn level_bits(l: i32) -> f32 {
    if l > 14 {
        // An escape: an Exp-Golomb code of what is left.
        return 13.0 + 2.0 * (31 - ((l - 13) as u32).leading_zeros()) as f32;
    }
    pick(l == 1, 0.8, 1.1 + 0.6 * l as f32)
}

/// How far the choice of a block's levels has come, from its last position
/// down. Everything is in squares of the quantiser's step.
struct Walk {
    /// The error of ending before here.
    rest: f32,
    /// The least cost from here on.
    best: f32,
    /// One past the last level.
    end: u32,
}

/// What the flags of a block's levels cost.
#[derive(Clone, Copy)]
struct Flags {
    /// What a bit does.
    bit: f32,
    /// That a level is not zero and more follow; that none do; that it is
    /// zero.
    more: f32,
    last: f32,
    skip: f32,
}

impl Flags {
    /// By their bits: that a level is not zero, that it is, that more
    /// follow, that none do.
    #[inline(always)]
    fn new(bit: f32, [sig, skip, more, last]: [f32; 4]) -> Flags {
        Flags {
            bit,
            more: bit * (sig + more),
            last: bit * (sig + last),
            skip: bit * skip,
        }
    }
}

impl Walk {
    /// The level of a coefficient that is `v` steps, at scan position `k`.
    #[inline(always)]
    fn take(&mut self, v: f32, k: u32, f: Flags) -> i32 {
        let a = pick(v < 0.0, -v, v);
        // SAFETY: a coefficient of at most 24 bits, over a step of a half or
        // more.
        let nearest = unsafe { (a + 0.5).to_int_unchecked::<i32>() };
        let none = a * a;
        // Zero, before something.
        let mut c = none + f.skip;
        let mut level = 0;
        // As the last one.
        let mut c_last = f32::MAX;
        let mut last_level = 0;
        // Most are nothing, for all of a group of threads.
        if nearest > 0 {
            let e = a - nearest as f32;
            let mut l = nearest;
            let mut least = e * e + f.bit * level_bits(nearest);
            if nearest > 1 {
                let less = (e + 1.0) * (e + 1.0) + f.bit * level_bits(nearest - 1);
                l -= i32::from(less < least);
                least = pick(less < least, less, least);
            }
            let on = least + f.more;
            level = pick(on < c, l, 0);
            c = pick(on < c, on, c);
            c_last = least + f.last;
            last_level = l;
        }
        // `best` already has the cost of what follows, if anything does.
        let (ended, ending, going) = (self.end != 0, c_last + self.rest, self.best + c);
        #[allow(
            clippy::needless_bitwise_bool,
            reason = "both sides are at hand, and a branch costs a device more"
        )]
        let ends = (last_level > 0) & (!ended | (ending < going));
        self.best = pick(ends, ending, pick(ended, going, self.best));
        self.end = pick(ends, k + 1, self.end);
        level = pick(ends, last_level, pick(ended, level, 0));
        self.rest += none;
        pick(v < 0.0, -level, level)
    }

    /// The block's cost where the step's square is `unit`, and one past its
    /// last level.
    #[inline(always)]
    fn done(&self, bit: f32, unit: f32) -> (Quantised, u32) {
        // A flag says whether there is anything.
        let zero = self.rest + bit * 0.4;
        let some = self.best + bit * 0.8;
        let any = self.end != 0 && some < zero;
        let q = Quantised {
            cost: pick(any, some, zero) * unit,
            zero: zero * unit,
            any,
        };
        (q, pick(any, self.end, 0))
    }
}

const START: Walk = Walk {
    rest: 0.0,
    best: 0.0,
    end: 0,
};

/// The flags of a 4x4 block's levels, in bits; and of an 8x8 block's, where
/// the later ones share contexts and say less each.
const FLAGS4: [f32; 4] = [1.6, 1.3, 0.5, 5.0];
const FLAGS8: [f32; 4] = [1.1, 0.25, 0.06, 1.8];

/// The square of a quantiser's step in the samples' error, about: the
/// tables' rounding makes it up to 5% another for some coefficients.
#[inline(always)]
fn step_square(size: f32, norm: f32) -> f32 {
    size * size * norm
}

/// Quantises the coefficients of a 4x4 block in place, but for the first
/// where that is a `dc` coded elsewhere. Each level is rounded to the
/// nearest, or down, or to nothing, whichever its error and its bits make
/// cheapest; and the block ends where that is cheapest over all. `qp`
/// includes the depth's offset, and `lambda` is what a bit is worth in
/// squared error.
#[inline(always)]
pub(super) fn quantise4(d: &mut [i32; 16], dc: bool, qp: i32, lambda: f32) -> Quantised {
    let (q6, m) = split(qp as u32, 6);
    let m = &MF4[m as usize % 6];
    // The step is this over the multiplier.
    let unit = (1u32 << ((q6 + 15) & 31)) as f32;
    let per = [
        f32::from(m[0]) / unit,
        f32::from(m[1]) / unit,
        f32::from(m[2]) / unit,
    ];
    let square = step_square(unit / f32::from(m[0]), NORM4[0] * NORM4[0]);
    let bit = lambda / square;
    let flags = Flags::new(bit, FLAGS4);
    let mut w = START;
    each!(BACK in 16, {
        const K: usize = 15 - BACK;
        const I: usize = ZIGZAG4[K] as usize;
        if K != 0 || !dc {
            d[I] = w.take(d[I] as f32 * per[((I >> 2) & 1) + (I & 1)], K as u32, flags);
        }
    });
    let (cost, end) = w.done(bit, square);
    each!(K in 16, {
        const I: usize = ZIGZAG4[K] as usize;
        d[I] = pick(K as u32 >= end, 0, d[I]);
    });
    cost
}

/// An 8x8 block's step: one over its size by [`CLASS8`], and its square.
#[inline(always)]
fn step8(qp: i32) -> ([f32; 6], f32) {
    let (q6, m) = split(qp as u32, 6);
    let m = &MF8[m as usize % 6];
    let unit = (1u32 << ((q6 + 16) & 31)) as f32;
    let per = [m[0], m[1], m[2], m[3], m[4], m[5]].map(|m| f32::from(m) / unit);
    let square = step_square(unit / f32::from(m[0]), NORM8[0] * NORM8[0]);
    (per, square)
}

/// What an 8x8 block costs, its coefficients quantised the same way.
#[inline(always)]
pub(super) fn weigh8(d: &[i32; 64], qp: i32, lambda: f32) -> Quantised {
    // SAFETY: nothing is kept.
    unsafe { quantise8(d, qp, lambda, core::ptr::null_mut()) }
}

/// [`quantise4`] for an 8x8 block, the levels to `to` unless nobody wants
/// them: 64 of them next to as many coefficients are more than a card's
/// thread has registers for.
///
/// # Safety
/// `to` is null, or has room for them.
#[inline(always)]
pub(super) unsafe fn quantise8(d: &[i32; 64], qp: i32, lambda: f32, to: *mut i16) -> Quantised {
    let (per, square) = step8(qp);
    let bit = lambda / square;
    let flags = Flags::new(bit, FLAGS8);
    let mut w = START;
    each!(BACK in 64, {
        const K: usize = 63 - BACK;
        const I: usize = ZIGZAG8[K] as usize;
        let per = per[const { CLASS8[((I >> 3) & 3) * 4 + (I & 3)] as usize }];
        let level = w.take(d[I] as f32 * per, K as u32, flags);
        if !to.is_null() {
            // SAFETY: the caller's.
            unsafe { *to.add(I) = clip(level, -32768, 32767) as i16 };
        }
    });
    let (cost, end) = w.done(bit, square);
    if !to.is_null() {
        each!(K in 64, {
            const I: usize = ZIGZAG8[K] as usize;
            if K as u32 >= end {
                // SAFETY: as above.
                unsafe { *to.add(I) = 0 };
            }
        });
    }
    cost
}

/// The scan positions of an 8x8 block's coefficients, a byte each, a word a
/// row; and the coefficients of the scan positions, a word for eight.
static SCAN8: [u64; 8] = {
    let mut rows = [0; 8];
    let mut k = 0;
    while k < 64 {
        let i = ZIGZAG8[k] as usize;
        rows[i / 8] |= (k as u64) << (8 * (i % 8));
        k += 1;
    }
    rows
};
static COEFS8: [u64; 8] = {
    let mut runs = [0; 8];
    let mut k = 0;
    while k < 64 {
        runs[k / 8] |= (ZIGZAG8[k] as u64) << (8 * (k % 8));
        k += 1;
    }
    runs
};

/// What [`forward8`] and [`quantise8`] do to the differences `row` gives, in
/// little code: the loops stay loops, and what is nothing for eight levels
/// at a time is passed over. For a thread that has nobody beside it to share
/// the work or the wait with, that is several times as fast.
///
/// # Safety
/// `to` has room for the levels.
#[inline(always)]
pub(super) unsafe fn code8_alone(
    mut row: impl FnMut(usize) -> [i32; 8],
    qp: i32,
    lambda: f32,
    to: *mut i16,
) -> Quantised {
    let (per, square) = step8(qp);
    let bit = lambda / square;
    let flags = Flags::new(bit, FLAGS8);
    let mut d = [0i32; 64];
    let mut i = 0;
    while i < 8 {
        let v = fdct8(row(i));
        each!(K in 8, { d[(K * 8 + i) & 63] = v[K] });
        i += 1;
    }
    // The coefficients in steps, by scan position. A row of `d` is a column.
    let mut steps = [0f32; 64];
    let mut i = 0;
    while i < 8 {
        let mut v = [0; 8];
        each!(K in 8, { v[K] = d[(i * 8 + K) & 63] });
        let v = fdct8(v);
        let per = by_row(&per, i);
        each!(K in 8, {
            let k = (SCAN8[K] >> (8 * i)) as usize & 63;
            steps[k] = v[K] as f32 * per[if K % 4 == 2 { 2 } else { K & 1 }];
        });
        i += 1;
    }
    let mut w = START;
    let mut levels = [0i32; 64];
    let mut run = 8;
    while run > 0 {
        run -= 1;
        let mut v = [0f32; 8];
        let mut most = 0f32;
        let mut sum = 0f32;
        each!(K in 8, {
            v[K] = steps[(run * 8 + K) & 63];
            let square = v[K] * v[K];
            most = pick(square > most, square, most);
            sum += square;
        });
        if w.end == 0 && most < 0.25 {
            w.rest += sum;
            continue;
        }
        each!(BACK in 8, {
            const K: usize = 7 - BACK;
            levels[(run * 8 + K) & 63] = w.take(v[K], (run * 8 + K) as u32, flags);
        });
    }
    let (cost, end) = w.done(bit, square);
    let mut run = 0;
    while run < 8 {
        let word = COEFS8[run];
        each!(K in 8, {
            let k = run * 8 + K;
            let level = pick((k as u32) < end, levels[k & 63], 0);
            // SAFETY: the caller's.
            unsafe { *to.add((word >> (8 * K)) as usize & 63) = clip(level, -32768, 32767) as i16 };
        });
        run += 1;
    }
    cost
}

/// Of the six classes of an 8x8 block's coefficients ([`CLASS8`]), those in
/// a row or column `i`: at multiples of four, at odd places, and at the
/// others.
#[inline(always)]
fn by_row<T: Copy>(of: &[T; 6], i: usize) -> [T; 3] {
    const fn class(row: usize, column: usize) -> usize {
        CLASS8[row * 4 + column] as usize
    }
    if i & 1 != 0 {
        const { assert!(class(1, 0) == class(0, 1)) };
        [of[class(1, 0)], of[class(1, 1)], of[class(1, 2)]]
    } else if i & 3 == 2 {
        [of[class(2, 0)], of[class(2, 1)], of[class(2, 2)]]
    } else {
        [of[class(0, 0)], of[class(0, 1)], of[class(0, 2)]]
    }
}

/// The level of a second-level (DC) coefficient: `shift` more than the
/// block's own quantiser, rounding down above `dead` thirds.
#[inline(always)]
pub(super) fn quantise_dc(v: i32, qp: i32, shift: u32, sixths: i64) -> i32 {
    let (q6, m) = split(qp as u32, 6);
    let bits = 15 + q6 + shift;
    let offset = ((1i64 << (bits & 63)) * sixths) / 12;
    let l =
        ((i64::from(abs(v)) * i64::from(MF4[m as usize % 6][0]) + offset) >> (bits & 63)) as i32;
    if v < 0 { -l } else { l }
}

/// The scale of a DC coefficient, flat matrices' 16 included.
#[inline(always)]
pub(super) fn dc_scale(qp: i32) -> (i32, u32) {
    let (q6, m) = split(qp as u32, 6);
    (i32::from(SCALE4[m as usize % 6][0]) * 16, q6)
}

/// The residual a 4x4 block's levels make, over them. `dc` replaces the
/// first coefficient, already scaled.
#[inline(always)]
pub(super) fn restore4(d: &mut [i32; 16], qp: i32, dc: Option<i32>, narrow: bool) {
    let (q6, m) = split(qp as u32, 6);
    let m = &SCALE4[m as usize % 6];
    let scale = [i32::from(m[0]), i32::from(m[1]), i32::from(m[2])];
    each!(I in 16, {
        d[I] = d[I]
            .wrapping_mul(scale[((I >> 2) & 1) + (I & 1)])
            .wrapping_shl(q6);
    });
    if let Some(dc) = dc {
        d[0] = dc;
    }
    each!(I in 4, {
        const R: usize = I * 4;
        let r = idct4([d[R], d[R + 1], d[R + 2], d[R + 3]], narrow);
        each!(K in 4, { d[R + K] = r[K] });
    });
    each!(I in 4, {
        let r = idct4([d[I], d[4 + I], d[8 + I], d[12 + I]], narrow);
        each!(K in 4, { d[K * 4 + I] = reg(r[K].wrapping_add(32), narrow) >> 6 });
    });
}

/// The same for an 8x8 block.
#[inline(always)]
pub(super) fn restore8(d: &mut [i32; 64], qp: i32, narrow: bool) {
    let (q6, m) = split(qp as u32, 6);
    let m = &SCALE8[m as usize % 6];
    let scale = [m[0], m[1], m[2], m[3], m[4], m[5]].map(|s| i32::from(s) * 16);
    each!(I in 64, {
        let s = scale[const { CLASS8[((I >> 3) & 3) * 4 + (I & 3)] as usize }];
        // `(level * LevelScale << qp / 6 + 32) >> 6` (8.5.13.1). A 4x4 block
        // shifts by four, which flat matrices' 16 undoes.
        d[I] = d[I].wrapping_mul(s).wrapping_shl(q6).wrapping_add(32) >> 6;
    });
    each!(I in 8, {
        let v = idct8(eight(d, I * 8, 1), narrow);
        each!(K in 8, { d[I * 8 + K] = v[K] });
    });
    each!(I in 8, {
        let v = idct8(eight(d, I, 8), narrow);
        each!(K in 8, { d[K * 8 + I] = reg(v[K].wrapping_add(32), narrow) >> 6 });
    });
}

/// A column of `d`.
#[inline(always)]
fn each_eighth(d: &[i32; 64], i: usize) -> [i32; 8] {
    let mut v = [0; 8];
    each!(K in 8, { v[K] = d[(K * 8 + i) & 63] });
    v
}

/// What [`restore8`] does, for a thread by itself, giving the rows to `row`.
#[inline(always)]
pub(super) unsafe fn restore8_alone(
    levels: *const i16,
    qp: i32,
    narrow: bool,
    mut row: impl FnMut(usize, [i32; 8]),
) {
    let (q6, m) = split(qp as u32, 6);
    let m = &SCALE8[m as usize % 6];
    let scale = [m[0], m[1], m[2], m[3], m[4], m[5]].map(|s| i32::from(s) * 16);
    let mut d = [0i32; 64];
    let mut i = 0;
    while i < 8 {
        let mut v = [0; 8];
        each!(K in 8, {
            // SAFETY: the caller's.
            v[K] = unsafe { i32::from(*levels.add(i * 8 + K)) };
        });
        let scale = by_row(&scale, i);
        each!(K in 8, {
            let c = scale[if K % 4 == 2 { 2 } else { K & 1 }];
            v[K] = v[K].wrapping_mul(c).wrapping_shl(q6).wrapping_add(32) >> 6;
        });
        let v = idct8(v, narrow);
        each!(K in 8, { d[(i * 8 + K) & 63] = v[K] });
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        let v = idct8(each_eighth(&d, i), narrow);
        each!(K in 8, { d[(K * 8 + i) & 63] = reg(v[K].wrapping_add(32), narrow) >> 6 });
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        let mut v = [0; 8];
        each!(K in 8, { v[K] = d[(i * 8 + K) & 63] });
        row(i, v);
        i += 1;
    }
}

/// The inverse of the 4x4 second-level transform (8.5.10) and its scaling.
#[inline(always)]
pub(super) fn restore_dc16(d: &mut [i32; 16], qp: i32) {
    let mut pass = 0;
    while pass < 2 {
        let (across, down) = if pass == 0 { (1, 4) } else { (4, 1) };
        let mut i = 0;
        while i < 4 {
            let r = i * down;
            let v = hadamard4([
                d[r & 15],
                d[(r + across) & 15],
                d[(r + 2 * across) & 15],
                d[(r + 3 * across) & 15],
            ]);
            d[r & 15] = v[0];
            d[(r + across) & 15] = v[1];
            d[(r + 2 * across) & 15] = v[2];
            d[(r + 3 * across) & 15] = v[3];
            i += 1;
        }
        pass += 1;
    }
    let (scale, q6) = dc_scale(qp);
    let mut i = 0;
    while i < 16 {
        d[i] = if q6 >= 6 {
            (d[i] * scale) << (q6 - 6)
        } else {
            (d[i] * scale + (1 << (5 - q6))) >> (6 - q6)
        };
        i += 1;
    }
}

/// One dimension of the 4-point Hadamard transform, its own inverse.
#[inline(always)]
pub(super) fn hadamard4(x: [i32; 4]) -> [i32; 4] {
    let (s0, s1, s2, s3) = (x[0] + x[3], x[1] + x[2], x[1] - x[2], x[0] - x[3]);
    [s0 + s1, s3 + s2, s0 - s1, s3 - s2]
}

/// The second-level transform of a chroma plane's `2 x rows` DC values, its
/// own inverse up to scale (8.5.11.1).
#[inline(always)]
fn hadamard_c(d: &mut [i32; 8], rows: usize) {
    let mut y = 0;
    while y < rows {
        let (a, b) = (d[(2 * y) & 7], d[(2 * y + 1) & 7]);
        d[(2 * y) & 7] = a + b;
        d[(2 * y + 1) & 7] = a - b;
        y += 1;
    }
    let mut x = 0;
    while x < 2 {
        if rows == 2 {
            let (a, b) = (d[x], d[2 + x]);
            d[x] = a + b;
            d[2 + x] = a - b;
        } else {
            let v = hadamard4([d[x], d[2 + x], d[4 + x], d[6 + x]]);
            d[x] = v[0];
            d[2 + x] = v[1];
            d[4 + x] = v[2];
            d[6 + x] = v[3];
        }
        x += 1;
    }
}

/// Source less reconstruction of the 4x4 samples at `o`.
#[inline(always)]
pub(super) unsafe fn difference4(p: &Enc, o: usize, stride: usize) -> [i32; 16] {
    let mut d = [0; 16];
    each!(Y in 4, {
        // SAFETY: the caller's; every plane starts at a multiple of 64.
        let (s, c) = unsafe {
            let k = o + Y * stride;
            (four_aligned(p.src.add(k)), four_aligned(p.cur.add(k)))
        };
        each!(X in 4, { d[Y * 4 + X] = s[X] - c[X] });
    });
    d
}

/// The same of 8x8.
#[inline(always)]
pub(super) unsafe fn difference8(p: &Enc, o: usize, stride: usize) -> [i32; 64] {
    let mut d = [0; 64];
    each!(Y in 8, {
        each!(H in 2, {
            // SAFETY: the caller's; every plane starts at a multiple of 64.
            let (s, c) = unsafe {
                let k = o + Y * stride + H * 4;
                (four_aligned(p.src.add(k)), four_aligned(p.cur.add(k)))
            };
            each!(X in 4, { d[Y * 8 + H * 4 + X] = s[X] - c[X] });
        });
    });
    d
}

/// Adds 4x4 residuals to the samples at `o`.
#[inline(always)]
pub(super) unsafe fn add4(p: &Enc, o: usize, stride: usize, d: &[i32; 16]) {
    each!(I in 16, {
        let k = o + (I / 4) * stride + I % 4;
        // SAFETY: the caller's.
        unsafe { *p.cur.add(k) = clip(i32::from(*p.cur.add(k)) + d[I], 0, p.max) as u16 };
    });
}

/// Adds 8x8 residuals.
#[inline(always)]
pub(super) unsafe fn add8(p: &Enc, o: usize, stride: usize, d: &[i32; 64]) {
    each!(I in 64, {
        let k = o + (I / 8) * stride + I % 8;
        // SAFETY: the caller's.
        unsafe { *p.cur.add(k) = clip(i32::from(*p.cur.add(k)) + d[I], 0, p.max) as u16 };
    });
}

/// Stores a 4x4 block's levels.
#[inline(always)]
pub(super) unsafe fn keep4(to: *mut i16, d: &[i32; 16]) {
    // SAFETY: the caller's.
    each!(I in 16, { unsafe { *to.add(I) = clip(d[I], -32768, 32767) as i16 } });
}

/// Reads a 4x4 block's levels.
#[inline(always)]
pub(super) unsafe fn fetch4(from: *const i16) -> [i32; 16] {
    let mut d = [0; 16];
    // SAFETY: the caller's.
    each!(I in 16, { d[I] = unsafe { i32::from(*from.add(I)) } });
    d
}

/// Reads an 8x8 block's.
#[inline(always)]
pub(super) unsafe fn fetch8(from: *const i16) -> [i32; 64] {
    let mut d = [0; 64];
    // SAFETY: the caller's.
    each!(I in 64, { d[I] = unsafe { i32::from(*from.add(I)) } });
    d
}

/// The quantiser of a macroblock's plane, depth included.
#[inline(always)]
pub(super) fn plane_qp(p: &Enc, qp: i32, plane: usize) -> i32 {
    let q = if plane == 0 {
        qp
    } else {
        i32::from(p.qpc[clip(qp, 0, 51) as usize % 52])
    };
    q + p.qp_bd
}

/// What a bit is worth at a macroblock's quantiser, in squared error.
#[inline(always)]
pub(super) fn lambda(p: &Enc, qp: i32) -> f32 {
    p.lambda[clip(qp, 0, 51) as usize % 52].ssd
}

/// The levels of an inter macroblock's luma (and of what is coded as luma),
/// with the transform size that comes cheaper. An item a macroblock.
///
/// # Safety
/// `p` describes live buffers, the prediction being in `cur`.
pub unsafe fn h264_enc_luma(p: &Enc, item: u32) {
    let (my, mx) = split(item, p.mbw);
    // SAFETY: this macroblock's, here and below.
    unsafe {
        let coded = p.coded.add(item as usize);
        if (*p.motion[2].add(item as usize)).dir[0] == 0 {
            return;
        }
        let qp = i32::from((*coded).qp);
        let lam = lambda(p, qp);
        let coef = p.coef.add((item * p.mb_coefs) as usize);
        let mut costs = [0f32; 2];
        let mut chosen = 0;
        // Once each way without keeping anything, then the better one.
        let mut pass = if p.t8x8 != 0 { 0 } else { 2 };
        while pass < 3 {
            let big = if pass < 2 { pass } else { chosen } == 1;
            let mut nz = 0u32;
            let mut cbp = 0u8;
            let (mut cost, mut zero) = (0f32, 0f32);
            let mut plane = 0;
            while plane < 3 && plane < p.luma_planes as usize {
                let qp = plane_qp(p, qp, plane);
                let base = p.mb_off(plane, mx, my);
                let stride = p.stride[plane] as usize;
                let (n, count) = if big { (8, 4) } else { (4, 16) };
                let mut b = 0;
                while b < count {
                    let (bx, by, slot, quarter) = if big {
                        (b & 1, b >> 1, b * 4, b)
                    } else {
                        let r = ORDER4[b & 15] as usize;
                        (r & 3, r >> 2, r, b >> 2)
                    };
                    let o = base + by * n * stride + bx * n;
                    let to = coef.add((plane * 16 + slot) * 16);
                    let q = if big {
                        let mut d = difference8(p, o, stride);
                        forward8(&mut d);
                        // The last pass's stay.
                        quantise8(&d, qp, lam, to)
                    } else {
                        let mut d = difference4(p, o, stride);
                        forward4(&mut d);
                        let q = quantise4(&mut d, false, qp, lam);
                        if pass == 2 {
                            keep4(to, &d);
                        }
                        q
                    };
                    cost += q.cost;
                    zero += q.zero;
                    if q.any {
                        cbp |= 1 << (quarter & 3);
                        if plane == 0 {
                            nz |= if big {
                                0x33 << (bx * 2 + by * 8)
                            } else {
                                1 << (slot & 15)
                            };
                        }
                    }
                    b += 1;
                }
                plane += 1;
            }
            if pass < 2 {
                costs[pass & 1] = cost;
                if pass == 1 && costs[1] < costs[0] {
                    chosen = 1;
                }
            } else {
                (*coded).nz = nz as u16;
                (*coded).cbp_luma = cbp;
                (*coded).t8x8 = u8::from(big && cbp != 0);
                (*p.gain.add(item as usize))[0] = cost - zero;
            }
            pass += 1;
        }
    }
}

/// The levels of one of a macroblock's subsampled chroma planes, against the
/// prediction in `cur`; what it asks of the coded block pattern, and what the
/// levels save. `rounding` is in twelfths of a step, for the DC levels.
#[inline(always)]
pub(super) unsafe fn chroma_levels(
    p: &Enc,
    mb: u32,
    c: usize,
    qp: i32,
    rounding: i64,
) -> (u8, f32) {
    let (my, mx) = split(mb, p.mbw);
    let lam = lambda(p, qp);
    let blocks = (p.chroma_w * p.chroma_h) as usize & 15;
    let plane = (c & 1) + 1;
    let qp = plane_qp(p, qp, plane);
    let base = p.mb_off(plane, mx, my);
    let stride = p.stride[plane] as usize;
    let mut cbp = 0;
    let mut gain = 0f32;
    let mut dc = [0i32; 8];
    // SAFETY: the caller's.
    unsafe {
        let coef = p
            .coef
            .add((mb * p.mb_coefs) as usize + 256 + (c & 1) * blocks * 16);
        let mut b = 0;
        while b < blocks {
            let mut d = difference4(p, base + (b >> 1) * 4 * stride + (b & 1) * 4, stride);
            forward4(&mut d);
            dc[b & 7] = d[0];
            let q = quantise4(&mut d, true, qp, lam);
            d[0] = 0;
            gain += q.cost - q.zero;
            if q.any {
                cbp = 2;
            }
            keep4(coef.add(b * 16), &d);
            b += 1;
        }
        hadamard_c(&mut dc, blocks / 2);
        // 4:2:2's have their own quantiser, three up (8.5.11.2).
        let dc_qp = if blocks == 8 { qp + 3 } else { qp };
        let mut b = 0;
        while b < blocks {
            let l = quantise_dc(dc[b & 7], dc_qp, 1, rounding);
            if l != 0 && cbp == 0 {
                cbp = 1;
            }
            *coef.add(b * 16) = clip(l, -32768, 32767) as i16;
            b += 1;
        }
    }
    (cbp, gain)
}

/// Puts one macroblock's subsampled chroma back together from its levels.
#[inline(always)]
pub(super) unsafe fn chroma_add(p: &Enc, mb: u32, c: usize, qp: i32, cbp: u8) {
    let (my, mx) = split(mb, p.mbw);
    let blocks = (p.chroma_w * p.chroma_h) as usize & 15;
    let plane = (c & 1) + 1;
    let qp = plane_qp(p, qp, plane);
    let base = p.mb_off(plane, mx, my);
    let stride = p.stride[plane] as usize;
    if cbp == 0 {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        let coef = p
            .coef
            .add((mb * p.mb_coefs) as usize + 256 + (c & 1) * blocks * 16);
        let mut dc = [0i32; 8];
        let mut b = 0;
        while b < blocks {
            dc[b & 7] = i32::from(*coef.add(b * 16));
            b += 1;
        }
        hadamard_c(&mut dc, blocks / 2);
        let (scale, q6) = dc_scale(if blocks == 8 { qp + 3 } else { qp });
        let shift = if blocks == 8 { 6 } else { 5 };
        let mut b = 0;
        while b < blocks {
            let mut d = fetch4(coef.add(b * 16));
            restore4(
                &mut d,
                qp,
                Some(((dc[b & 7] * scale) << q6) >> shift),
                p.narrow != 0,
            );
            add4(p, base + (b >> 1) * 4 * stride + (b & 1) * 4, stride, &d);
            b += 1;
        }
    }
}

/// The levels of an inter macroblock's subsampled chroma. An item a
/// macroblock.
///
/// # Safety
/// As [`h264_enc_luma`].
pub unsafe fn h264_enc_chroma(p: &Enc, item: u32) {
    // SAFETY: this macroblock's.
    unsafe {
        let coded = p.coded.add(item as usize);
        if (*p.motion[2].add(item as usize)).dir[0] == 0 {
            return;
        }
        let qp = i32::from((*coded).qp);
        let (a, gain_a) = chroma_levels(p, item, 0, qp, 3);
        let (b, gain_b) = chroma_levels(p, item, 1, qp, 3);
        (*coded).cbp_chroma = if a > b { a } else { b };
        (*p.gain.add(item as usize))[1] = gain_a + gain_b;
    }
}

/// What an inter macroblock's syntax will be: whether its motion is the one
/// skip or direct give, and whether what little its residual has is worth
/// saying when saying nothing is an option. An item a macroblock.
///
/// # Safety
/// As [`h264_enc_luma`], the levels being done.
pub unsafe fn h264_enc_settle(p: &Enc, item: u32) {
    let (my, mx) = split(item, p.mbw);
    // SAFETY: this macroblock's, and its neighbours' motion.
    unsafe {
        let coded = p.coded.add(item as usize);
        let m = *p.motion[2].add(item as usize);
        if m.dir[0] == 0 {
            return;
        }
        let grid = Grid::new(p, p.motion[2], mx, my);
        let still = if p.lists == 2 {
            super::motion::still(p, item)
        } else {
            0
        };
        (*coded).still = still;
        let (dir, mv) = if p.lists == 2 {
            grid.direct()
        } else {
            (1, [grid.skip(), [0; 2]])
        };
        let mut free = true;
        let mut q = 0;
        while q < 4 {
            let want = super::motion::direct_mv(mv, still, q);
            free &= m.dir[q] == dir && m.mv[q][0] == want[0] && m.mv[q][1] == want[1];
            q += 1;
        }
        let gain = *p.gain.add(item as usize);
        let worth = if free { 15.0 } else { 4.0 } * lambda(p, i32::from((*coded).qp));
        // A chroma DC counts for itself: its gain is not known here.
        if (*coded).cbp_chroma != 1 && gain[0] + gain[1] + worth > 0.0 {
            (*coded).cbp_luma = 0;
            (*coded).cbp_chroma = 0;
        }
        if (*coded).cbp_luma == 0 {
            (*coded).nz = 0;
            (*coded).t8x8 = 0;
        }
        (*coded).kind = if !free {
            K_INTER
        } else if (*coded).cbp_luma | (*coded).cbp_chroma == 0 {
            K_SKIP
        } else if p.lists == 2 {
            K_DIRECT
        } else {
            K_INTER
        };
    }
}

/// Adds an inter macroblock's residual to its prediction. Items are a
/// macroblock's quarters of each plane coded as luma, then, for all
/// macroblocks, their two subsampled chroma planes.
///
/// # Safety
/// As [`h264_enc_settle`], which is done.
pub unsafe fn h264_enc_add(p: &Enc, item: u32) {
    let quarters = p.mbs() * 4 * p.luma_planes;
    if item >= quarters {
        let i = item - quarters;
        // SAFETY: this macroblock's.
        unsafe {
            let c = p.coded.add(i as usize >> 1);
            if inter(p, i >> 1) {
                chroma_add(
                    p,
                    i >> 1,
                    i as usize & 1,
                    i32::from((*c).qp),
                    (*c).cbp_chroma,
                );
            }
        }
        return;
    }
    let (which, q) = (item >> 2, item as usize & 3);
    let (mb, plane) = split(which, p.luma_planes);
    let plane = plane as usize % 3;
    let (my, mx) = split(mb, p.mbw);
    // SAFETY: as above.
    unsafe {
        let c: *const Coded = p.coded.add(mb as usize);
        if !inter(p, mb) || (*c).cbp_luma >> q & 1 == 0 {
            return;
        }
        let qp = plane_qp(p, i32::from((*c).qp), plane);
        let coef = p.coef.add((mb * p.mb_coefs) as usize + plane * 256);
        let stride = p.stride[plane] as usize;
        let base = p.mb_off(plane, mx, my) + (q >> 1) * 8 * stride + (q & 1) * 8;
        if (*c).t8x8 != 0 {
            let mut d = fetch8(coef.add(q * 64));
            restore8(&mut d, qp, p.narrow != 0);
            add8(p, base, stride, &d);
            return;
        }
        let mut b = 0;
        while b < 4 {
            let (x, y) = ((q & 1) * 2 + (b & 1), (q >> 1) * 2 + (b >> 1));
            let mut d = fetch4(coef.add((y * 4 + x) * 16));
            restore4(&mut d, qp, None, p.narrow != 0);
            add4(p, base + (b >> 1) * 4 * stride + (b & 1) * 4, stride, &d);
            b += 1;
        }
    }
}

/// Whether a macroblock is predicted from other pictures.
#[inline(always)]
unsafe fn inter(p: &Enc, mb: u32) -> bool {
    // SAFETY: the caller's.
    unsafe { (*p.motion[2].add(mb as usize)).dir[0] != 0 }
}

/// Multipliers and scales, by quantiser and class, of both transforms.
#[cfg(test)]
pub fn quantiser_tables() -> [Vec<Vec<(u16, u8)>>; 2] {
    fn pairs<const N: usize>(mf: &[[u16; N]; 6], scale: &[[u8; N]; 6]) -> Vec<Vec<(u16, u8)>> {
        let zip =
            |(m, s): (&[u16; N], &[u8; N])| m.iter().copied().zip(s.iter().copied()).collect();
        mf.iter().zip(scale).map(zip).collect()
    }
    [pairs(&MF4, &SCALE4), pairs(&MF8, &SCALE8)]
}
