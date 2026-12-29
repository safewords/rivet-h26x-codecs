//! Residuals: the forward transforms, quantisation by estimated cost, and
//! back as a decoder goes, each cut into items that take a card's thread a
//! few microseconds: a column of coefficients, a group of 4x4 of them, a row
//! of samples.

use core::mem::MaybeUninit;

use super::super::hevc_dec::{DCT32, DST4, abs, clip3, clip16};
use super::cost::{GROUP_BITS, LAST_BITS, level_bits, log2_floor};
use super::{HevcEncGroup, HevcEncPicture};

/// `levelScale` (8.6.3).
static LEVEL_SCALE: [u8; 6] = [40, 45, 51, 57, 64, 72];
/// What divides by it: `2^20 / levelScale`, rounded.
static QUANT_SCALE: [u16; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// Where a transform block's parts are.
#[derive(Clone, Copy)]
pub(crate) struct Tu {
    /// What is to be coded, `n` x `n`.
    pub residual: *const i16,
    /// Its coefficients.
    pub work: *mut i16,
    /// Their levels; null where only the cost is wanted.
    pub levels: *mut i16,
    /// One per 4x4 coefficients, in raster order.
    pub groups: *mut HevcEncGroup,
    pub log2: u32,
    pub comp: u32,
    /// The 4x4 sine transform.
    pub dst: bool,
}

/// Basis function `k` of the transform of `1 << log2` points at sample `i`.
#[inline(always)]
unsafe fn basis(dst: bool, log2: u32, k: usize, i: usize) -> i32 {
    unsafe {
        if dst {
            i32::from(*DST4.as_ptr().cast::<i8>().add(k * 4 + i))
        } else {
            i32::from(
                *DCT32
                    .as_ptr()
                    .cast::<i8>()
                    .add(((k << (5 - log2)) << 5) + i),
            )
        }
    }
}

/// Coefficient `k` of the `1 << log2` values `at` gives: the sum before it
/// is shifted.
#[inline(always)]
unsafe fn project(dst: bool, log2: u32, k: usize, at: impl Fn(usize) -> i32) -> i32 {
    let n = 1usize << log2;
    let mut s = 0;
    let mut i = 0;
    unsafe {
        if dst {
            while i < 4 {
                s += basis(true, 2, k, i) * at(i);
                i += 1;
            }
        } else {
            // Even functions are symmetric and odd ones antisymmetric.
            while i < n / 2 {
                let (a, b) = (at(i), at(n - 1 - i));
                s += basis(false, log2, k, i) * if k & 1 == 0 { a + b } else { a - b };
                i += 1;
            }
        }
    }
    s
}

/// [`project`] of a row of a residual, read four samples at a time.
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "a row begins at a multiple of four samples"
)]
unsafe fn project_row(dst: bool, log2: u32, k: usize, row: *const i16) -> i32 {
    unsafe {
        let four = |i: usize| {
            let v = u64::from_le(*row.add(4 * i).cast::<u64>());
            let of = |i: u32| i32::from((v >> (16 * i)) as i16);
            [of(0), of(1), of(2), of(3)]
        };
        if dst || log2 == 2 {
            let v = four(0);
            return project(dst, 2, k, |i| v[i & 3]);
        }
        let n = 1usize << log2;
        let mut s = 0;
        let mut j = 0;
        while j < n / 8 {
            // One end and the other, which is the wrong way round.
            let (a, b) = (four(j), four(n / 4 - 1 - j));
            let of = |i: usize| {
                let (a, b) = (a[i], b[3 - i]);
                basis(false, log2, k, 4 * j + i) * if k & 1 == 0 { a + b } else { a - b }
            };
            s += of(0) + of(1) + of(2) + of(3);
            j += 1;
        }
        s
    }
}

/// Column `c` of the coefficients (the transpose of 8.6.4.2).
#[inline(always)]
pub(crate) unsafe fn forward_column(p: &HevcEncPicture, t: &Tu, c: usize) {
    let (log2, n) = (t.log2, 1usize << t.log2);
    unsafe {
        let depth = *p.pic.bit_depth.get_unchecked(t.comp as usize) as i32;
        let mut line = MaybeUninit::<[i32; 32]>::uninit();
        let line = line.as_mut_ptr().cast::<i32>();
        let shift = log2 as i32 + depth - 9;
        let round = (1 << shift) >> 1;
        let mut r = 0;
        while r < n {
            let s = project_row(t.dst, log2, c, t.residual.add(r * n));
            *line.add(r) = i32::from(clip16((s + round) >> shift));
            r += 1;
        }
        let shift = log2 as i32 + 6;
        let round = 1 << (shift - 1);
        let mut k = 0;
        while k < n {
            let s = project(t.dst, log2, k, |i| *line.add(i));
            *t.work.add(k * n + c) = clip16((s + round) >> shift);
            k += 1;
        }
    }
}

/// The orders the 16 coefficients of a group are coded in (6.5.3 to 6.5.5),
/// as raster positions of four bits, the first lowest: diagonal, horizontal,
/// vertical.
pub(crate) static SCANS: [u64; 3] = [
    0xfbe7_ad36_9c25_8140,
    0xfedc_ba98_7654_3210,
    0xfb73_ea62_d951_c840,
];

/// Which of [`SCANS`] a block goes by (7.4.9.11), for 4:2:0.
#[inline(always)]
pub(crate) fn scan_of(comp: usize, log2: u32, mode: u8) -> u32 {
    if log2 > if comp == 0 { 3 } else { 2 } {
        0
    } else if (6..=14).contains(&mode) {
        2
    } else {
        u32::from((22..=30).contains(&mode))
    }
}

/// Sign data hiding (7.3.8.11): where the first and the last coefficient of
/// a group are far enough apart, the first one's sign is not coded, but the
/// parity of the levels' sum. Makes the parity right by the cheapest change
/// of one level by one, `cost(a, l)` being what coefficient `a` costs coded
/// as `l`, and gives what that adds to the group's cost.
#[inline(always)]
unsafe fn hide_sign(
    work: impl Fn(usize) -> i32,
    levels: *mut i32,
    scan: u32,
    cost: impl Fn(i32, i32) -> f32,
    bit: f32,
) -> f32 {
    unsafe {
        let order = *SCANS.as_ptr().add(scan as usize);
        let at = |i: usize| (order >> (4 * i)) as usize & 15;
        let (mut first, mut last, mut sum) = (16, 0, 0);
        let mut i = 0;
        while i < 16 {
            let l = *levels.add(at(i));
            if l != 0 {
                first = if first == 16 { i } else { first };
                last = i;
                sum += l;
            }
            i += 1;
        }
        if last < first + 4 {
            return 0.0;
        }
        if (sum & 1 != 0) == (*levels.add(at(first)) < 0) {
            return -bit;
        }
        let mut best = (f32::MAX, 0, 0);
        let mut i = first;
        while i <= last {
            let r = at(i);
            let l = abs(*levels.add(r));
            let a = abs(work(r));
            let now = cost(a, l);
            // The two ends stay, or the sign hidden would be another.
            if l > 1 || l == 1 && i != first && i != last {
                let c = cost(a, l - 1) - now;
                if c < best.0 {
                    best = (c, r, l - 1);
                }
            }
            if l < i32::from(i16::MAX) {
                let c = cost(a, l + 1) - now;
                if c < best.0 {
                    best = (c, r, l + 1);
                }
            }
            i += 1;
        }
        let r = best.1;
        *levels.add(r) = if work(r) < 0 { -best.2 } else { best.2 };
        best.0 - bit
    }
}

/// Quantises group `g` of a block's coefficients: its levels, all zero where
/// that is cheaper, and its record.
#[inline(always)]
pub(crate) unsafe fn quantise_group(p: &HevcEncPicture, t: &Tu, g: usize, scan: u32) {
    let (log2, n) = (t.log2, 1usize << t.log2);
    let comp = t.comp as usize;
    unsafe {
        let depth = *p.pic.bit_depth.get_unchecked(comp) as i32;
        let (gx, gy) = ((g & (n / 4 - 1)) * 4, (g >> (log2 - 2)) * 4);
        let work = t.work.add(gy * n + gx);
        let work = |i: usize| i32::from(*work.add((i >> 2) * n + (i & 3)));

        let qp = *p.qp.get_unchecked(comp);
        let scale = i32::from(*QUANT_SCALE.as_ptr().add((qp % 6) as usize));
        let back = (i32::from(*LEVEL_SCALE.as_ptr().add((qp % 6) as usize)) * 16) << (qp / 6);
        let bits = (29 + (qp / 6) as i32 - depth - log2 as i32) as u32;
        let back_shift = (depth + log2 as i32 - 5) as u32;
        let scaled = |l: i32| (l * back + (1 << (back_shift - 1))) >> back_shift;
        let lambda = if comp == 0 { p.lambda } else { p.lambda_chroma };
        let lambda = lambda * gain(depth, log2);
        let cost = |a: i32, l: i32| {
            let e = (a - scaled(l)) as f32;
            e * e + lambda * level_bits(l, log2)
        };
        let zero = lambda * level_bits(0, log2);

        let (mut with, mut without) = (lambda * GROUP_BITS[1], 0.0);
        let mut chosen = MaybeUninit::<[i32; 16]>::uninit();
        let chosen = chosen.as_mut_ptr().cast::<i32>();
        let mut some = false;
        let mut i = 0;
        while i < 16 {
            let c = work(i);
            let a = abs(c);
            let nothing = a as f32 * a as f32;
            without += nothing;
            let mut level = 0;
            let mut least = nothing + zero;
            // The two levels around, or none at all.
            let up = (a * scale + ((1 << bits) >> 1)) >> bits;
            let mut l = up;
            while l > 0 && l + 2 > up {
                let c = cost(a, l);
                if c < least {
                    least = c;
                    level = l;
                }
                l -= 1;
            }
            with += least;
            if level != 0 {
                some = true;
            }
            *chosen.add(i) = if c < 0 { -level } else { level };
            i += 1;
        }
        if some {
            with += hide_sign(work, chosen, scan, cost, lambda);
        }
        let left = without;
        without += lambda * GROUP_BITS[0];
        let keep = some && with < without;
        let (mut far_x, mut far_y) = (0, 0);
        let mut i = 0;
        while i < 16 {
            let l = if keep { *chosen.add(i) } else { 0 };
            if l != 0 {
                let x = (gx + (i & 3)) as u32;
                far_x = if x > far_x { x } else { far_x };
                far_y = (gy + (i >> 2)) as u32;
            }
            if !t.levels.is_null() {
                *t.levels.add((gy + (i >> 2)) * n + gx + (i & 3)) = l as i16;
            }
            i += 1;
        }
        *t.groups.add(g) = HevcEncGroup {
            cost: if keep { with } else { without },
            left,
            far: if keep {
                1 << 16 | far_y << 8 | far_x
            } else {
                0
            },
        };
    }
}

/// Writes four samples of a residual, those at `src` less `v`, in one piece:
/// `to` is that of a column that is a multiple of 4.
#[inline(always)]
pub(crate) unsafe fn put_less(to: *mut i16, src: *const u16, v: [i32; 4]) {
    unsafe {
        let of = |i: usize| i32::from(*src.add(i)) - v[i];
        put_four(to.cast(), [of(0), of(1), of(2), of(3)]);
    }
}

/// Writes four samples in one piece, to a column that is a multiple of 4.
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "the column is a multiple of four"
)]
pub(crate) unsafe fn put_four(to: *mut u16, v: [i32; 4]) {
    let of = |i: usize| u64::from(v[i] as u16) << (16 * i);
    unsafe { *to.cast::<u64>() = (of(0) | of(1) | of(2) | of(3)).to_le() }
}

/// How many squared samples a squared coefficient is (a power of 4).
#[inline(always)]
fn gain(depth: i32, log2: u32) -> f32 {
    (1u32 << (2 * (15 - depth - log2 as i32)) as u32) as f32
}

/// What became of a residual.
#[derive(Clone, Copy)]
pub(crate) struct Coded {
    /// Squared error plus bits, of the better of coding it and leaving it.
    pub cost: f32,
    /// Whether there are coefficients.
    #[allow(
        clippy::struct_field_names,
        reason = "it says whether there are coefficients, as `cbf` does"
    )]
    pub coded: bool,
    /// The columns that hold any.
    pub cols: u32,
    /// The rows that do.
    pub rows: u32,
}

impl Coded {
    pub const NOTHING: Coded = Coded {
        cost: 0.0,
        coded: false,
        cols: 1,
        rows: 1,
    };
}

/// Puts a block's groups together.
#[inline(always)]
pub(crate) unsafe fn settle(p: &HevcEncPicture, t: &Tu) -> Coded {
    unsafe {
        let depth = *p.pic.bit_depth.get_unchecked(t.comp as usize) as i32;
        let gain = gain(depth, t.log2);
        let lambda = if t.comp == 0 {
            p.lambda
        } else {
            p.lambda_chroma
        };
        let (mut cost, mut left) = (0.0, 0.0);
        let (mut any, mut last_x, mut last_y) = (false, 0, 0);
        let mut g = 0;
        while g < 1 << (2 * (t.log2 - 2)) {
            let q = &*t.groups.add(g);
            cost += q.cost;
            left += q.left;
            let far = q.far;
            if far != 0 {
                any = true;
                let (x, y) = (far & 0xff, far >> 8 & 0xff);
                last_x = if x > last_x { x } else { last_x };
                last_y = if y > last_y { y } else { last_y };
            }
            g += 1;
        }
        // The position of the last one.
        cost +=
            lambda * gain * LAST_BITS * (log2_floor(last_x + 1) + log2_floor(last_y + 1)) as f32;
        left /= gain;
        cost /= gain;
        let coded = any && left > cost;
        Coded {
            cost: if coded { cost } else { left },
            coded,
            cols: last_x + 1,
            rows: last_y + 1,
        }
    }
}

/// Adds the samples `xs` of row `y` of the residual a coded block's levels
/// make (8.6.2 to 8.6.4) to that row of the picture, `to`, which holds the
/// prediction.
#[inline(always)]
pub(crate) unsafe fn add_row(
    p: &HevcEncPicture,
    t: &Tu,
    c: &Coded,
    y: usize,
    xs: core::ops::Range<usize>,
    to: *mut u16,
) {
    let (log2, n) = (t.log2, 1usize << t.log2);
    unsafe {
        let comp = t.comp as usize;
        let depth = *p.pic.bit_depth.get_unchecked(comp) as i32;
        let qp = *p.qp.get_unchecked(comp);
        let back = (i32::from(*LEVEL_SCALE.as_ptr().add((qp % 6) as usize)) * 16) << (qp / 6);
        let back_shift = (depth + log2 as i32 - 5) as u32;
        let round = 1 << (back_shift - 1);
        let (cols, rows) = (c.cols as usize, c.rows as usize);
        let mut line = MaybeUninit::<[i32; 32]>::uninit();
        let line = line.as_mut_ptr().cast::<i32>();
        let mut x = 0;
        while x < cols {
            let mut s = 0;
            let mut k = 0;
            while k < rows {
                let l = i32::from(*t.levels.add(k * n + x));
                if l != 0 {
                    s += basis(t.dst, log2, k, y)
                        * i32::from(clip16((l * back + round) >> back_shift));
                }
                k += 1;
            }
            *line.add(x) = i32::from(clip16((s + 64) >> 7));
            x += 1;
        }
        let shift = 20 - depth;
        let round = 1 << (shift - 1);
        let max = (1 << depth) - 1;
        let mut x = xs.start;
        while x < xs.end {
            let mut s = 0;
            let mut k = 0;
            while k < cols {
                s += basis(t.dst, log2, k, x) * *line.add(k);
                k += 1;
            }
            let at = to.add(x);
            *at = clip3(
                0,
                max,
                i32::from(*at) + i32::from(clip16((s + round) >> shift)),
            ) as u16;
            x += 1;
        }
    }
}
