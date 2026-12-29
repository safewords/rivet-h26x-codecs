//! Motion search, coarse to fine, and what each macroblock is predicted
//! from.
//!
//! The search runs on the sources' smaller copies first, which follow the
//! motion and not the coding noise, then on the reconstruction. The vector
//! predictors its costs assume are estimates from the coarser field.
//! `h264_enc_decide` is where the real ones come in: it picks each macroblock's
//! motion given its neighbours', twice over, so that what the syntax
//! gives for free (the skip and direct vectors) is priced as it will be.

use super::h264_dec::{Mc, NO_REF, abs, at, clip, split};
use super::residual::{each, forward4, forward8, lambda, quantise4, weigh8};
use super::source::{eight, half_size, lanes, low_level, words};
use super::{Best, Enc, Motion, Mv, RECTS, SUB_PAD, Weighed, median, mv_bits};

/// How far the first search goes either way, in samples at 1/8 size.
const COARSE: i32 = 12;

/// Where a macroblock's vector of one level is in [`Enc::hints`].
#[inline(always)]
fn hint(p: &Enc, list: u32, level: u32, mb: u32) -> usize {
    ((list * 3 + level) * p.mbs() + mb) as usize
}

/// The sum of absolute differences of 8x8 samples at `a + (ax, ay)` and at
/// `b + (bx, by)`, clamped to planes of `size`.
#[inline(always)]
unsafe fn sad(
    a: *const u16,
    (ax, ay): (i32, i32),
    b: *const u16,
    (bx, by): (i32, i32),
    (sw, sh): (i32, i32),
) -> u32 {
    let inside = |x: i32, y: i32| x >= 0 && y >= 0 && x + 8 <= sw && y + 8 <= sh;
    let mut s = 0;
    // SAFETY: inside the planes, or clamped to them.
    unsafe {
        if inside(ax, ay) && inside(bx, by) {
            let a = a.offset(ay as isize * sw as isize + ax as isize);
            let b = b.offset(by as isize * sw as isize + bx as isize);
            let mut y = 0;
            while y < 8 {
                let a = eight(a.offset(y * sw as isize));
                let b = eight(b.offset(y * sw as isize));
                each!(X in 8, { s += abs(a[X] - b[X]) as u32 });
                y += 1;
            }
            return s;
        }
        let mut y = 0;
        while y < 8 {
            let ra = a.offset(clip(ay + y, 0, sh - 1) as isize * sw as isize);
            let rb = b.offset(clip(by + y, 0, sh - 1) as isize * sw as isize);
            each!(X in 8, {
                let x = X as i32;
                s += abs(at(ra, clip(ax + x, 0, sw - 1) as isize)
                    - at(rb, clip(bx + x, 0, sw - 1) as isize)) as u32;
            });
            y += 1;
        }
    }
    s
}

/// `4 * N` samples from `(x, y)` on of a plane of `size`, clamped to it, by
/// fours.
#[inline(always)]
unsafe fn row<const N: usize>(p: *const u16, (x, y): (i32, i32), (sw, sh): (i32, i32)) -> [u64; N] {
    let mut v = [0; N];
    // SAFETY: inside the plane, or clamped to it.
    unsafe {
        let p = p.offset(clip(y, 0, sh - 1) as isize * sw as isize);
        if x >= 0 && x + 4 * N as i32 <= sw {
            words(p.offset(x as isize), &mut v);
        } else {
            let mut i = 0;
            while i < N {
                each!(J in 4, {
                    let s = at(p, clip(x + (4 * i + J) as i32, 0, sw - 1) as isize);
                    v[i] |= (s as u64) << (16 * J);
                });
                i += 1;
            }
        }
    }
    v
}

/// `sum` with the absolute differences of a row of 8 samples and of the
/// eights of `r` from its first sample on, its second and so on.
#[inline(always)]
fn slide<const N: usize>(a: [u64; 2], r: [i32; 32], sum: &mut [u32; N]) {
    let (a, b) = (lanes(a[0]), lanes(a[1]));
    let a = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
    each!(I in 25, {
        if I < N {
            each!(X in 8, { sum[I] += abs(a[X] - r[I + X]) as u32 });
        }
    });
}

/// The samples of `N` words, in front of nothing.
#[inline(always)]
fn samples<const N: usize>(v: &[u64; N]) -> [i32; 32] {
    let mut s = [0; 32];
    each!(I in 8, {
        if I < N {
            let l = lanes(v[I]);
            each!(J in 4, { s[4 * I + J] = l[J] });
        }
    });
    s
}

/// The sums of absolute differences of the 8x8 samples of `a` at `(ax, ay)`
/// and of those of `b` around `(bx, by)`: up to two rows and columns away,
/// row by row.
#[inline(always)]
unsafe fn sads(
    a: *const u16,
    (ax, ay): (i32, i32),
    b: *const u16,
    (bx, by): (i32, i32),
    size: (i32, i32),
) -> [[u32; 5]; 5] {
    let mut sum = [[0; 5]; 5];
    // SAFETY: `row` clamps.
    unsafe {
        // The rows of `b` a row of `a` meets, each read once.
        let mut near = [[0u64; 3]; 5];
        each!(I in 4, { near[I + 1] = row::<3>(b, (bx - 2, by - 2 + I as i32), size) });
        let mut y = 0;
        while y < 8 {
            each!(I in 4, { near[I] = near[I + 1] });
            near[4] = row::<3>(b, (bx - 2, by + 2 + y), size);
            let a = row::<2>(a, (ax, ay + y), size);
            each!(I in 5, { slide(a, samples(&near[I]), &mut sum[I]) });
            y += 1;
        }
    }
    sum
}

/// The largest whole vector component a search may give, in samples:
/// horizontally the syntax's, vertically the level's.
#[inline(always)]
fn hold(p: &Enc, v: [i32; 2], (x, y): (i32, i32)) -> [i32; 2] {
    let (w, h) = p.luma_size();
    let my = (p.mv_y >> 2) - 1;
    [
        // Past the edge there is only the edge, repeated.
        clip(clip(v[0], -24 - x, w + 8 - x), -2040, 2040),
        clip(clip(v[1], -24 - y, h + 8 - y), -my, my),
    ]
}

/// How many vectors the first search has either way.
pub const SIDE: u32 = 2 * COARSE as u32 + 1;

/// The first search: everything within [`COARSE`] at 1/8 size, for 2x2
/// macroblocks at once by an 8x8 window around them. An item tries the
/// vectors of one vertical component: `(list * blocks + block) * SIDE + row`.
///
/// # Safety
/// `p` describes live buffers, and `item` is inside the picture.
pub unsafe fn h264_enc_coarse(p: &Enc, item: u32) {
    let (bw, bh) = (p.mbw.div_ceil(2), p.mbh.div_ceil(2));
    let (which, down) = split(item, SIDE);
    let (list, block) = split(which, bw * bh);
    let (by, bx) = split(block, bw);
    let (start, w, h) = low_level(p, 2);
    // SAFETY: inside the `low` buffers.
    let (a, b) = unsafe {
        (
            p.low.add(start).cast_const(),
            p.low_ref[(list & 1) as usize].add(start),
        )
    };
    let at = (bx as i32 * 4 - 2, by as i32 * 4 - 2);
    let dy = down as i32 - COARSE;
    let mut best = Best {
        mv: [0; 2],
        cost: u32::MAX,
    };
    let mut sum = [0; SIDE as usize];
    let mut y = 0;
    while y < 8 {
        // SAFETY: `row` clamps.
        let (a, b) = unsafe {
            (
                row::<2>(a, (at.0, at.1 + y), (w, h)),
                row::<8>(b, (at.0 - COARSE, at.1 + dy + y), (w, h)),
            )
        };
        slide(a, samples(&b), &mut sum);
        y += 1;
    }
    let mut i = 0;
    while i < SIDE as usize {
        let dx = i as i32 - COARSE;
        // A sample here is 64; long vectors have to earn their bits.
        let cost = sum[i] * 16 + p.rate(p.qp, mv_bits([32 * dx as i16, 32 * dy as i16], [0, 0]));
        if cost < best.cost || (cost == best.cost && dx == 0 && dy == 0) {
            best = Best {
                mv: [dx as i16, dy as i16],
                cost,
            };
        }
        i += 1;
    }
    // SAFETY: this item's.
    unsafe { *p.rows_best.add(item as usize) = best };
}

/// The best of [`h264_enc_coarse`]'s rows. Item `list * blocks + block`.
///
/// # Safety
/// As [`h264_enc_coarse`], which is done.
pub unsafe fn h264_enc_coarsest(p: &Enc, item: u32) {
    let (bw, bh) = (p.mbw.div_ceil(2), p.mbh.div_ceil(2));
    let (list, block) = split(item, bw * bh);
    let (by, bx) = split(block, bw);
    // SAFETY: this block's rows, and its place in the field.
    unsafe {
        let rows: *const Best = p.rows_best.add((item * SIDE) as usize);
        // Standing still wins a tie.
        let mut best = *rows.add(COARSE as usize);
        let mut i = 0;
        while i < SIDE as usize {
            let row = *rows.add(i);
            let still = best.mv[0] == 0 && best.mv[1] == 0;
            if row.cost < best.cost || (row.cost == best.cost && !still && row.mv[1] < best.mv[1]) {
                best = row;
            }
            i += 1;
        }
        *p.hints.add(hint(p, list, 0, by * 2 * p.mbw + bx * 2)) = best.mv;
    }
}

/// The next two: around the vectors of the level before, at 1/4 size (an
/// 8x8 window around the macroblock) and 1/2 size (the macroblock). Item
/// `(2 * list + stage) * macroblocks + macroblock`.
///
/// # Safety
/// As [`h264_enc_coarse`], the stage before being done.
pub unsafe fn h264_enc_refine(p: &Enc, item: u32) {
    let (which, mb) = split(item, p.mbs());
    let (list, stage) = (which >> 1, which & 1);
    let (my, mx) = split(mb, p.mbw);
    let (start, w, h) = low_level(p, 1 - stage);
    // SAFETY: inside the `low` buffers.
    let (a, b) = unsafe {
        (
            p.low.add(start).cast_const(),
            p.low_ref[(list & 1) as usize].add(start),
        )
    };
    let at = if stage == 0 {
        (mx as i32 * 4 - 2, my as i32 * 4 - 2)
    } else {
        (mx as i32 * 8, my as i32 * 8)
    };
    let scale = if stage == 0 { 16 } else { 8 };
    let weigh = |s: u32, v: [i32; 2]| {
        let q = [(v[0] * scale) as i16, (v[1] * scale) as i16];
        s * if stage == 0 { 8 } else { 6 } + p.rate(p.qp, mv_bits(q, [0, 0]))
    };
    // SAFETY: as above.
    let cost = |v: [i32; 2]| unsafe { weigh(sad(a, at, b, (at.0 + v[0], at.1 + v[1]), (w, h)), v) };
    let mut centre = [0, 0];
    let mut best = cost(centre);
    let mut i = 0;
    while i < 5 {
        let from = if stage == 0 {
            // The 2x2 blocks around, the nearer ones.
            if i == 4 {
                break;
            }
            let side = |m: u32, n: u32, other: u32| {
                let b = (m >> 1) as i32;
                let near = b + if m & 1 == 0 { -1 } else { 1 };
                let last = n.div_ceil(2) as i32 - 1;
                clip(if other != 0 { near } else { b }, 0, last) as u32 * 2
            };
            side(my, p.mbh, i >> 1) * p.mbw + side(mx, p.mbw, i & 1)
        } else {
            let (dx, dy) = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)][i as usize % 5];
            let nx = clip(mx as i32 + dx, 0, p.mbw as i32 - 1) as u32;
            let ny = clip(my as i32 + dy, 0, p.mbh as i32 - 1) as u32;
            ny * p.mbw + nx
        };
        // SAFETY: inside the field.
        let v = unsafe { *p.hints.add(hint(p, list, stage, from)) };
        let v = [i32::from(v[0]) * 2, i32::from(v[1]) * 2];
        let c = cost(v);
        if c < best {
            best = c;
            centre = v;
        }
        i += 1;
    }
    let mut mv = centre;
    // SAFETY: as above.
    let around = unsafe { sads(a, at, b, (at.0 + centre[0], at.1 + centre[1]), (w, h)) };
    let mut i = 0;
    while i < 25 {
        let v = [centre[0] + i % 5 - 2, centre[1] + i / 5 - 2];
        let c = weigh(around[i as usize / 5][i as usize % 5], v);
        if c < best {
            best = c;
            mv = v;
        }
        i += 1;
    }
    // SAFETY: inside the field.
    unsafe { *p.hints.add(hint(p, list, stage + 1, mb)) = [mv[0] as i16, mv[1] as i16] };
}

/// What the vector predictor will be about: the median of the neighbours'
/// half-size vectors.
#[inline(always)]
unsafe fn about(p: &Enc, list: u32, mx: u32, my: u32) -> Mv {
    let mb = my * p.mbw + mx;
    // SAFETY: neighbours inside the picture.
    let get = |ok: bool, mb: u32| unsafe {
        if ok {
            *p.hints.add(hint(p, list, 2, mb))
        } else {
            [0, 0]
        }
    };
    let a = get(mx > 0, mb.wrapping_sub(1));
    if my == 0 {
        return [a[0] * 8, a[1] * 8];
    }
    let b = get(true, mb.wrapping_sub(p.mbw));
    let last = mx + 1 == p.mbw;
    let c = get(
        !last || mx > 0,
        mb.wrapping_sub(p.mbw)
            .wrapping_add(if last { u32::MAX } else { 1 }),
    );
    [
        median(i32::from(a[0]), i32::from(b[0]), i32::from(c[0])) as i16 * 8,
        median(i32::from(a[1]), i32::from(b[1]), i32::from(c[1])) as i16 * 8,
    ]
}

/// The best whole vector of each of a macroblock's [`RECTS`], against the
/// reconstruction. Item `list * macroblocks + macroblock`.
///
/// # Safety
/// As [`h264_enc_coarse`], the half-size field being done.
pub unsafe fn h264_enc_full(p: &Enc, item: u32) {
    let (list, mb) = split(item, p.mbs());
    let (my, mx) = split(mb, p.mbw);
    let (px, py) = (mx as i32 * 16, my as i32 * 16);
    let size = p.luma_size();
    let reference = p.cur_ref[(list & 1) as usize];
    // SAFETY: inside the field.
    let pred = unsafe { about(p, list, mx, my) };
    let mut cost = [u32::MAX; 9];
    let mut mv = [[0i16; 2]; 9];
    let quarter = |q: i32| (px + (q & 1) * 8, py + (q >> 1) * 8);
    // Weighs one vector for all nine, by the quarters' differences.
    let mut take = |v: [i32; 2], s: [u32; 4]| {
        let v = [v[0] as i16, v[1] as i16];
        let bits = p.rate(p.qp, mv_bits([v[0] * 4, v[1] * 4], pred));
        let all = [
            s[0] + s[1] + s[2] + s[3],
            s[0] + s[1],
            s[2] + s[3],
            s[0] + s[2],
            s[1] + s[3],
            s[0],
            s[1],
            s[2],
            s[3],
        ];
        each!(R in 9, {
            let c = all[R] * 4 + bits;
            if c < cost[R] {
                cost[R] = c;
                mv[R] = v;
            }
        });
        mv
    };
    let mut found = [[0i16; 2]; 9];
    let mut tried = [[0i32; 2]; 8];
    let mut i = 0;
    while i < 7 {
        let v = if i == 0 {
            [0, 0]
        } else {
            let (dx, dy) = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (1, -1)][(i - 1) % 6];
            let nx = clip(mx as i32 + dx, 0, p.mbw as i32 - 1) as u32;
            let ny = clip(my as i32 + dy, 0, p.mbh as i32 - 1) as u32;
            // SAFETY: inside the field.
            let v = unsafe { *p.hints.add(hint(p, list, 2, ny * p.mbw + nx)) };
            [i32::from(v[0]) * 2, i32::from(v[1]) * 2]
        };
        let v = hold(p, v, (px, py));
        // Neighbours often agree.
        let mut new = true;
        each!(K in 7, {
            if K < i && tried[K][0] == v[0] && tried[K][1] == v[1] {
                new = false;
            }
        });
        tried[i & 7] = v;
        if new {
            let mut s = [0u32; 4];
            each!(Q in 4, {
                let (x, y) = quarter(Q as i32);
                // SAFETY: `sad` clamps.
                s[Q] = unsafe { sad(p.src, (x, y), reference, (x + v[0], y + v[1]), size) };
            });
            found = take(v, s);
        }
        i += 1;
    }
    // Around the best of the macroblock's, and around the quarters' own.
    let centre = found[0];
    let mut from = 0;
    while from < 5 {
        let c = if from == 0 {
            centre
        } else {
            found[(4 + from) % 9]
        };
        if from == 0 || c[0] != centre[0] || c[1] != centre[1] {
            let c = [i32::from(c[0]), i32::from(c[1])];
            let mut around = [[[0u32; 5]; 5]; 4];
            each!(Q in 4, {
                let (x, y) = quarter(Q as i32);
                // SAFETY: `sads` clamps.
                around[Q] = unsafe { sads(p.src, (x, y), reference, (x + c[0], y + c[1]), size) };
            });
            let mut i = 0;
            while i < 25 {
                let v = [c[0] + i % 5 - 2, c[1] + i / 5 - 2];
                let held = hold(p, v, (px, py));
                if i != 12 && held[0] == v[0] && held[1] == v[1] {
                    let mut s = [0; 4];
                    each!(Q in 4, { s[Q] = around[Q][i as usize / 5 % 5][i as usize % 5] });
                    found = take(v, s);
                }
                i += 1;
            }
        }
        from += 1;
    }
    let mut r = 0;
    while r < 9 {
        // SAFETY: this item's nine.
        unsafe {
            let o = p.best.add((item * 9) as usize + r);
            (*o).mv = [mv[r][0] * 4, mv[r][1] * 4];
            (*o).cost = cost[r];
        }
        r += 1;
    }
}

/// Which planes a fraction averages, by `4 * fy + fx`: in each half byte,
/// bits 0-1 the plane (whole, right, down, both), bit 2 one sample further
/// right, bit 3 one further down.
static TAPS: [u8; 16] = [
    0x00, 0x10, 0x11, 0x41, // whole rows
    0x20, 0x21, 0x31, 0x61, // a quarter down
    0x22, 0x32, 0x33, 0x36, // half
    0x82, 0x29, 0x39, 0x69, // three quarters
];

/// An 8x8 block's samples, by fours.
type Block8 = [[u64; 2]; 8];

/// The mean of two blocks, rounded up, four samples at a time: they have 14
/// bits at most.
#[inline(always)]
fn mean(a: &Block8, b: &Block8) -> Block8 {
    const ONES: u64 = 0x0001_0001_0001_0001;
    let mut m = [[0; 2]; 8];
    each!(Y in 8, {
        each!(X in 2, { m[Y][X] = ((a[Y][X] + b[Y][X] + ONES) >> 1) & (0x7fff * ONES) });
    });
    m
}

/// 8x8 samples from `(x, y)` on of a plane of `size`, clamped to it.
#[inline(always)]
unsafe fn eight_by_eight(from: *const u16, (x, y): (i32, i32), size: (i32, i32)) -> Block8 {
    let mut s = [[0; 2]; 8];
    // SAFETY: the caller's.
    each!(Y in 8, { s[Y] = unsafe { row::<2>(from, (x, y + Y as i32), size) } });
    s
}

/// The prediction of the 8x8 block at `(x, y)` moved by `mv`, from a
/// reference's four planes.
#[inline(always)]
unsafe fn tapped(p: &Enc, list: usize, (x, y): (i32, i32), mv: Mv) -> Block8 {
    let (stride, height) = half_size(p);
    let plane = (stride * height) as usize;
    let size = (stride as i32, height as i32);
    let t = i32::from(TAPS[(mv[1] as usize & 3) * 4 + (mv[0] as usize & 3)]);
    let (x, y) = (
        x + (i32::from(mv[0]) >> 2) + SUB_PAD,
        y + (i32::from(mv[1]) >> 2) + SUB_PAD,
    );
    let base = p.half_ref[list & 1];
    // SAFETY: four planes.
    unsafe {
        let whole = |t: i32| {
            (
                base.add((t & 3) as usize * plane),
                (x + (t >> 2 & 1), y + (t >> 3 & 1)),
            )
        };
        let (from, at) = whole(t);
        let mut a = eight_by_eight(from, at, size);
        if t >> 4 != t & 15 {
            let (from, at) = whole(t >> 4);
            let b = eight_by_eight(from, at, size);
            a = mean(&a, &b);
        }
        a
    }
}

/// The source's 8x8 block at `(x, y)`.
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "a block begins at a multiple of four samples"
)]
unsafe fn source8(p: &Enc, (x, y): (i32, i32)) -> Block8 {
    let stride = p.stride[0] as isize;
    let mut s = [[0; 2]; 8];
    // SAFETY: the block is inside the plane, whose rows start at multiples of
    // four samples.
    each!(Y in 8, {
        unsafe {
            let from = p.src.offset((y as isize + Y as isize) * stride + x as isize);
            s[Y] = [*from.cast::<u64>(), *from.add(4).cast::<u64>()];
        }
    });
    s
}

/// The prediction of the 8x8 block at `(x, y)` from the lists `dir` says at
/// `mv`.
#[inline(always)]
unsafe fn predicted8(p: &Enc, at: (i32, i32), dir: u16, mv: [Mv; 2]) -> Block8 {
    let one = usize::from(dir & 1 == 0);
    // SAFETY: the caller's.
    unsafe {
        let a = tapped(p, one, at, mv[one]);
        if dir == 3 {
            mean(&a, &tapped(p, 1, at, mv[1]))
        } else {
            a
        }
    }
}

/// The 4x4 block `B` of `a - b`.
#[inline(always)]
fn apart<const B: usize>(a: &Block8, b: &Block8) -> [i32; 16] {
    let mut d = [0; 16];
    each!(Y in 4, {
        let row = B / 2 * 4 + Y;
        let (a, b) = (lanes(a[row][B % 2]), lanes(b[row][B % 2]));
        each!(X in 4, { d[Y * 4 + X] = a[X] - b[X] });
    });
    d
}

/// Twice the SATD of a 4x4 block of differences.
#[inline(always)]
pub(super) fn hadamard(d: &[i32; 16]) -> u32 {
    let mut t = [0i32; 16];
    each!(I in 4, {
        let (a, b) = (d[I] + d[I + 4], d[I] - d[I + 4]);
        let (c, e) = (d[I + 8] + d[I + 12], d[I + 8] - d[I + 12]);
        t[I] = a + c;
        t[I + 4] = a - c;
        t[I + 8] = b + e;
        t[I + 12] = b - e;
    });
    let mut s = 0;
    each!(I in 4, {
        const R: usize = I * 4;
        let (a, b) = (t[R] + t[R + 1], t[R] - t[R + 1]);
        let (c, e) = (t[R + 2] + t[R + 3], t[R + 2] - t[R + 3]);
        s += abs(a + c) + abs(a - c) + abs(b + e) + abs(b - e);
    });
    s as u32
}

/// What predicting the source `s` as `t` costs, without bits.
#[inline(always)]
fn satd8(s: &Block8, t: &Block8) -> u32 {
    let mut sum = 0;
    each!(B in 4, { sum += hadamard(&apart::<B>(s, t)) });
    2 * sum
}

/// The cost (without bits) of predicting the quarter at `(x, y)` from the
/// lists `dir` says at `mv`.
#[inline(always)]
unsafe fn quarter(p: &Enc, at: (i32, i32), dir: u16, mv: [Mv; 2]) -> u32 {
    // SAFETY: the caller's.
    unsafe { satd8(&source8(p, at), &predicted8(p, at, dir, mv)) }
}

/// The same for a rectangle of quarters, one motion throughout.
#[inline(always)]
unsafe fn rect(p: &Enc, (px, py): (i32, i32), r: [u8; 4], dir: u16, mv: [Mv; 2]) -> u32 {
    let mut s = 0;
    let mut q = 0;
    while q < 4 {
        let (x, y) = (q & 1, q >> 1);
        if x >= r[0] && y >= r[1] && x < r[0] + r[2] && y < r[1] + r[3] {
            // SAFETY: the caller's.
            s += unsafe { quarter(p, (px + i32::from(x) * 8, py + i32::from(y) * 8), dir, mv) };
        }
        q += 1;
    }
    s
}

/// The quarters of [`RECTS`], one after the other: `4 * rectangle + quarter`.
static PARTS: [u8; PARTS_ALL as usize] = [
    0, 1, 2, 3, // 16x16
    4, 5, 10, 11, // 16x8
    12, 14, 17, 19, // 8x16
    20, 25, 30, 35, // 8x8
];
/// How many those are.
pub const PARTS_ALL: u32 = 16;
/// Where a rectangle's are among them.
static PARTS_OF: [[u8; 2]; 9] = [
    [0, 4],
    [4, 6],
    [6, 8],
    [8, 10],
    [10, 12],
    [12, 13],
    [13, 14],
    [14, 15],
    [15, 16],
];

/// Tries half (`step` 0) or quarter samples (1) around the vectors there are:
/// nine of them, for one quarter of one rectangle. Item
/// `((step * 2 + list) * macroblocks + macroblock) * 16 + part`.
///
/// # Safety
/// As [`h264_enc_coarse`], the whole vectors being done, and the step before.
pub unsafe fn h264_enc_sub(p: &Enc, item: u32) {
    let (field, part) = split(item, PARTS_ALL);
    let (which, mb) = split(field, p.mbs());
    let (my, mx) = split(mb, p.mbw);
    let (r, q) = split(u32::from(PARTS[(part & 15) as usize]), 4);
    let list = which & 1;
    let at = (
        (mx * 16 + (q & 1) * 8) as i32,
        (my * 16 + (q >> 1) * 8) as i32,
    );
    // SAFETY: this item's costs; the planes of a finished reference.
    unsafe {
        let field = (list * p.mbs() + mb) as usize;
        let centre = (*p.best.add(field * 9 + r as usize)).mv;
        let costs = p
            .around
            .add((field * PARTS_ALL as usize + part as usize) * 9);
        let source = source8(p, at);
        let mut i = 0;
        while i < 9 {
            let mv = beside(centre, which >> 1, i);
            *costs.add(i as usize) = satd8(&source, &tapped(p, list as usize, at, mv));
            i += 1;
        }
    }
}

/// The `i`-th vector a step tries.
#[inline(always)]
fn beside(centre: Mv, step: u32, i: u32) -> Mv {
    let by = 2 >> (step & 1);
    [
        centre[0] + (i as i16 % 3 - 1) * by,
        centre[1] + (i as i16 / 3 - 1) * by,
    ]
}

/// Takes the best of [`h264_enc_sub`]'s for each rectangle. Item
/// `((step * 2 + list) * macroblocks + macroblock) * 9 + rectangle`.
///
/// # Safety
/// As [`h264_enc_sub`], whose step is done.
pub unsafe fn h264_enc_sub_best(p: &Enc, item: u32) {
    let (field, r) = split(item, 9);
    let (which, mb) = split(field, p.mbs());
    let (my, mx) = split(mb, p.mbw);
    let list = which & 1;
    // SAFETY: this item's vector, and its parts' costs.
    unsafe {
        let pred = about(p, list, mx, my);
        let field = (list * p.mbs() + mb) as usize;
        let o = p.best.add(field * 9 + r as usize);
        let centre = (*o).mv;
        let costs = p.around.add(field * PARTS_ALL as usize * 9);
        let [from, to] = PARTS_OF[r as usize % 9];
        let mut best = u32::MAX;
        let mut n = 0;
        while n < 9 {
            // Staying comes first, and wins a tie.
            let i = if n == 0 {
                4
            } else if n <= 4 {
                n - 1
            } else {
                n
            };
            let mut plain = 0;
            let mut part = from as usize;
            while part < to as usize {
                plain += *costs.add(part * 9 + i as usize);
                part += 1;
            }
            let mv = beside(centre, which >> 1, i);
            let c = plain + p.rate(p.qp, mv_bits(mv, pred));
            if c < best {
                best = c;
                (*o).mv = mv;
                (*o).cost = plain;
            }
            n += 1;
        }
    }
}

/// What averaging the lists' best vectors costs. Item
/// `macroblock * 9 + rectangle`.
///
/// # Safety
/// As [`h264_enc_sub`], both lists being done.
pub unsafe fn h264_enc_bi(p: &Enc, item: u32) {
    let (mb, r) = split(item, 9);
    let (my, mx) = split(mb, p.mbw);
    // SAFETY: both lists' vectors of this rectangle.
    unsafe {
        let a = (*p.best.add(item as usize)).mv;
        let b = (*p.best.add((p.mbs() * 9 + item) as usize)).mv;
        *p.both.add(item as usize) = rect(
            p,
            (mx as i32 * 16, my as i32 * 16),
            RECTS[r as usize % 9],
            3,
            [a, b],
        );
    }
}

// ----------------------------------------------------------------------
// The motion field
// ----------------------------------------------------------------------

/// A quarter's motion as its neighbours see it.
#[derive(Clone, Copy)]
struct Cell {
    mv: [Mv; 2],
    /// The lists used; [`ABSENT`].
    dir: u16,
}

/// Outside the picture, or not decoded yet.
const ABSENT: u16 = 0x80;

/// A macroblock's quarters and those around it: four columns from the left
/// neighbour on, three rows from the upper one on.
pub(super) struct Grid([Cell; 12]);

impl Grid {
    /// With the neighbours of a macroblock out of `field`, and none of its
    /// own quarters yet.
    #[inline(always)]
    pub(super) unsafe fn new(p: &Enc, field: *const Motion, mx: u32, my: u32) -> Grid {
        let none = Cell {
            mv: [[0; 2]; 2],
            dir: ABSENT,
        };
        let mut g = [none; 12];
        let mb = (my * p.mbw + mx) as usize;
        // Quarter `q` of the macroblock at `mb`.
        let get = |mb: usize, q: usize| unsafe {
            let m = field.add(mb);
            Cell {
                mv: (*m).mv[q & 3],
                dir: (*m).dir[q & 3],
            }
        };
        if mx > 0 {
            g[4] = get(mb - 1, 1);
            g[8] = get(mb - 1, 3);
        }
        if my > 0 {
            let up = mb - p.mbw as usize;
            g[1] = get(up, 2);
            g[2] = get(up, 3);
            if mx > 0 {
                g[0] = get(up - 1, 3);
            }
            if mx + 1 < p.mbw {
                g[3] = get(up + 1, 2);
            }
        }
        Grid(g)
    }

    /// Notes the motion of the quarters of `r`.
    #[inline(always)]
    fn set(&mut self, r: [u8; 4], dir: u16, mv: [Mv; 2]) {
        let mut y = r[1];
        while y < r[1] + r[3] {
            let mut x = r[0];
            while x < r[0] + r[2] {
                self.0[(y * 4 + x + 5) as usize % 12] = Cell { mv, dir };
                x += 1;
            }
            y += 1;
        }
    }

    /// The neighbours A, B and C of 8.4.1.3 (D for a C that is not there)
    /// of the rectangle `r`.
    #[inline(always)]
    fn around(&self, r: [u8; 4]) -> [Cell; 3] {
        let at = |x: u8, y: u8| self.0[(y * 4 + x) as usize % 12];
        let mut c = at(r[0] + r[2] + 1, r[1]);
        if c.dir == ABSENT {
            c = at(r[0], r[1]);
        }
        [at(r[0], r[1] + 1), at(r[0] + 1, r[1]), c]
    }

    /// The vector predictor of `r` in `list` (8.4.1.3).
    #[inline(always)]
    pub(super) fn predict(&self, r: [u8; 4], list: usize) -> Mv {
        let [a, b, c] = self.around(r);
        let bit = 1u16 << (list & 1);
        let uses = |c: &Cell| c.dir != ABSENT && c.dir & bit != 0;
        let mv = |c: &Cell| if uses(c) { c.mv[list & 1] } else { [0, 0] };
        if r[2] == 2 && r[3] == 1 {
            if r[1] == 0 && uses(&b) {
                return mv(&b);
            }
            if r[1] == 1 && uses(&a) {
                return mv(&a);
            }
        }
        if r[2] == 1 && r[3] == 2 {
            if r[0] == 0 && uses(&a) {
                return mv(&a);
            }
            if r[0] == 1 && uses(&c) {
                return mv(&c);
            }
        }
        if b.dir == ABSENT && c.dir == ABSENT && a.dir != ABSENT {
            return mv(&a);
        }
        match (uses(&a), uses(&b), uses(&c)) {
            (true, false, false) => mv(&a),
            (false, true, false) => mv(&b),
            (false, false, true) => mv(&c),
            _ => {
                let (a, b, c) = (mv(&a), mv(&b), mv(&c));
                [
                    median(i32::from(a[0]), i32::from(b[0]), i32::from(c[0])) as i16,
                    median(i32::from(a[1]), i32::from(b[1]), i32::from(c[1])) as i16,
                ]
            }
        }
    }

    /// `P_Skip`'s vector (8.4.1.1).
    #[inline(always)]
    pub(super) fn skip(&self) -> Mv {
        let (a, b) = (self.0[4], self.0[1]);
        let still = |c: &Cell| c.dir == ABSENT || (c.dir & 1 != 0 && c.mv[0] == [0, 0]);
        if still(&a) || still(&b) {
            return [0, 0];
        }
        self.predict(RECTS[0], 0)
    }

    /// Spatial direct prediction (8.4.1.2.2) but for the quarters whose
    /// co-located block stands still: the lists, and their vectors.
    #[inline(always)]
    pub(super) fn direct(&self) -> (u16, [Mv; 2]) {
        let n = self.around(RECTS[0]);
        let mut dir = 0;
        let mut i = 0;
        while i < 3 {
            if n[i].dir != ABSENT {
                dir |= n[i].dir;
            }
            i += 1;
        }
        if dir == 0 {
            return (3, [[0; 2]; 2]);
        }
        let mut mv = [[0; 2]; 2];
        let mut l = 0;
        while l < 2 {
            if dir >> l & 1 != 0 {
                mv[l] = self.predict(RECTS[0], l);
            }
            l += 1;
        }
        (dir, mv)
    }
}

/// The quarters whose co-located block stands still (`colZeroFlag`): list
/// 1's picture predicts them from its own first reference, by at most a
/// quarter sample each way.
#[inline(always)]
pub(super) unsafe fn still(p: &Enc, mb: u32) -> u8 {
    let mut s = 0;
    let mut q = 0;
    while q < 4 {
        // SAFETY: the caller's.
        let (mv, dir) = unsafe {
            let m = p.col.add(mb as usize);
            ((*m).mv[q], (*m).dir[q])
        };
        let v = if dir & 1 != 0 { mv[0] } else { mv[1] };
        if dir != 0 && v[0] >= -1 && v[0] <= 1 && v[1] >= -1 && v[1] <= 1 {
            s |= 1 << q;
        }
        q += 1;
    }
    s
}

/// The vectors of a direct quarter.
#[inline(always)]
pub(super) fn direct_mv(mv: [Mv; 2], still: u8, q: usize) -> [Mv; 2] {
    if still >> (q & 3) & 1 != 0 {
        [[0; 2]; 2]
    } else {
        mv
    }
}

/// Quarter bits of a macroblock type and what goes with it, as they measured
/// best over the test clips.
mod bits {
    /// A skipped macroblock, where few are not.
    pub const SKIP: u32 = 4;
    /// `P_L0_16x16`.
    pub const P16: u32 = 4;
    /// `P_L0_L0_16x8` and `8x16`.
    pub const P2: u32 = 18;
    /// `P_8x8` and four sub-macroblock types.
    pub const P8: u32 = 24;
    /// `B_L0_16x16`, `B_L1_16x16`.
    pub const B16: u32 = 2;
    /// `B_Bi_16x16`.
    pub const BI16: u32 = 7;
    /// The two-partition types of B pictures.
    pub const B2: u32 = 26;
    /// `B_8x8`.
    pub const B8: u32 = 26;
    /// Its sub-macroblocks: direct, one list, both.
    pub const SUB: [u32; 3] = [4, 12, 20];
}

/// A macroblock's motion and its cost.
#[derive(Clone, Copy)]
struct Choice {
    motion: Motion,
    cost: u32,
}

/// Chooses a macroblock's motion, or intra, given the neighbours' in the
/// field before; the first pass has none and takes the estimates. Item
/// `pass * macroblocks + macroblock`.
///
/// # Safety
/// As [`h264_enc_coarse`], the searches being done, and the pass before.
pub unsafe fn h264_enc_decide(p: &Enc, item: u32) {
    let (pass, mb) = split(item, p.mbs());
    let pass = pass as usize;
    let (my, mx) = split(mb, p.mbw);
    let at = (mx as i32 * 16, my as i32 * 16);
    let b_picture = p.lists == 2;
    let empty = Motion {
        mv: [[[0; 2]; 2]; 4],
        dir: [0; 4],
    };
    // SAFETY: the caller's, here and below.
    unsafe {
        let mut grid = if pass == 0 {
            // The neighbours' 16x16 vectors stand in for them.
            estimate(p, mx, my)
        } else {
            Grid::new(p, p.motion[(pass - 1).min(2)], mx, my)
        };
        let still = if b_picture { still(p, mb) } else { 0 };
        let mut best = Choice {
            motion: empty,
            cost: u32::MAX,
        };
        let mut take = |motion: &Motion, cost: u32| {
            if cost < best.cost {
                best = Choice {
                    motion: *motion,
                    cost,
                };
            }
        };
        // What costs no vector at all.
        let mut m = empty;
        let mut free = [0u32; 4];
        let (dir, mv) = if b_picture {
            grid.direct()
        } else {
            (1, [grid.skip(), [0; 2]])
        };
        let mut q = 0;
        while q < 4 {
            m.dir[q] = dir;
            m.mv[q] = direct_mv(mv, still, q);
            let (x, y) = (q as i32 & 1, q as i32 >> 1);
            free[q] = quarter(p, (at.0 + x * 8, at.1 + y * 8), dir, m.mv[q]);
            q += 1;
        }
        let direct = m;
        take(
            &m,
            free[0] + free[1] + free[2] + free[3] + p.rate(p.qp, bits::SKIP),
        );
        // The searched shapes, each partition by the list, or both, that
        // comes cheapest behind those before it.
        let mut shape = 0;
        while shape < 4 {
            let (first, count) = [(0, 1), (1, 2), (3, 2), (5, 4)][shape];
            let mut m = empty;
            let mut cost = p.rate(
                p.qp,
                match (b_picture, shape) {
                    (false, 0) => bits::P16,
                    (false, 3) => bits::P8,
                    (false, _) => bits::P2,
                    (true, 0) => 0,
                    (true, 3) => bits::B8,
                    (true, _) => bits::B2,
                },
            );
            let mut r = first;
            while r < first + count {
                let area = RECTS[r % 9];
                let (mut part, mut part_dir, mut part_mv) = (u32::MAX, 1u16, [[0i16; 2]; 2]);
                if b_picture && shape == 3 {
                    part = free[(r - 5) & 3] + p.rate(p.qp, bits::SUB[0]);
                    part_dir = direct.dir[(r - 5) & 3];
                    part_mv = direct.mv[(r - 5) & 3];
                }
                let mut dir = 1u16;
                while dir < if b_picture { 4 } else { 2 } {
                    let mut mv = [[0i16; 2]; 2];
                    let mut plain = 0;
                    let mut b = 0;
                    let mut l = 0;
                    while l < 2 {
                        if dir >> l & 1 != 0 {
                            let s = p.best.add(((l as u32 * p.mbs() + mb) * 9) as usize + r);
                            mv[l] = (*s).mv;
                            plain = (*s).cost;
                            b += mv_bits(mv[l], grid.predict(area, l));
                        }
                        l += 1;
                    }
                    if dir == 3 {
                        plain = *p.both.add((mb * 9) as usize + r);
                    }
                    if b_picture {
                        b += match (shape, dir) {
                            (0, 3) => bits::BI16,
                            (0, _) => bits::B16,
                            (3, 3) => bits::SUB[2],
                            (3, _) => bits::SUB[1],
                            _ => 0,
                        };
                    }
                    let c = plain + p.rate(p.qp, b);
                    if c < part {
                        part = c;
                        part_dir = dir;
                        part_mv = mv;
                    }
                    dir += 1;
                }
                cost += part;
                grid.set(area, part_dir, part_mv);
                let mut q = 0;
                while q < 4 {
                    let (x, y) = (q as u8 & 1, q as u8 >> 1);
                    if x >= area[0]
                        && y >= area[1]
                        && x < area[0] + area[2]
                        && y < area[1] + area[3]
                    {
                        m.dir[q] = part_dir;
                        m.mv[q] = part_mv;
                    }
                    q += 1;
                }
                r += 1;
            }
            take(&m, cost);
            // The next shape starts with none of its own.
            grid.set(RECTS[0], ABSENT, [[0; 2]; 2]);
            shape += 1;
        }
        // The neighbours' motion for the whole macroblock.
        let near = grid.around(RECTS[0]);
        let mut i = 0;
        while i < 3 {
            let c = near[i];
            let known = |o: &Cell| o.dir == c.dir && o.mv[0] == c.mv[0] && o.mv[1] == c.mv[1];
            let seen = (i > 0 && known(&near[0])) || (i > 1 && known(&near[1]));
            if c.dir != ABSENT && c.dir != 0 && !seen {
                let mut b = match (b_picture, c.dir) {
                    (false, _) => bits::P16,
                    (true, 3) => bits::BI16,
                    _ => bits::B16,
                };
                let mut mv = [[0i16; 2]; 2];
                let mut l = 0;
                while l < 2 {
                    if c.dir >> l & 1 != 0 {
                        mv[l] = c.mv[l];
                        b += mv_bits(mv[l], grid.predict(RECTS[0], l));
                    }
                    l += 1;
                }
                let m = Motion {
                    mv: [mv; 4],
                    dir: [c.dir; 4],
                };
                take(&m, rect(p, at, RECTS[0], c.dir, mv) + p.rate(p.qp, b));
            }
            i += 1;
        }
        if *p.guess.add(mb as usize) < best.cost {
            best.motion = empty;
        }
        *p.motion[pass.min(2)].add(mb as usize) = best.motion;
    }
}

/// The squared error and the bits, in squared error, of a macroblock's luma
/// with motion `m`: with the residual worth having, and with none.
#[inline(always)]
unsafe fn weigh(p: &Enc, (mx, my): (u32, u32), m: &Motion, qp: i32) -> (f32, f32) {
    let lam = lambda(p, qp);
    let (mut four, mut eight, mut none) = (0f32, 0f32, 0f32);
    let mut q = 0;
    while q < 4 {
        let at = (
            (mx * 16) as i32 + (q as i32 & 1) * 8,
            (my * 16) as i32 + (q as i32 >> 1) * 8,
        );
        let mut all = [0i32; 64];
        // SAFETY: the caller's.
        let (source, from) = unsafe { (source8(p, at), predicted8(p, at, m.dir[q], m.mv[q])) };
        each!(B in 4, {
            // SAFETY: as above.
            let mut d = apart::<B>(&source, &from);
            none += squared(&d);
            each!(I in 16, {
                all[((B >> 1) * 4 + I / 4) * 8 + (B & 1) * 4 + I % 4] = d[I];
            });
            forward4(&mut d);
            four += quantise4(&mut d, false, qp + p.qp_bd, lam).cost;
        });
        if p.t8x8 != 0 {
            forward8(&mut all);
            eight += weigh8(&all, qp + p.qp_bd, lam).cost;
        }
        q += 1;
    }
    let coded = if p.t8x8 != 0 && eight < four {
        eight
    } else {
        four
    };
    (coded, none)
}

/// The sum of the squares.
#[inline(always)]
fn squared(d: &[i32; 16]) -> f32 {
    let mut s = 0u32;
    // Sixteen of 28 bits fit.
    each!(I in 16, { s = s.wrapping_add((d[I] * d[I]) as u32) });
    s as f32
}

/// The squared error of a macroblock's luma as motion `m` predicts it.
#[inline(always)]
unsafe fn error(p: &Enc, (mx, my): (u32, u32), m: &Motion) -> f32 {
    let mut sum = 0f32;
    let mut q = 0;
    while q < 4 {
        let at = (
            (mx * 16) as i32 + (q as i32 & 1) * 8,
            (my * 16) as i32 + (q as i32 >> 1) * 8,
        );
        // SAFETY: the caller's.
        unsafe {
            let source = source8(p, at);
            let from = predicted8(p, at, m.dir[q], m.mv[q]);
            each!(B in 4, { sum += squared(&apart::<B>(&source, &from)) });
        }
        q += 1;
    }
    sum
}

/// The quarter bits an explicit motion takes behind the neighbours in
/// `grid`, whose own quarters are empty.
#[inline(always)]
fn motion_bits(grid: &mut Grid, m: &Motion, b_picture: bool, direct: &Motion) -> u32 {
    let same = |a: usize, b: usize| {
        m.dir[a] == m.dir[b] && m.mv[a][0] == m.mv[b][0] && m.mv[a][1] == m.mv[b][1]
    };
    let shape = match (same(0, 1) && same(2, 3), same(0, 2) && same(1, 3)) {
        (true, true) => 0,
        (true, false) => 1,
        (false, true) => 2,
        _ => 3,
    };
    let (first, count) = [(0, 1), (1, 2), (3, 2), (5, 4)][shape];
    let mut b = match (b_picture, shape) {
        (false, 0) => bits::P16,
        (false, 3) => bits::P8,
        (false, _) => bits::P2,
        (true, 0) if m.dir[0] == 3 => bits::BI16,
        (true, 0) => bits::B16,
        (true, 3) => bits::B8,
        (true, _) => bits::B2,
    };
    let mut r = first;
    while r < first + count {
        let area = RECTS[r % 9];
        let q = (area[1] * 2 + area[0]) as usize & 3;
        let (dir, mv) = (m.dir[q], m.mv[q]);
        let free = b_picture
            && shape == 3
            && dir == direct.dir[q]
            && mv[0] == direct.mv[q][0]
            && mv[1] == direct.mv[q][1];
        if free {
            b += bits::SUB[0];
        } else {
            let mut l = 0;
            while l < 2 {
                if dir >> l & 1 != 0 {
                    b += mv_bits(mv[l], grid.predict(area, l));
                }
                l += 1;
            }
            if b_picture && shape == 3 {
                b += bits::SUB[if dir == 3 { 2 } else { 1 }];
            }
        }
        grid.set(area, dir, mv);
        r += 1;
    }
    grid.set(RECTS[0], ABSENT, [[0; 2]; 2]);
    b
}

/// What the chosen motions really cost, but for the vectors: their
/// residuals quantised. An item a macroblock.
///
/// # Safety
/// As [`h264_enc_decide`], which is done.
pub unsafe fn h264_enc_price(p: &Enc, item: u32) {
    let (my, mx) = split(item, p.mbw);
    // SAFETY: this macroblock's.
    unsafe {
        let m = *p.motion[1].add(item as usize);
        *p.motion[2].add(item as usize) = m;
        (*p.weighed.add(item as usize)).motion.dir = [0xffff; 4];
        if m.dir[0] != 0 {
            let (coded, none) = weigh(p, (mx, my), &m, i32::from((*p.coded.add(item as usize)).qp));
            *p.gain.add(item as usize) = [coded, none];
        }
    }
}

/// Whether two macroblocks' motions are one.
#[inline(always)]
fn alike(a: &Motion, b: &Motion) -> bool {
    let mut same = true;
    let mut q = 0;
    while q < 4 {
        same &= a.dir[q] == b.dir[q] && a.mv[q][0] == b.mv[q][0] && a.mv[q][1] == b.mv[q][1];
        q += 1;
    }
    same
}

/// Gives a macroblock the skip or direct motion its neighbours leave it
/// when that is the cheaper one, by squared error and bits. A launch takes
/// one of four colours, laid out so that no macroblock's neighbours have
/// its own: what it reads does not change under it. Item
/// `colour * ceil(width / 4) * height + row * ceil(width / 4) + column`.
///
/// # Safety
/// As [`h264_enc_price`], which is done, and the colours before.
pub unsafe fn h264_enc_choose(p: &Enc, item: u32) {
    let across = (p.mbw + 3) >> 2;
    let (colour, at) = split(item, across * p.mbh);
    let (my, i) = split(at, across);
    let mx = i * 4 + ((colour + 2 * my) & 3);
    if mx >= p.mbw {
        return;
    }
    let mb = (my * p.mbw + mx) as usize;
    let b_picture = p.lists == 2;
    // SAFETY: this macroblock's, and its neighbours' motion.
    unsafe {
        let own = *p.motion[1].add(mb);
        if own.dir[0] == 0 {
            return;
        }
        let mut grid = Grid::new(p, p.motion[2], mx, my);
        let still = if b_picture { still(p, mb as u32) } else { 0 };
        let (dir, mv) = if b_picture {
            grid.direct()
        } else {
            (1, [grid.skip(), [0; 2]])
        };
        let mut free = Motion {
            mv: [[[0; 2]; 2]; 4],
            dir: [dir; 4],
        };
        let mut q = 0;
        while q < 4 {
            free.mv[q] = direct_mv(mv, still, q);
            q += 1;
        }
        let lam = lambda(p, i32::from((*p.coded.add(mb)).qp)) * 0.25;
        let [coded, none] = *p.gain.add(mb);
        let b = motion_bits(&mut grid, &own, b_picture, &free) as f32;
        let cost = lam * b + if coded < none { coded } else { none };
        // Most macroblocks' neighbours leave them what they did before.
        let last = p.weighed.add(mb);
        if !alike(&(*last).motion, &free) {
            let f_none = error(p, (mx, my), &free);
            // A residual would leave about what the other motion's does, and
            // what this one is further off.
            let coded = coded + f_none - none;
            let coded = coded + lam * if b_picture { 8.0 } else { 10.0 };
            let none = f_none + lam * bits::SKIP as f32;
            *last = Weighed {
                motion: free,
                cost: if coded < none { coded } else { none },
            };
        }
        *p.motion[2].add(mb) = if (*last).cost <= cost { free } else { own };
    }
}

/// The neighbours as the search has them: their own best 16x16 vector in
/// each list.
#[inline(always)]
unsafe fn estimate(p: &Enc, mx: u32, my: u32) -> Grid {
    let none = Cell {
        mv: [[0; 2]; 2],
        dir: ABSENT,
    };
    let mut g = [none; 12];
    let mb = my * p.mbw + mx;
    let get = |mb: u32| unsafe {
        let a = *p.best.add((mb * 9) as usize);
        if p.lists < 2 {
            return Cell {
                mv: [a.mv, [0; 2]],
                dir: 1,
            };
        }
        let b = *p.best.add(((p.mbs() + mb) * 9) as usize);
        let both = *p.both.add((mb * 9) as usize);
        if both < a.cost && both < b.cost {
            Cell {
                mv: [a.mv, b.mv],
                dir: 3,
            }
        } else if a.cost <= b.cost {
            Cell {
                mv: [a.mv, [0; 2]],
                dir: 1,
            }
        } else {
            Cell {
                mv: [[0; 2], b.mv],
                dir: 2,
            }
        }
    };
    if mx > 0 {
        g[4] = get(mb - 1);
        g[8] = g[4];
    }
    if my > 0 {
        g[1] = get(mb - p.mbw);
        g[2] = g[1];
        if mx > 0 {
            g[0] = get(mb - p.mbw - 1);
        }
        if mx + 1 < p.mbw {
            g[3] = get(mb - p.mbw + 1);
        }
    }
    Grid(g)
}

/// The prediction commands of a macroblock: one a quarter. An intra one's
/// predict from nothing, and what they write is overwritten.
///
/// # Safety
/// As [`h264_enc_coarse`], the field being done.
pub unsafe fn h264_enc_commands(p: &Enc, item: u32) {
    let (my, mx) = split(item, p.mbw);
    let mut q = 0;
    while q < 4 {
        // SAFETY: this macroblock's.
        unsafe {
            let m = p.motion[2].add(item as usize);
            let dir = (*m).dir[q];
            let of = |l: u8| if dir >> l & 1 != 0 { l } else { NO_REF };
            *p.mc.add(item as usize * 4 + q) = Mc {
                x: (mx * 16 + (q as u32 & 1) * 8) as u16,
                y: (my * 16 + (q as u32 >> 1) * 8) as u16,
                mv: (*m).mv[q],
                refs: [of(0), of(1)],
                size: 0x88,
                flags: 2,
                weight: 0,
            };
        }
        q += 1;
    }
}
