//! From the caller's picture to planes, their smaller copies, and the
//! half-sample planes of a finished reconstruction.

use super::h264_dec::{at, clip, split, tap6};
use super::residual::each;
use super::{Coded, Enc, K_I16, Motion, SUB_PAD};

/// One macroblock of one plane of the source, its edge samples repeated
/// past the picture's size; with the first plane, the macroblock's records
/// as they are before anything is decided. Item `planes * macroblock + plane`.
///
/// # Safety
/// `p` describes live buffers, and `item` is inside the picture.
pub unsafe fn h264_enc_load(p: &Enc, item: u32) {
    let (mb, plane) = split(item, p.planes);
    let plane = plane as usize % 3;
    let (my, mx) = split(mb, p.mbw);
    let (w, h) = p.mb_size(plane);
    let out = p.mb_off(plane, mx, my);
    let mut i = 0;
    while i < w * h {
        let (y, x) = split(i, w);
        let sx = clip((mx * w + x) as i32, 0, p.seen_w[plane] as i32 - 1) as usize;
        let sy = clip((my * h + y) as i32, 0, p.seen_h[plane] as i32 - 1) as usize;
        // SAFETY: a clamped position is inside the input.
        unsafe {
            let o = p.input_off[plane] as usize
                + (sy * p.seen_w[plane] as usize + sx) * p.bytes as usize;
            let mut v = u16::from(*p.input.add(o));
            if p.bytes == 2 {
                v |= u16::from(*p.input.add(o + 1)) << 8;
            }
            *p.src.add(out + (y * p.stride[plane] + x) as usize) = v;
        }
        i += 1;
    }
    if plane == 0 {
        // SAFETY: this macroblock's.
        unsafe {
            *p.coded.add(mb as usize) = Coded {
                nz: 0,
                kind: K_I16,
                t8x8: 0,
                cbp_luma: 0,
                cbp_chroma: 0,
                mode16: 0,
                mode_c: 0,
                modes: [0; 2],
                still: 0,
                qp: p.qp as i8,
                pad: [0; 2],
            };
            if p.lists == 0 {
                *p.motion[2].add(mb as usize) = Motion {
                    mv: [[[0; 2]; 2]; 4],
                    dir: [0; 4],
                };
            }
        }
    }
}

/// The start, width and height of level `l` (0 half size, 2 an eighth) in a
/// `low` buffer.
#[inline(always)]
pub(super) fn low_level(p: &Enc, l: u32) -> (usize, i32, i32) {
    let (w, h) = (p.stride[0], p.height[0]);
    let whole = w * h;
    let start = match l {
        0 => 0,
        1 => whole / 4,
        _ => whole / 4 + whole / 16,
    };
    (start as usize, (w >> (l + 1)) as i32, (h >> (l + 1)) as i32)
}

/// Averages 2x2 samples: one macroblock's of one level, from the level
/// above. Item `level * macroblocks + macroblock`.
///
/// # Safety
/// As [`h264_enc_load`], the level above being done.
pub unsafe fn h264_enc_halve(p: &Enc, item: u32) {
    let (l, mb) = split(item, p.mbs());
    let (my, mx) = split(mb, p.mbw);
    let (start, w, _) = low_level(p, l);
    let (from, fw) = if l == 0 {
        (p.src.cast_const(), p.stride[0] as i32)
    } else {
        let (s, w, _) = low_level(p, l - 1);
        // SAFETY: inside `low`.
        (unsafe { p.low.add(s).cast_const() }, w)
    };
    let n = 8 >> l;
    let mut i = 0;
    while i < n * n {
        let (y, x) = (
            (my * n + (i >> (3 - l))) as i32,
            (mx * n + (i & (n - 1))) as i32,
        );
        // SAFETY: the sizes are whole macroblocks at every level.
        unsafe {
            let o = (2 * y * fw + 2 * x) as isize;
            let s = at(from, o)
                + at(from, o + 1)
                + at(from, o + fw as isize)
                + at(from, o + fw as isize + 1);
            *p.low.add(start + (y * w + x) as usize) = ((s + 2) >> 2) as u16;
        }
        i += 1;
    }
}

/// The stride and height of a half-sample plane.
#[inline(always)]
pub(super) fn half_size(p: &Enc) -> (u32, u32) {
    let pad = 2 * SUB_PAD as u32;
    (p.stride[0] + pad, p.height[0] + pad)
}

/// An 8x8 block of the reconstructed luma's four planes: the samples
/// themselves, those halfway to the right, halfway down, and both (8.4.2.2.1's
/// G, b, h and j). Items are the blocks of a padded plane.
///
/// # Safety
/// As [`h264_enc_load`], the reconstruction being done.
pub unsafe fn h264_enc_half_samples(p: &Enc, item: u32) {
    let (stride, height) = half_size(p);
    let (by, bx) = split(item, stride / 8);
    let (x0, y0) = (bx as i32 * 8 - SUB_PAD, by as i32 * 8 - SUB_PAD);
    let (w, h) = p.luma_size();
    let plane = (stride * height) as usize;
    let inside = x0 >= 2 && x0 + 14 <= w;
    // The rows from two above on, as they are and filtered across.
    let mut whole = [[0i32; 8]; 13];
    let mut mid = [[0i32; 8]; 13];
    each!(Y in 13, {
        // SAFETY: a clamped position is inside the plane.
        unsafe {
            let row = p
                .cur
                .offset(clip(y0 + Y as i32 - 2, 0, h - 1) as isize * w as isize);
            let mut g = [0i32; 16];
            if inside {
                let from = row.offset(x0 as isize - 2);
                let (a, b) = (eight(from), eight(from.add(8)));
                each!(X in 8, {
                    g[X] = a[X];
                    g[8 + X] = b[X];
                });
            } else {
                each!(X in 13, {
                    g[X] = at(row, clip(x0 + X as i32 - 2, 0, w - 1) as isize);
                });
            }
            each!(X in 8, {
                whole[Y][X] = g[X + 2];
                mid[Y][X] = tap6(g[X], g[X + 1], g[X + 2], g[X + 3], g[X + 4], g[X + 5]);
            });
        }
    });
    each!(Y in 8, {
        let o = ((by * 8 + Y as u32) * stride + bx * 8) as usize;
        each!(X in 8, {
            let column = |of: &[[i32; 8]; 13]| {
                tap6(
                    of[Y][X],
                    of[Y + 1][X],
                    of[Y + 2][X],
                    of[Y + 3][X],
                    of[Y + 4][X],
                    of[Y + 5][X],
                )
            };
            let (down, both) = (column(&whole), column(&mid));
            // SAFETY: inside the four planes.
            unsafe {
                let to = p.half.add(o + X);
                *to = whole[Y + 2][X] as u16;
                *to.add(plane) = clip((mid[Y + 2][X] + 16) >> 5, 0, p.max) as u16;
                *to.add(2 * plane) = clip((down + 16) >> 5, 0, p.max) as u16;
                *to.add(3 * plane) = clip((both + 512) >> 10, 0, p.max) as u16;
            }
        });
    });
}

/// Eight samples from `from` on.
///
/// # Safety
/// As [`words`].
#[inline(always)]
pub(super) unsafe fn eight(from: *const u16) -> [i32; 8] {
    let mut v = [0; 2];
    // SAFETY: the caller's.
    unsafe { words(from, &mut v) };
    let (a, b) = (lanes(v[0]), lanes(v[1]));
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// `4 * N` samples from `from` on, by fours: read by the aligned words they
/// are in, since a card's memory gives a thread eight bytes as fast as two.
/// `from` need not be aligned to more than a sample.
///
/// # Safety
/// They are inside an allocation, which is aligned to a word.
#[inline(always)]
pub(super) unsafe fn words<const N: usize>(from: *const u16, v: &mut [u64; N]) {
    let a = from as usize;
    let shift = (a as u32 & 6) * 8;
    // SAFETY: each word holds one of the samples.
    unsafe {
        let mut before = *((a & !7) as *const u64);
        let mut i = 0;
        while i < N {
            let next = if i + 1 < N {
                a + 8 * i + 8
            } else {
                a + 8 * i + 6
            };
            let next = *((next & !7) as *const u64);
            v[i] = (before >> shift) | ((next << 1) << (63 - shift));
            before = next;
            i += 1;
        }
    }
}

/// Four samples at a place that is a multiple of four from the start of an
/// allocation.
///
/// # Safety
/// As [`words`].
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "the place is a multiple of four samples"
)]
pub(super) unsafe fn four_aligned(from: *const u16) -> [i32; 4] {
    // SAFETY: the caller's.
    lanes(unsafe { *from.cast::<u64>() })
}

/// The four samples of a word.
#[inline(always)]
pub(super) fn lanes(v: u64) -> [i32; 4] {
    let (a, b) = (v as u32, (v >> 32) as u32);
    [
        (a & 0xffff) as i32,
        (a >> 16) as i32,
        (b & 0xffff) as i32,
        (b >> 16) as i32,
    ]
}

/// `256 * log2(v)`, `v` being at least one.
#[inline(always)]
fn log2(v: f32) -> i32 {
    let bits = v.to_bits();
    let m = f32::from_bits(bits & 0x007f_ffff | 0x3f80_0000) - 1.0;
    // Within 0.01 of log2(1 + m).
    let fraction = m * (1.4249 + m * (-0.5877 + m * 0.1628));
    ((bits >> 23) as i32 - 127) * 256 + (fraction * 256.0) as i32
}

/// Adaptive quantisation, as `encode::aq` has it: a macroblock's quantiser
/// moves with the log of its luma variance against the picture's mean of
/// those. Items: the macroblocks, measured; then, each in a launch of its
/// own, the rows of macroblocks and one more, which add up; then the
/// macroblocks again, given their quantisers.
///
/// # Safety
/// As [`h264_enc_halve`], the launches of the items before being done.
pub unsafe fn h264_enc_adapt(p: &Enc, item: u32) {
    let n = p.mbs();
    // SAFETY: this item's, and what earlier launches wrote.
    unsafe {
        if item < n {
            let (my, mx) = split(item, p.mbw);
            let (x0, y0) = (mx * 16, my * 16);
            let (w, h) = (
                clip((p.seen_w[0] - x0) as i32, 1, 16),
                clip((p.seen_h[0] - y0) as i32, 1, 16),
            );
            let base = p.mb_off(0, mx, my);
            let (mut sum, mut squares) = (0f32, 0f32);
            let mut i = 0;
            while i < 256 {
                let (x, y) = (i & 15, i >> 4);
                if x < w && y < h {
                    let v = *p
                        .src
                        .add(base + (y as u32 * p.stride[0]) as usize + x as usize);
                    // Whole numbers, below 2^24 apart from the squares of
                    // deep samples.
                    sum += f32::from(v);
                    squares += f32::from(v) * f32::from(v);
                }
                i += 1;
            }
            let count = (w * h) as f32;
            let mean = sum / count;
            let scale = 256.0 / (p.max + 1) as f32;
            let var = (squares / count - mean * mean) * scale * scale;
            *p.place.add(item as usize) = log2(1.0 + if var > 0.0 { var } else { 0.0 }) as u32;
            return;
        }
        let item = item - n;
        if item < p.mbh {
            let mut sum = 0;
            let mut x = 0;
            while x < p.mbw {
                sum += *p.place.add((item * p.mbw + x) as usize);
                x += 1;
            }
            *p.rows.add(item as usize) = sum;
            return;
        }
        if item == p.mbh {
            // A sum of rows' means, each to a 64th: it cannot overflow.
            let mut sum = 0;
            let mut y = 0;
            while y < p.mbh {
                sum += split(*p.rows.add(y as usize) * 64, p.mbw).0;
                y += 1;
            }
            *p.rows.add(p.mbh as usize) = split(sum, p.mbh).0;
            return;
        }
        let mb = (item - p.mbh - 1) as usize;
        let mean = *p.rows.add(p.mbh as usize) as f32 / 64.0;
        let d = (*p.place.add(mb) as f32 - mean) / 256.0 * p.adapt;
        let d = if d < 0.0 { d - 0.5 } else { d + 0.5 } as i32;
        (*p.coded.add(mb)).qp = clip(p.qp + clip(d, -6, 6), 0, 51) as i8;
    }
}
