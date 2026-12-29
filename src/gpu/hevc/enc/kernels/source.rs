//! The source picture: widened, padded, and shrunk for the coarse search.

use super::super::hevc_dec::{LUMA_TAPS, clip3};
use super::HevcEncPicture;

/// The samples of a column one item writes. Items next to each other write
/// samples next to each other: a card then writes whole lines of memory.
pub const COLUMN: u32 = 8;

/// The items it takes for `w` x `h` samples.
#[inline(always)]
fn columns(w: u32, h: u32) -> u32 {
    w * h.div_ceil(COLUMN)
}

/// The column of item `item`: its `x`, its first row, and the row it ends
/// before.
#[inline(always)]
fn column(item: u32, w: u32, h: u32) -> (usize, u32, u32) {
    let w = w.max(1);
    let y = item / w * COLUMN;
    let end = if y + COLUMN < h { y + COLUMN } else { h };
    ((item % w) as usize, y, end)
}

/// The items of [`hevc_enc_load`].
#[inline(always)]
#[must_use]
pub fn load_items(p: &HevcEncPicture) -> u32 {
    let of = |c: usize| columns(p.pic.width[c], p.pic.height[c]);
    of(0) + of(1) + of(2)
}

/// Copies [`COLUMN`] samples of a column out of the caller's picture,
/// repeating its last column and row up to the coded size; luma's at 8 bits
/// as well.
///
/// # Safety
/// `p` and everything it points at is what the encoder makes.
pub unsafe fn hevc_enc_load(p: &HevcEncPicture, item: u32) {
    unsafe {
        let mut item = item;
        let mut plane = 0usize;
        let mut c = 0;
        while c < 3 {
            let w = *p.pic.width.get_unchecked(c);
            let h = *p.pic.height.get_unchecked(c);
            let sw = *p.shown_width.get_unchecked(c) as usize;
            let sh = *p.shown_height.get_unchecked(c) as usize;
            let items = columns(w, h);
            if item < items {
                let (x, mut y, end) = column(item, w, h);
                let from = p.input;
                while y < end {
                    let row = if (y as usize) < sh {
                        y as usize
                    } else {
                        sh - 1
                    };
                    let at = plane + row * sw + if x < sw { x } else { sw - 1 };
                    let v = if p.bytes == 1 {
                        u16::from(*from.add(at))
                    } else {
                        // Little endian, wherever it is.
                        let b = from.add(2 * at);
                        u16::from(*b) | u16::from(*b.add(1)) << 8
                    };
                    let to = y as usize * w as usize + x;
                    *p.src.get_unchecked(c).add(to) = v;
                    if c == 0 {
                        *p.src8.add(to) = to_8(p, i32::from(v));
                    }
                    y += 1;
                }
                return;
            }
            item -= items;
            plane += sw * sh;
            c += 1;
        }
    }
}

/// A luma sample at 8 bits.
#[inline(always)]
fn to_8(p: &HevcEncPicture, v: i32) -> u8 {
    let up = p.pic.bit_depth[0] - 8;
    let v = (v + ((1 << up) >> 1)) >> up;
    if v > 255 { 255 } else { v as u8 }
}

/// The size of the pyramid's level `level` (0 = half).
#[inline(always)]
pub(crate) fn low_size(p: &HevcEncPicture, level: u32) -> (u32, u32) {
    (
        super::blocks(p.pic.width[0], level + 1),
        super::blocks(p.pic.height[0], level + 1),
    )
}

/// The items of [`hevc_enc_shrink`] for level `level`.
#[inline(always)]
#[must_use]
pub fn shrink_items(p: &HevcEncPicture, level: u32) -> u32 {
    let (w, h) = low_size(p, level);
    columns(w, h)
}

/// Writes [`COLUMN`] samples of a column of the pyramid's level `p.log2`:
/// means of four samples of the level before, the first at 8 bits.
///
/// # Safety
/// As [`hevc_enc_load`].
pub unsafe fn hevc_enc_shrink(p: &HevcEncPicture, item: u32) {
    let level = p.log2 as usize;
    let (w, h) = low_size(p, p.log2);
    unsafe {
        let (fw, fh) = if level == 0 {
            (p.pic.width[0], p.pic.height[0])
        } else {
            low_size(p, p.log2 - 1)
        };
        // Of the source when `level` is 0.
        let from = *p.low.get_unchecked(if level == 0 { 0 } else { level - 1 });
        let at = |x: u32, y: u32| {
            let x = if x < fw { x } else { fw - 1 };
            let y = if y < fh { y } else { fh - 1 };
            let at = y as usize * fw as usize + x as usize;
            if level == 0 {
                u32::from(*p.src8.add(at))
            } else {
                u32::from(*from.add(at))
            }
        };
        let (x, mut y, end) = column(item, w, h);
        let to = p.low.get_unchecked(level).add(x);
        let a = 2 * x as u32;
        while y < end {
            let b = 2 * y;
            let sum = at(a, b) + at(a + 1, b) + at(a, b + 1) + at(a + 1, b + 1);
            *to.add(y as usize * w as usize) = ((sum + 2) >> 2) as u16;
            y += 1;
        }
    }
}

// ----------------------------------------------------------------------
// Between the samples of a reference
// ----------------------------------------------------------------------

/// The items of [`hevc_enc_rows_between`] (`rows`), or of
/// [`hevc_enc_between`].
#[inline(always)]
#[must_use]
pub fn between_items(p: &HevcEncPicture, rows: bool) -> u32 {
    columns(p.pic.width[0], p.pic.height[0]) * if rows { 4 } else { 12 }
}

/// A prediction sample of 14 bits at 8.
#[inline(always)]
fn rounded(v: i32) -> u8 {
    clip3(0, 255, (v + 32) >> 6) as u8
}

/// `taps` times eight values.
#[inline(always)]
unsafe fn filtered(taps: *const i8, v: [i32; 8]) -> i32 {
    let of = |k: usize| unsafe { i32::from(*taps.add(k)) } * v[k];
    of(0) + of(1) + of(2) + of(3) + of(4) + of(5) + of(6) + of(7)
}

/// The finished picture's luma for the searches of the pictures that refer
/// to it, at 8 bits: as it is (plane 0), and between its columns by 1 to 3
/// quarters, which stay at 14 bits in `halfway` as well.
///
/// # Safety
/// As [`hevc_enc_load`].
pub unsafe fn hevc_enc_rows_between(p: &HevcEncPicture, item: u32) {
    let (w, h) = (p.pic.width[0], p.pic.height[0]);
    let of = columns(w, h).max(1);
    let quarter = (item / of) as usize;
    let (x, mut y, end) = column(item % of, w, h);
    let (w, h) = (w as usize, h as usize);
    unsafe {
        let to = p.between.add(quarter * w * h + x);
        let picture = p.pic.output[0].cast_const();
        let taps = LUMA_TAPS.as_ptr().add(quarter & 3).cast::<i8>();
        let keep = p
            .halfway
            .add(if quarter > 0 { quarter - 1 } else { 0 } * w * h + x);
        let shift = p.pic.bit_depth[0] - 8;
        while y < end {
            let row = picture.add(y as usize * w);
            let to = to.add(y as usize * w);
            if quarter == 0 {
                *to = to_8(p, i32::from(*row.add(x)));
            } else {
                let at = |k: i32| {
                    let x = clip3(0, w as i32 - 1, x as i32 + k - 3);
                    i32::from(*row.add(x as usize))
                };
                let v = [at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)];
                let s = filtered(taps, v) >> shift;
                *keep.add(y as usize * w) = s as i16;
                *to = rounded(s);
            }
            y += 1;
        }
    }
}

/// The same between its rows, for each of the four places between its
/// columns: the twelve planes left.
///
/// # Safety
/// As [`hevc_enc_load`].
pub unsafe fn hevc_enc_between(p: &HevcEncPicture, item: u32) {
    let (w, h) = (p.pic.width[0], p.pic.height[0]);
    let of = columns(w, h).max(1);
    let plane = (item / of) as usize;
    let (x, mut y, end) = column(item % of, w, h);
    let (w, h) = (w as usize, h as usize);
    unsafe {
        let across = plane & 3;
        let taps = LUMA_TAPS.as_ptr().add((plane >> 2) + 1).cast::<i8>();
        let to = p.between.add((plane + 4) * w * h + x);
        let up = p.pic.bit_depth[0] - 8;
        let whole = p.pic.output[0].cast_const().add(x);
        let halfway = p
            .halfway
            .add(if across > 0 { across - 1 } else { 0 } * w * h + x);
        let shift = if across == 0 { up } else { 6 };
        let at = |y: i32| {
            let at = clip3(0, h as i32 - 1, y) as usize * w;
            if across == 0 {
                i32::from(*whole.add(at))
            } else {
                i32::from(*halfway.add(at))
            }
        };
        let first = y as i32 - 3;
        let mut v = [
            0,
            at(first),
            at(first + 1),
            at(first + 2),
            at(first + 3),
            at(first + 4),
            at(first + 5),
            at(first + 6),
        ];
        while y < end {
            v = [v[1], v[2], v[3], v[4], v[5], v[6], v[7], at(y as i32 + 4)];
            *to.add(y as usize * w) = rounded(filtered(taps, v) >> shift);
            y += 1;
        }
    }
}
