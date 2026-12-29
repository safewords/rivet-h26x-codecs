//! The levels as the CPU gets them: only what is not zero, CTB after CTB.
//!
//! Per coding unit, in decoding order: a word with its coded block flags
//! (four per component, luma's lowest) and [`PACKED_QUARTERS`]; for an intra
//! unit a word with its first two luma modes, six bits each, and
//! `intra_chroma_pred_mode`, and for [`NXN`] one with the other two; then its
//! transform blocks that have any, luma's, Cb's, Cr's. A transform block is
//! words that say which of its groups of 16 coefficients, in raster order,
//! have any; then, for each of those, a word that says which of the 16, and
//! their values.

use super::{CBF_CELL, HevcEncPicture, INTRA, NXN, QUARTERS, WHOLE, cells_wide, place};

/// In a coding unit's first word: its transform is in quarters.
pub const PACKED_QUARTERS: u16 = 1 << 12;

/// The words that say which groups of a transform block of `1 << log2` have
/// coefficients.
#[inline(always)]
pub(crate) fn group_words(log2: u32) -> u32 {
    if log2 == 5 { 4 } else { 1 }
}

/// The words of a transform block, handed to `put` one after the other.
#[inline(always)]
unsafe fn block_words(levels: *const i16, log2: u32, put: &mut impl FnMut(u16)) {
    let groups = 1usize << (2 * log2 - 4);
    let mask = |g: usize| {
        let mut m = 0u16;
        let mut i = 0;
        while i < 16 {
            m |= u16::from(unsafe { *levels.add(16 * g + i) } != 0) << i;
            i += 1;
        }
        m
    };
    let mut w = 0;
    while w < group_words(log2) as usize {
        let mut which = 0u16;
        let mut i = 0;
        while i < 16 && 16 * w + i < groups {
            which |= u16::from(mask(16 * w + i) != 0) << i;
            i += 1;
        }
        put(which);
        w += 1;
    }
    let mut g = 0;
    while g < groups {
        let m = mask(g);
        if m != 0 {
            put(m);
            let mut i = 0;
            while i < 16 {
                if (m >> i) & 1 != 0 {
                    put(unsafe { *levels.add(16 * g + i) } as u16);
                }
                i += 1;
            }
        }
        g += 1;
    }
}

/// The words of CTB `ctb`.
#[inline(always)]
unsafe fn ctb_words(p: &HevcEncPicture, ctb: u32, put: &mut impl FnMut(u16)) {
    let log2_ctb = p.pic.log2_ctb;
    let wide = p.pic.ctbs_wide.max(1);
    let (x0, y0) = ((ctb % wide) << log2_ctb, (ctb / wide) << log2_ctb);
    let cells = 1 << (2 * (log2_ctb - 3));
    let mut z = 0u32;
    while z < cells {
        // The cell's place from its z-order.
        let (dx, dy) = ((z & 1) | (z >> 1 & 2), (z >> 1 & 1) | (z >> 2 & 2));
        let (x, y) = (x0 + 8 * dx, y0 + 8 * dy);
        if x >= p.pic.width[0] || y >= p.pic.height[0] {
            z += 1;
            continue;
        }
        unsafe {
            let cell = (y >> 3) as usize * cells_wide(p) + (x >> 3) as usize;
            let u = &*p.units.add(cell);
            let log2 = u32::from(u.log2);
            let cbf = p.cbf.add(cell * CBF_CELL);
            let mut head = 0u16;
            let mut i = 0;
            while i < CBF_CELL {
                head |= u16::from(*cbf.add(i) != 0) << i;
                i += 1;
            }
            put(head
                | if u.shape == QUARTERS {
                    PACKED_QUARTERS
                } else {
                    0
                });
            if u.kind == INTRA {
                let (a, b, c, d) = (u.modes[0], u.modes[1], u.modes[2], u.modes[3]);
                put(u16::from(a) | u16::from(b) << 6 | u16::from(u.chroma) << 12);
                if u.shape == NXN {
                    put(u16::from(c) | u16::from(d) << 6);
                }
            }
            let at = place(log2_ctb, p.pic.ctbs_wide, x, y) as usize;
            let mut comp = 0;
            while comp < 3 {
                let split = u32::from(if comp == 0 {
                    u.shape != WHOLE
                } else {
                    u.shape != WHOLE && u.shape != NXN && log2 > 3
                });
                let size = log2 - split - u32::from(comp != 0);
                let at = at >> if comp == 0 { 0 } else { 2 };
                let mut i = 0;
                while i < 4 {
                    if (head >> (4 * comp + i)) & 1 != 0 {
                        let from = (*p.levels.get_unchecked(comp)).add(at + (i << (2 * size)));
                        block_words(from, size, put);
                    }
                    i += 1;
                }
                comp += 1;
            }
            z += 1 << (2 * (log2 - 3));
        }
    }
}

/// Counts the words of CTB `item`.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_count(p: &HevcEncPicture, item: u32) {
    let mut n = 0u32;
    unsafe {
        ctb_words(p, item, &mut |_| n += 1);
        *p.offsets.add(item as usize) = n;
    }
}

/// Turns the lengths of CTB row `item` into places in the row, and leaves
/// the row's length.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_place(p: &HevcEncPicture, item: u32) {
    let wide = p.pic.ctbs_wide;
    let high = super::blocks(p.pic.height[0], p.pic.log2_ctb);
    let mut sum = 0;
    let mut x = 0;
    while x < wide {
        unsafe {
            let at = p.offsets.add((item * wide + x) as usize);
            let n = *at;
            *at = sum;
            sum += n;
        }
        x += 1;
    }
    unsafe { *p.offsets.add((wide * high + item) as usize) = sum };
}

/// The one item: the rows' lengths into places, and the whole length.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_total(p: &HevcEncPicture, _item: u32) {
    let high = super::blocks(p.pic.height[0], p.pic.log2_ctb);
    let mut sum = 0;
    let mut y = 0;
    while y <= high {
        unsafe {
            let at = p.offsets.add((p.pic.ctbs_wide * high + y) as usize);
            let n = *at;
            *at = sum;
            if y < high {
                sum += n;
            }
        }
        y += 1;
    }
}

/// Writes the words of CTB `item` in their place.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_pack(p: &HevcEncPicture, item: u32) {
    let wide = p.pic.ctbs_wide.max(1);
    let high = super::blocks(p.pic.height[0], p.pic.log2_ctb);
    unsafe {
        let row = *p.offsets.add((wide * high + item / wide) as usize);
        let first = row + *p.offsets.add(item as usize);
        let mut to = p.packed.add(first as usize);
        ctb_words(p, item, &mut |v| {
            *to = v;
            to = to.add(1);
        });
    }
}
