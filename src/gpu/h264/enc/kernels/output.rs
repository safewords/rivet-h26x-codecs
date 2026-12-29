//! What a coded picture leaves: the loop filter's commands, and the records
//! the entropy coder reads, no longer than what they hold.

use super::h264_dec::{DbMb, abs, split};
use super::{
    Coded, Enc, HAS_EDGE, HAS_LEFT, HAS_TOP, Head, IS_INTRA, K_I4, K_I8, K_I16, K_INTER, Motion,
};

/// Whether the motion on the two sides of an edge differs enough to filter
/// it (8.7.2.1): other pictures, or a whole sample either way. The two
/// lists' references are never the same picture.
#[inline(always)]
unsafe fn differ(a: *const Motion, i: usize, b: *const Motion, j: usize) -> bool {
    // SAFETY: the caller's.
    unsafe {
        let dir = (*a).dir[i & 3];
        if dir != (*b).dir[j & 3] {
            return true;
        }
        let mut l = 0;
        while l < 2 {
            if dir >> l & 1 != 0 {
                let (u, v) = ((*a).mv[i & 3][l], (*b).mv[j & 3][l]);
                if abs(i32::from(u[0]) - i32::from(v[0])) >= 4
                    || abs(i32::from(u[1]) - i32::from(v[1])) >= 4
                {
                    return true;
                }
            }
            l += 1;
        }
        false
    }
}

/// A macroblock's boundary strengths (8.7.2.1). An item a macroblock.
///
/// # Safety
/// `p` describes live buffers; the motion field and the inter macroblocks'
/// levels are done.
pub unsafe fn h264_enc_strengths(p: &Enc, item: u32) {
    let (my, mx) = split(item, p.mbw);
    let mb = item as usize;
    // SAFETY: this macroblock and its neighbours.
    unsafe {
        let m: *const Motion = p.motion[2].add(mb);
        let nz = u32::from((*p.coded.add(mb)).nz);
        let intra = (*m).dir[0] == 0;
        let mut e = [[0u16; 4]; 2];
        let mut way = 0;
        while way < 2 {
            let (exists, other) = if way == 0 {
                (mx > 0, mb.wrapping_sub(1))
            } else {
                (my > 0, mb.wrapping_sub(p.mbw as usize))
            };
            let mut k = 0;
            while k < 4 {
                if k > 0 || exists {
                    let from = if k == 0 { other } else { mb };
                    let f: *const Motion = p.motion[2].add(from);
                    let fnz = if k == 0 {
                        u32::from((*p.coded.add(from)).nz)
                    } else {
                        nz
                    };
                    let edge_intra = intra || (*f).dir[0] == 0;
                    let mut i = 0;
                    while i < 4 {
                        // The blocks at the edge: q's, then p's.
                        let before = (k + 3) & 3;
                        let (qx, qy, px, py) = if way == 0 {
                            (k, i, before, i)
                        } else {
                            (i, k, i, before)
                        };
                        let s = if edge_intra {
                            if k == 0 { 4 } else { 3 }
                        } else if nz >> (qy * 4 + qx) & 1 != 0 || fnz >> (py * 4 + px) & 1 != 0 {
                            2
                        } else if k & 1 == 0 {
                            u16::from(differ(m, (qy & 2) | (qx >> 1), f, (py & 2) | (px >> 1)))
                        } else {
                            0
                        };
                        e[way][k] |= s << (4 * i);
                        i += 1;
                    }
                }
                k += 1;
            }
            way += 1;
        }
        *p.edges.add(mb) = DbMb {
            x: mx as u16,
            y: my as u16,
            v: e[0],
            h: e[1],
            // `h264_enc_sort` knows them.
            qp: [0; 3],
            qp_left: [0; 3],
            qp_above: [0; 3],
            offset_a: 0,
            offset_b: 0,
            flags: (*p.coded.add(mb)).t8x8,
        };
        let any = |e: &[u16; 4]| e[0] | e[1] | e[2] | e[3] != 0;
        *p.marks.add(mb) = if any(&e[0]) || any(&e[1]) {
            HAS_EDGE
        } else {
            0
        } | if e[0][0] != 0 { HAS_LEFT } else { 0 }
            | if e[1][0] != 0 { HAS_TOP } else { 0 }
            | if intra { IS_INTRA } else { 0 };
    }
}

/// Gives the macroblocks that code no quantiser the one a decoder has for
/// them, the last coded before them. Items, each group in a launch of its
/// own: the rows of macroblocks, which find their last; one, which hands
/// those on; the rows again.
///
/// # Safety
/// `p` describes live buffers, all macroblocks being coded.
pub unsafe fn h264_enc_carry(p: &Enc, item: u32) {
    /// No macroblock of the row codes one.
    const NONE: u32 = 0xffff;
    // SAFETY: this item's rows.
    unsafe {
        let codes = |c: *const Coded| (*c).kind == K_I16 || (*c).cbp_luma | (*c).cbp_chroma != 0;
        if item == p.mbh {
            let mut last = p.qp as u32;
            let mut y = 0;
            while y < p.mbh {
                let row = p.rows.add(y as usize);
                let own = *row;
                *row = last;
                if own != NONE {
                    last = own;
                }
                y += 1;
            }
            return;
        }
        let again = item > p.mbh;
        let y = if again { item - p.mbh - 1 } else { item };
        let mut last = if again { *p.rows.add(y as usize) } else { NONE };
        let mut x = 0;
        while x < p.mbw {
            let c = p.coded.add((y * p.mbw + x) as usize);
            if codes(c) {
                last = (*c).qp as u32;
            } else if again {
                (*c).qp = last as i8;
            }
            x += 1;
        }
        if !again {
            *p.rows.add(y as usize) = last;
        }
    }
}

/// Puts the filter commands in the order of their levels, with the
/// quantisers on both sides of their edges.
///
/// # Safety
/// `p` describes live buffers, and `item` is a position in
/// [`Enc::edge_order`].
pub unsafe fn h264_enc_sort(p: &Enc, item: u32) {
    // SAFETY: the caller's.
    unsafe {
        let mb = *p.edge_order.add(item as usize) as usize;
        let q = |mb: usize| {
            let q = (*p.coded.add(mb)).qp;
            let c = p.qpc[(q as usize & 63) % 52];
            [q, c, c]
        };
        let mut m = *p.edges.add(mb);
        m.qp = q(mb);
        m.qp_left = q(if m.x > 0 { mb - 1 } else { mb });
        m.qp_above = q(if m.y > 0 { mb - p.mbw as usize } else { mb });
        *p.sorted.add(item as usize) = m;
    }
}

/// Where a macroblock's words go, or only how many there are.
struct Words {
    to: *mut u16,
    n: usize,
    write: bool,
}

impl Words {
    #[inline(always)]
    unsafe fn put(&mut self, v: u16) {
        if self.write {
            // SAFETY: the caller's.
            unsafe { *self.to.add(self.n) = v };
        }
        self.n += 1;
    }

    /// Which of `count` levels, `step` apart, are not zero, and those; only
    /// the ones `mask` names count.
    #[inline(always)]
    unsafe fn levels(&mut self, from: *const i16, count: usize, step: usize, mask: u32) {
        // SAFETY: the caller's.
        unsafe {
            let at = self.n;
            self.n += 1;
            let mut have = 0u32;
            let mut i = 0;
            while i < count {
                let v = *from.add(i * step);
                if v != 0 && mask >> i & 1 != 0 {
                    have |= 1 << i;
                    self.put(v as u16);
                }
                i += 1;
            }
            if self.write {
                *self.to.add(at) = have as u16;
            }
        }
    }
}

/// Writes (or counts) a macroblock's payload: vectors, modes, levels.
/// `encode::h264::device` reads it.
#[inline(always)]
unsafe fn payload(p: &Enc, mb: u32, w: &mut Words) -> Head {
    // SAFETY: this macroblock's.
    unsafe {
        let c: *const Coded = p.coded.add(mb as usize);
        let m: *const Motion = p.motion[2].add(mb as usize);
        let kind = (*c).kind;
        let dir = (*m).dir;
        let mut one = 0;
        if kind == K_INTER {
            let same = |q: usize| {
                (*m).dir[q] == (*m).dir[0]
                    && (*m).mv[q][0] == (*m).mv[0][0]
                    && (*m).mv[q][1] == (*m).mv[0][1]
            };
            one = u32::from(same(1) && same(2) && same(3));
            let mut q = 0;
            while q < if one != 0 { 1 } else { 4 } {
                let mut l = 0;
                while l < 2 {
                    if dir[q] >> l & 1 != 0 {
                        w.put((*m).mv[q][l][0] as u16);
                        w.put((*m).mv[q][l][1] as u16);
                    }
                    l += 1;
                }
                q += 1;
            }
        }
        if kind == K_I4 || kind == K_I8 {
            let mut i = 0;
            while i < 2 {
                w.put((*c).modes[i] as u16);
                w.put(((*c).modes[i] >> 16) as u16);
                i += 1;
            }
        }
        let coef: *const i16 = p.coef.add((mb * p.mb_coefs) as usize);
        let ac = if kind == K_I16 { 0xfffe } else { 0xffff };
        let mut plane = 0;
        while plane < p.luma_planes as usize {
            let from = coef.add(plane * 256);
            if kind == K_I16 {
                w.levels(from, 16, 16, 0xffff);
            }
            let mut b = 0;
            while b < 16 {
                // 8x8 blocks lie one after the other, 4x4 blocks by raster.
                let quarter = if (*c).t8x8 != 0 {
                    b >> 2
                } else {
                    (b >> 2 & 2) | (b >> 1 & 1)
                };
                if (*c).cbp_luma >> quarter & 1 != 0 {
                    w.levels(from.add(b * 16), 16, 1, ac);
                }
                b += 1;
            }
            plane += 1;
        }
        let blocks = (p.chroma_w * p.chroma_h) as usize & 15;
        if (*c).cbp_chroma != 0 {
            let mut k = 0;
            while k < 2 {
                let from = coef.add(256 + k * blocks * 16);
                w.levels(from, blocks, 16, 0xffff);
                let mut b = 0;
                while b < blocks && (*c).cbp_chroma == 2 {
                    w.levels(from.add(b * 16), 16, 1, 0xfffe);
                    b += 1;
                }
                k += 1;
            }
        }
        Head {
            bits: u32::from(kind)
                | (u32::from((*c).t8x8) & 1) << 3
                | (u32::from((*c).cbp_luma) & 15) << 4
                | (u32::from((*c).cbp_chroma) & 3) << 8
                | (u32::from((*c).mode16) & 3) << 10
                | (u32::from((*c).mode_c) & 3) << 12
                | one << 14
                | (u32::from(dir[0])
                    | u32::from(dir[1]) << 2
                    | u32::from(dir[2]) << 4
                    | u32::from(dir[3]) << 6)
                    << 16
                | (u32::from((*c).still) & 15) << 24,
            len: w.n as u16,
            qp: i16::from((*c).qp),
        }
    }
}

/// Fills in a macroblock's [`Head`].
///
/// # Safety
/// `p` describes live buffers, the picture being coded.
pub unsafe fn h264_enc_measure(p: &Enc, item: u32) {
    // SAFETY: this macroblock's.
    unsafe {
        let mut w = Words {
            to: p.words,
            n: 0,
            write: false,
        };
        *p.heads.add(item as usize) = payload(p, item, &mut w);
    }
}

/// Adds the lengths up: items are the rows of macroblocks, then, in another
/// launch, one for the rows' own.
///
/// # Safety
/// As [`h264_enc_measure`], which is done; and the rows before the last item.
pub unsafe fn h264_enc_place(p: &Enc, item: u32) {
    let mut sum = 0u32;
    // SAFETY: the caller's.
    unsafe {
        if item < p.mbh {
            let mut x = 0;
            while x < p.mbw {
                let mb = (item * p.mbw + x) as usize;
                *p.place.add(mb) = sum;
                sum += u32::from((*p.heads.add(mb)).len);
                x += 1;
            }
            *p.rows.add(item as usize) = sum;
            return;
        }
        let mut y = 0;
        while y <= p.mbh {
            let row = p.rows.add(y as usize);
            let n = if y < p.mbh { *row } else { 0 };
            *row = sum;
            sum += n;
            y += 1;
        }
    }
}

/// Writes a macroblock's payload.
///
/// # Safety
/// As [`h264_enc_place`], which is done.
pub unsafe fn h264_enc_write(p: &Enc, item: u32) {
    let (my, _) = split(item, p.mbw);
    // SAFETY: the words the lengths gave it.
    unsafe {
        let at = *p.rows.add(my as usize) + *p.place.add(item as usize);
        let mut w = Words {
            to: p.words.add(at as usize),
            n: 0,
            write: true,
        };
        payload(p, item, &mut w);
    }
}
