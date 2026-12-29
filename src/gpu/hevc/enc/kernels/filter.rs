//! The in-loop filters: edges found from the units and filtered by the
//! decoder's functions, and the choice of SAO parameters.

use super::super::hevc_dec::{
    HORIZONTAL, HevcEdge, abs, clip3, deblock_chroma, deblock_luma, hevc_sao, sign,
};
use super::{
    CBF_CELL, HevcEncMotion, HevcEncPicture, HevcEncUnit, INTRA, NO_REF, TALLY, TALLY_PARTS, WHOLE,
    cells_wide,
};

/// The unit that covers a cell, and whether luma at (`x`, `y`) in it (luma
/// samples) lies in a transform block with coefficients.
#[inline(always)]
unsafe fn side(p: &HevcEncPicture, x: usize, y: usize) -> (HevcEncUnit, bool) {
    unsafe {
        let wide = cells_wide(p);
        let u = *p.units.add((y >> 3) * wide + (x >> 3));
        let log2 = u.log2 as usize;
        let (ux, uy) = (x >> log2 << log2, y >> log2 << log2);
        let first = (uy >> 3) * wide + (ux >> 3);
        let part = if (*p.units.add(first)).shape == WHOLE {
            0
        } else {
            let half = log2 - 1;
            ((y - uy) >> half) * 2 + ((x - ux) >> half)
        };
        (u, *p.cbf.add(first * CBF_CELL + part) != 0)
    }
}

/// Whether two motions are far enough apart for a boundary strength of 1
/// (8.7.2.4).
#[inline(always)]
fn apart(p: &HevcEncPicture, a: &HevcEncMotion, b: &HevcEncMotion) -> bool {
    // The pictures referred to, by their place in the reference table.
    let refs = |m: &HevcEncMotion| {
        [
            u32::from(m.refs[0]),
            if m.refs[1] == NO_REF {
                u32::from(NO_REF)
            } else {
                u32::from(m.refs[1]) + p.refs[0]
            },
        ]
    };
    let (ra, rb) = (refs(a), refs(b));
    let far = |i: usize, j: usize| {
        let (u, v) = (
            if i == 0 { a.mv[0] } else { a.mv[1] },
            if j == 0 { b.mv[0] } else { b.mv[1] },
        );
        abs(i32::from(u.x) - i32::from(v.x)) >= 4 || abs(i32::from(u.y) - i32::from(v.y)) >= 4
    };
    let straight = ra[0] == rb[0] && ra[1] == rb[1];
    let crossed = ra[0] == rb[1] && ra[1] == rb[0];
    if !straight && !crossed {
        return true;
    }
    // An unused list has a zero vector on both sides and is never far.
    let s = !straight || far(0, 0) || far(1, 1);
    let c = !crossed || far(0, 1) || far(1, 0);
    s && c
}

/// Deblocks the left (`p.pass` 0) or the upper edge (1) of 8x8 luma samples
/// `item`, where it is one (8.7.2).
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_deblock(p: &HevcEncPicture, item: u32) {
    let wide = cells_wide(p).max(1);
    let (cx, cy) = (item as usize % wide, item as usize / wide);
    let horizontal = p.pass != 0;
    let across = if horizontal { cy } else { cx };
    if across == 0 {
        return;
    }
    unsafe {
        let u = &*p.units.add(item as usize);
        let k = u.log2 as usize - 3;
        let inside = across & ((1 << k) - 1);
        if inside != 0 {
            // Within a unit only the middle, where its transform is split.
            let first = (cy >> k << k) * wide + (cx >> k << k);
            if inside != (1 << k) >> 1 || (*p.units.add(first)).shape == WHOLE {
                return;
            }
        }
        let mut s = 0;
        while s < 2 {
            let (x, y) = if horizontal {
                (8 * cx + 4 * s, 8 * cy)
            } else {
                (8 * cx, 8 * cy + 4 * s)
            };
            let (q, q_coded) = side(p, x, y);
            let (o, o_coded) = if horizontal {
                side(p, x, y - 1)
            } else {
                side(p, x - 1, y)
            };
            let strength = if q.kind == INTRA || o.kind == INTRA {
                2
            } else {
                usize::from(q_coded || o_coded || (inside == 0 && apart(p, &q.motion, &o.motion)))
            };
            if strength > 0 {
                let mut e = HevcEdge {
                    x: x as u16,
                    y: y as u16,
                    beta: p.beta as u16,
                    tc: *p.tc.get_unchecked(strength - 1) as u16,
                    comp: 0,
                    flags: if horizontal { HORIZONTAL } else { 0 },
                    lines: 4,
                    spare: 0,
                };
                let filter = |e: &HevcEdge, comp: usize| {
                    let stride = *p.pic.width.get_unchecked(comp) as isize;
                    let at = p
                        .pic
                        .recon
                        .get_unchecked(comp)
                        .offset(e.y as isize * stride + e.x as isize);
                    let (across, along) = if horizontal { (stride, 1) } else { (1, stride) };
                    let max = (1 << *p.pic.bit_depth.get_unchecked(comp)) - 1;
                    if comp == 0 {
                        deblock_luma(e, at, across, along, max);
                    } else {
                        deblock_chroma(e, at, across, along, max);
                    }
                };
                if e.beta != 0 && e.tc != 0 {
                    filter(&e, 0);
                }
                if strength == 2 && across & 1 == 0 && p.tc[2] != 0 {
                    e.x >>= 1;
                    e.y >>= 1;
                    e.tc = p.tc[2] as u16;
                    e.lines = 2;
                    filter(&e, 1);
                    filter(&e, 2);
                }
            }
            s += 1;
        }
    }
}

/// Finishes 16x16 luma samples and their chroma: the decoder's SAO.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_sao(p: &HevcEncPicture, item: u32) {
    unsafe { hevc_sao(&p.pic, item) }
}

/// The offset of a category of `count` samples whose errors sum to `sum`
/// (made positive), and what it changes: squared error plus bits.
#[inline(always)]
fn best_offset(count: i32, sum: i32, max: i32, lambda: f32) -> (i32, f32) {
    let mut best = (0, lambda);
    if count == 0 || sum <= 0 {
        return best;
    }
    // The minimum of the squared error, and down from there.
    let mut o = clip3(0, max, (2 * sum + count) / (2 * count).max(1));
    while o > 0 {
        let gain = (count * o * o - 2 * o * sum) as f32;
        let cost = gain + lambda * (o + i32::from(o < max)) as f32;
        if cost < best.1 {
            best = (o, cost);
        }
        o -= 1;
    }
    best
}

/// What an item of [`hevc_enc_tally`] looks at: one of four edge classes, or
/// the bands.
const KINDS: u32 = 5;

/// The items of [`hevc_enc_tally`].
#[inline(always)]
#[must_use]
pub fn tally_items(p: &HevcEncPicture) -> u32 {
    let ctbs = p.pic.ctbs_wide * super::blocks(p.pic.height[0], p.pic.log2_ctb);
    ctbs * 3 * KINDS * TALLY_PARTS
}

/// Adds up the errors of the deblocked picture in a quarter of a CTB's rows,
/// in a component, by edge category of one class or by band.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_tally(p: &HevcEncPicture, item: u32) {
    let (item, part) = (item / TALLY_PARTS, item % TALLY_PARTS);
    let (item, class) = (item / KINDS, item % KINDS);
    let (ctb, comp) = (item / 3, (item % 3) as usize);
    let wide = p.pic.ctbs_wide.max(1);
    let shift = p.pic.log2_ctb - u32::from(comp != 0);
    unsafe {
        let w = *p.pic.width.get_unchecked(comp) as i32;
        let h = *p.pic.height.get_unchecked(comp) as i32;
        let x0 = ((ctb % wide) << shift) as i32;
        let rows = 1 << (shift - 2);
        let y0 = ((ctb / wide) << shift) as i32 + part as i32 * rows;
        let (x1, y1) = (clip3(0, w, x0 + (1 << shift)), clip3(0, h, y0 + rows));
        let depth = *p.pic.bit_depth.get_unchecked(comp);
        let rec = p.pic.recon.get_unchecked(comp).cast_const();
        let src = p.src.get_unchecked(comp).cast_const();
        let to = p
            .tally
            .add(item as usize * TALLY + part as usize * (TALLY / TALLY_PARTS as usize));
        if class == 4 {
            let mut bands = [[0i32; 2]; 32];
            let mut y = y0;
            while y < y1 {
                let mut x = x0;
                while x < x1 {
                    let at = (y * w + x) as usize;
                    let v = i32::from(*rec.add(at));
                    let b = bands.get_unchecked_mut(((v >> (depth - 5)) & 31) as usize);
                    b[0] += 1;
                    b[1] += i32::from(*src.add(at)) - v;
                    x += 1;
                }
                y += 1;
            }
            let mut b = 0;
            while b < 32 {
                let [count, sum] = *bands.get_unchecked(b);
                *to.add(32 + 2 * b) = count;
                *to.add(33 + 2 * b) = sum;
                b += 1;
            }
            return;
        }
        let (dx, dy) = if class == 0 {
            (1, 0)
        } else if class == 1 {
            (0, 1)
        } else if class == 2 {
            (1, 1)
        } else {
            (-1, 1)
        };
        // Samples at the picture's edge have no neighbours.
        let first = if dx != 0 && x0 == 0 { 1 } else { x0 };
        let last = if dx != 0 && x1 == w { w - 1 } else { x1 };
        let mut counts = [0i32; 4];
        let mut sums = [0i32; 4];
        let mut y = if dy != 0 && y0 == 0 { 1 } else { y0 };
        let end = if dy != 0 && y1 == h { h - 1 } else { y1 };
        let step = (dy * w + dx) as isize;
        while y < end {
            let mut x = first;
            while x < last {
                let at = (y * w + x) as isize;
                let v = i32::from(*rec.offset(at));
                let s = sign(v - i32::from(*rec.offset(at + step)))
                    + sign(v - i32::from(*rec.offset(at - step)));
                let e = i32::from(*src.offset(at)) - v;
                // -2, -1, 1 and 2, each in a register of its own.
                let of = |k: i32| i32::from(s == k);
                let of = [of(-2), of(-1), of(1), of(2)];
                counts[0] += of[0];
                counts[1] += of[1];
                counts[2] += of[2];
                counts[3] += of[3];
                sums[0] += of[0] * e;
                sums[1] += of[1] * e;
                sums[2] += of[2] * e;
                sums[3] += of[3] * e;
                x += 1;
            }
            y += 1;
        }
        let to = to.add(8 * class as usize);
        *to = counts[0];
        *to.add(1) = sums[0];
        *to.add(2) = counts[1];
        *to.add(3) = sums[1];
        *to.add(4) = counts[2];
        *to.add(5) = sums[2];
        *to.add(6) = counts[3];
        *to.add(7) = sums[3];
    }
}

/// Chooses the SAO parameters of a CTB, luma's (the first half of the items)
/// or chroma's, from the deblocked picture and the source.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_measure(p: &HevcEncPicture, item: u32) {
    unsafe {
        let log2 = p.pic.log2_ctb;
        let wide = p.pic.ctbs_wide.max(1);
        let high = super::blocks(p.pic.height[0], log2);
        let chroma = item >= wide * high;
        let ctb = if chroma { item - wide * high } else { item };
        let (cx, cy) = (ctb % wide, ctb / wide);
        let out = p.sao.add(ctb as usize);
        let max = {
            let d = p.pic.bit_depth[0];
            (1 << (if d < 10 { d } else { 10 } - 5)) - 1
        };
        let first = usize::from(chroma);
        let parts = 1 + usize::from(chroma);
        // Of the edge classes: the costs, and each component's offsets.
        let mut edge_cost = [p.lambda_sao * 4.0; 4];
        let mut edge = [[[0i16; 4]; 4]; 2];
        let mut band_cost = p.lambda_sao * 2.0;
        let mut band = [([0i16; 4], 0u8); 2];
        let mut part = 0;
        while part < parts {
            let comp = first + part;
            let mut counts = [[0i32; 4]; 4];
            let mut sums = [[0i32; 4]; 4];
            let mut bands = [(0i32, 0i32); 32];
            let mut of = p.tally.add((ctb as usize * 3 + comp) * TALLY).cast_const();
            let mut i = 0;
            while i < TALLY_PARTS {
                let mut k = 0;
                while k < 16 {
                    *counts.get_unchecked_mut(k >> 2).get_unchecked_mut(k & 3) += *of.add(2 * k);
                    *sums.get_unchecked_mut(k >> 2).get_unchecked_mut(k & 3) += *of.add(2 * k + 1);
                    k += 1;
                }
                of = of.add(32);
                let mut k = 0;
                while k < 32 {
                    let b = bands.get_unchecked_mut(k);
                    b.0 += *of.add(2 * k);
                    b.1 += *of.add(2 * k + 1);
                    k += 1;
                }
                of = of.add(64);
                i += 1;
            }
            let offsets = edge.get_unchecked_mut(part);
            let mut class = 0;
            while class < 4 {
                let mut k = 0;
                while k < 4 {
                    // Dips are filled and peaks cut, never the reverse.
                    let up = if k < 2 { 1 } else { -1 };
                    let (o, c) = best_offset(
                        *counts.get_unchecked(class).get_unchecked(k),
                        up * *sums.get_unchecked(class).get_unchecked(k),
                        max,
                        p.lambda_sao,
                    );
                    *offsets.get_unchecked_mut(class).get_unchecked_mut(k) = (up * o) as i16;
                    *edge_cost.get_unchecked_mut(class) += c;
                    k += 1;
                }
                class += 1;
            }
            // Four bands in a row.
            let of = |b: usize| {
                let (count, sum) = *bands.get_unchecked(b);
                let (o, c) = best_offset(count, abs(sum), max, p.lambda_sao);
                let sign_bit = if o != 0 { p.lambda_sao } else { 0.0 };
                (if sum < 0 { -o } else { o }, c + sign_bit)
            };
            let mut best = (f32::MAX, 0usize);
            let mut b = 0;
            while b <= 28 {
                let c = of(b).1 + of(b + 1).1 + of(b + 2).1 + of(b + 3).1;
                if c < best.0 {
                    best = (c, b);
                }
                b += 1;
            }
            band_cost += best.0 + 5.0 * p.lambda_sao;
            let o = |k: usize| of(best.1 + k).0 as i16;
            *band.get_unchecked_mut(part) = ([o(0), o(1), o(2), o(3)], best.1 as u8);
            part += 1;
        }
        let mut best = 0.0;
        let (mut kind, mut class) = (0u8, 0u8);
        let mut c = 0;
        while c < 4 {
            if *edge_cost.get_unchecked(c) < best {
                best = *edge_cost.get_unchecked(c);
                (kind, class) = (2, c as u8);
            }
            c += 1;
        }
        if band_cost < best {
            kind = 1;
        }
        let mut part = 0;
        while part < parts {
            let comp = first + part;
            let (offsets, at) = if kind == 1 {
                *band.get_unchecked(part)
            } else if kind == 2 {
                (
                    *edge.get_unchecked(part).get_unchecked(class as usize),
                    class,
                )
            } else {
                ([0; 4], 0)
            };
            *(*out).kind.get_unchecked_mut(comp) = kind;
            *(*out).class.get_unchecked_mut(comp) = at;
            *(*out).offsets.get_unchecked_mut(comp) = offsets;
            part += 1;
        }
        if !chroma {
            // Every CTB around that there is.
            let mut usable = 0u16;
            let mut i = 0;
            while i < 9 {
                let (x, y) = (cx as i32 + i % 3 - 1, cy as i32 + i / 3 - 1);
                if x >= 0 && y >= 0 && x < wide as i32 && y < high as i32 {
                    usable |= 1 << i;
                }
                i += 1;
            }
            (*out).usable = usable;
        }
    }
}
