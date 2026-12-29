//! Which units the picture is made of: every size's cost, the cheapest
//! tree, and motion that neighbours can share.

use super::cost::same_motion;
use super::motion::{
    MERGE_BITS, NEVER, SKIP_BITS, beside, motion_bits, motion_satd, prediction, still, sum_satd,
    sum_squares, tile_squares,
};
use super::transform::settle;
use super::trial::trial;
use super::{
    Block, HevcEncMotion, HevcEncPicture, HevcEncSkip, HevcEncUnit, HevcEncVector, INTER, INTRA,
    NO_REF, SPLIT, WHOLE, block, block_of_all, blocks, cells, cells_wide, decoded_before,
    every_tile, tile_of_all,
};

/// The motions a block may be left with: its own, the one to its left, the
/// one above, none.
const SKIPS: usize = 4;

#[inline(always)]
unsafe fn skip_candidate(p: &HevcEncPicture, b: &Block, c: usize) -> Option<HevcEncMotion> {
    unsafe {
        match c {
            0 => beside(p, b, 0, 0),
            1 => beside(p, b, -1, 0),
            2 => beside(p, b, 0, -1),
            _ => Some(still(p)),
        }
    }
}

/// The squared error of 8x8 samples of a block, of every size, for each
/// motion that [`hevc_enc_skip`] weighs.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_skip_tiles(p: &HevcEncPicture, item: u32) {
    let (b, _, at) = tile_of_all(p, item);
    if !b.whole(p) {
        return;
    }
    unsafe {
        let all = every_tile(p) as usize;
        let mut c = 0;
        while c < SKIPS {
            if let Some(m) = skip_candidate(p, &b, c) {
                *p.squares.add(c * all + item as usize) = tile_squares(p, at, &prediction(p, &m));
            }
            c += 1;
        }
    }
}

/// Finds the best way to leave a block without a residual, and what its own
/// motion takes to say.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_skip(p: &HevcEncPicture, item: u32) {
    let Some(b) = block_of_all(p, item) else {
        return;
    };
    if !b.whole(p) {
        return;
    }
    unsafe {
        let near = [beside(p, &b, -1, 0), beside(p, &b, 0, -1)];
        let still = still(p);
        let n = cells(p) as usize;
        let mut out = HevcEncSkip {
            motion: still,
            cost: NEVER,
            bits: 0.0,
        };
        let mut c = 0;
        while c < SKIPS {
            if let Some(m) = skip_candidate(p, &b, c) {
                let like = |q: Option<HevcEncMotion>| q.is_some_and(|q| same_motion(&q, &m));
                let named = like(near[0]) || like(near[1]) || same_motion(&m, &still);
                let (bits, skipped) = if named {
                    (MERGE_BITS, SKIP_BITS)
                } else {
                    let b = motion_bits(p, &m, near);
                    (b, b + 1.0)
                };
                let row = c * (p.pic.log2_ctb - 2) as usize + b.k;
                let cost = sum_squares(p, &b, row, n) + p.lambda * skipped;
                if cost < out.cost {
                    out.cost = cost;
                    out.motion = m;
                }
                if c == 0 {
                    out.bits = bits + 2.0;
                }
            }
            c += 1;
        }
        *(*p.skip.get_unchecked(b.k)).add(b.index) = out;
    }
}

/// What a block costs, and with which motion: left with the best motion for
/// that, or with its own and the residual that was tried.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_try_inter(p: &HevcEncPicture, item: u32) {
    let Some(b) = block_of_all(p, item) else {
        return;
    };
    unsafe {
        let cost = (*p.inter.get_unchecked(b.k)).add(b.index);
        if !b.whole(p) {
            *cost = NEVER;
            return;
        }
        let skip = *(*p.skip.get_unchecked(b.k)).add(b.index);
        let c = settle(p, &trial(p, b.k + 1, b.index, false));
        let coded = c.cost + p.lambda * skip.bits;
        if c.coded && coded < skip.cost {
            *cost = coded;
        } else {
            *cost = skip.cost;
            *(*p.motion.get_unchecked(b.k)).add(b.index) = skip.motion;
        }
    }
}

/// The bits that tell an intra unit from an inter one.
const INTRA_BITS: f32 = 8.0;
/// The bits of coding an area in four units rather than one, beyond theirs:
/// the flag, and that four rarely share what one would.
const FOUR_BITS: f32 = 5.0;

/// Chooses the cheapest way to code the area of block `item` of
/// `1 << p.log2`: as a unit, inter or intra, or in four.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_decide(p: &HevcEncPicture, item: u32) {
    let log2 = p.log2;
    let k = (log2 - 3) as usize;
    let (w, h) = (p.pic.width[0], p.pic.height[0]);
    let wide = blocks(w, log2).max(1);
    let (bx, by) = (item % wide, item / wide);
    let whole = (bx + 1) << log2 <= w && (by + 1) << log2 <= h;
    unsafe {
        let mut best = NEVER;
        let mut choice = SPLIT;
        if whole {
            best = (*(*p.guess.get_unchecked(k)).add(item as usize)).cost;
            choice = INTRA;
            if p.refs[0] > 0 {
                best += p.lambda * INTRA_BITS;
                let inter = *(*p.inter.get_unchecked(k)).add(item as usize);
                if inter <= best {
                    best = inter;
                    choice = INTER;
                }
            }
        }
        if k > 0 {
            let below = *p.best.get_unchecked(k - 1);
            let (cw, ch) = (blocks(w, log2 - 1), blocks(h, log2 - 1));
            let mut sum = p.lambda * if whole { FOUR_BITS } else { 0.0 };
            let mut i = 0;
            while i < 4 {
                let (x, y) = (2 * bx + (i & 1), 2 * by + (i >> 1));
                if x < cw && y < ch {
                    sum += *below.add((y * cw + x) as usize);
                }
                i += 1;
            }
            if !whole || sum < best {
                best = sum;
                choice = SPLIT;
            }
        }
        *(*p.best.get_unchecked(k)).add(item as usize) = best;
        *(*p.choice.get_unchecked(k)).add(item as usize) = choice;
    }
}

/// Writes down the unit that covers 8x8 luma samples `item`.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_spread(p: &HevcEncPicture, item: u32) {
    let wide = (cells_wide(p) as u32).max(1);
    let (cx, cy) = (item % wide, item / wide);
    unsafe {
        let mut log2 = p.pic.log2_ctb;
        let (k, block) = loop {
            let k = (log2 - 3) as usize;
            let b = (cy >> k) * blocks(p.pic.width[0], log2) + (cx >> k);
            if k == 0 || *(*p.choice.get_unchecked(k)).add(b as usize) != SPLIT {
                break (k, b as usize);
            }
            log2 -= 1;
        };
        let kind = *(*p.choice.get_unchecked(k)).add(block);
        *p.units.add(item as usize) = if kind == INTER {
            HevcEncUnit {
                motion: *(*p.motion.get_unchecked(k)).add(block),
                log2: log2 as u8,
                kind,
                modes: [1; 4],
                shape: WHOLE,
                chroma: 4,
            }
        } else {
            let g = &*(*p.guess.get_unchecked(k)).add(block);
            HevcEncUnit {
                motion: HevcEncMotion {
                    mv: [HevcEncVector { x: 0, y: 0 }; 2],
                    refs: [NO_REF; 2],
                },
                log2: log2 as u8,
                kind,
                modes: g.modes,
                shape: g.shape,
                chroma: g.chroma,
            }
        };
    }
}

/// The motions the unit of a cell may take over (8.5.3.2.3): of what is
/// decoded before it and touches it, or none; its own first.
struct Merge {
    b: Block,
    own: HevcEncMotion,
    near: [Option<HevcEncMotion>; 5],
    still: HevcEncMotion,
}

/// How many there are.
const MERGES: usize = 7;

/// Those of the unit that covers `cell`, if it is an inter one of colour
/// `p.pass`.
#[inline(always)]
unsafe fn merges(p: &HevcEncPicture, cell: u32) -> Option<Merge> {
    let wide = (cells_wide(p) as u32).max(1);
    unsafe {
        let u = &*p.units.add(cell as usize);
        if u.kind != INTER {
            return None;
        }
        let log2 = u32::from(u.log2);
        let b = block(
            p,
            log2,
            (cell % wide) >> (log2 - 3),
            (cell / wide) >> (log2 - 3),
        );
        if (b.bx + b.by) & 1 != p.pass {
            return None;
        }
        let (x, y, n) = (b.x as i32, b.y as i32, 1i32 << log2);
        let size = (p.pic.width[0] as i32, p.pic.height[0] as i32);
        let near = |xn: i32, yn: i32| -> Option<HevcEncMotion> {
            if !decoded_before(p.pic.log2_ctb, size, x, y, xn, yn) {
                return None;
            }
            let q = &*p.units.add((yn as u32 / 8 * wide + xn as u32 / 8) as usize);
            if q.kind == INTER {
                Some(q.motion)
            } else {
                None
            }
        };
        Some(Merge {
            b,
            own: u.motion,
            near: [
                near(x - 1, y + n - 1),
                near(x + n - 1, y - 1),
                near(x + n, y - 1),
                near(x - 1, y + n),
                near(x - 1, y - 1),
            ],
            still: still(p),
        })
    }
}

impl Merge {
    #[inline(always)]
    fn candidate(&self, c: usize) -> Option<HevcEncMotion> {
        match c {
            0 => Some(self.own),
            1 => self.near[0],
            2 => self.near[1],
            3 => self.near[2],
            4 => self.near[3],
            5 => self.near[4],
            _ => Some(self.still),
        }
    }

    /// Whether naming a neighbour says `m`.
    #[inline(always)]
    fn named(&self, m: &HevcEncMotion) -> bool {
        let like = |q: Option<HevcEncMotion>| q.is_some_and(|q| same_motion(&q, m));
        like(self.near[0])
            || like(self.near[1])
            || like(self.near[2])
            || like(self.near[3])
            || like(self.near[4])
            || same_motion(&self.still, m)
    }
}

/// What 8x8 samples of a unit differ by for each motion that
/// [`hevc_enc_propose`] weighs.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_propose_tiles(p: &HevcEncPicture, item: u32) {
    let wide = (cells_wide(p) as u32).max(1);
    let at = (8 * (item % wide), 8 * (item / wide));
    unsafe {
        let Some(u) = merges(p, item) else {
            return;
        };
        let n = cells(p) as usize;
        let mut c = 0;
        while c < MERGES {
            if let Some(m) = u.candidate(c)
                && (c == 0 || !same_motion(&m, &u.own))
            {
                let to = c * n + item as usize;
                *p.satd.add(to) = motion_satd(p, at, &m);
                *p.squares.add(to) = tile_squares(p, at, &prediction(p, &m));
            }
            c += 1;
        }
    }
}

/// For the unit that begins at 8x8 luma samples `item`, if it has the colour
/// `p.pass`: the motion of a neighbour it could merge with, where that is
/// the better choice, else its own.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_propose(p: &HevcEncPicture, item: u32) {
    let wide = (cells_wide(p) as u32).max(1);
    unsafe {
        let u = &*p.units.add(item as usize);
        let m = (1u32 << (u.log2 - 3)) - 1;
        if (item % wide) & m != 0 || (item / wide) & m != 0 || u.kind != INTER {
            return;
        }
        let next = p.next.add(item as usize);
        *next = u.motion;
        let Some(u) = merges(p, item) else {
            return;
        };
        let n = cells(p) as usize;
        let mut best = (NEVER, u.own);
        // The best that needs no more than its name.
        let at = (*p.inter.get_unchecked(u.b.k)).add(u.b.index);
        let (mut skipped, mut skip) = (*at, None);
        let mut c = 0;
        while c < MERGES {
            if let Some(m) = u.candidate(c)
                && (c == 0 || !same_motion(&m, &u.own))
            {
                let bits = if u.named(&m) {
                    MERGE_BITS
                } else {
                    motion_bits(p, &m, [u.near[0], u.near[1]])
                };
                let cost = sum_satd(p, &u.b, c, n) + p.lambda_satd * bits;
                if cost < best.0 {
                    best = (cost, m);
                }
                if c > 0 {
                    let squares = sum_squares(p, &u.b, c, n) + p.lambda * (SKIP_BITS + 0.5);
                    if squares < skipped {
                        skipped = squares;
                        skip = Some(m);
                    }
                }
            }
            c += 1;
        }
        if let Some(m) = skip {
            *at = skipped;
            best.1 = m;
        }
        *next = best.1;
    }
}

/// Takes over what [`hevc_enc_propose`] found, for 8x8 luma samples `item`.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_adopt(p: &HevcEncPicture, item: u32) {
    let wide = cells_wide(p).max(1);
    let (cx, cy) = (item as usize % wide, item as usize / wide);
    unsafe {
        let u = &mut *p.units.add(item as usize);
        if u.kind == INTER {
            let k = u.log2 as usize - 3;
            u.motion = *p.next.add((cy >> k << k) * wide + (cx >> k << k));
        }
    }
}
