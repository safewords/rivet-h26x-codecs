//! What comes back from the device, held to what its kernels can make.
//!
//! The CPU orders and uploads the intra blocks by the units it reads back,
//! and the writers index by them and by the levels: a card with a fault must
//! not turn into a launch outside its buffers, or a panic. Everything is
//! checked once, where it arrives; what passes is legal syntax, though it may
//! still not be what the device meant.

use super::gpu::{Tail, cell_of, chroma_mode};
use super::kernels::transform::{SCANS, scan_of};
use super::kernels::{
    HevcEncUnit, HevcEncVector, INTER, INTRA, LONGEST, NO_REF, NXN, PACKED_QUARTERS, QUARTERS,
    WHOLE, group_words,
};
use super::syntax::transform_log2;
use crate::gpu::device::{DeviceError, DeviceResult};
use crate::gpu::hevc::kernels::HevcSao;

fn wrong(what: &str) -> DeviceError {
    DeviceError(format!("it gave back {what} no kernel makes"))
}

/// The coding units of a picture `wide` x `high` cells of 8x8, in CTBs of
/// `1 << log2_ctb`, with `refs` pictures per list: they tile it, each inside
/// one CTB, and say what `hevc_enc_spread` and `hevc_enc_adopt` can.
pub(super) fn units(
    units: &[HevcEncUnit],
    (wide, high): (usize, usize),
    log2_ctb: u32,
    refs: [u32; 2],
) -> DeviceResult<()> {
    if units.len() != wide * high {
        return Err(wrong("units"));
    }
    let side = 1usize << (log2_ctb - 3);
    for cy in (0..high).step_by(side) {
        for cx in (0..wide).step_by(side) {
            let mut z = 0;
            while z < side * side {
                let (dx, dy) = cell_of(z as u32);
                let (x, y) = (cx + dx as usize, cy + dy as usize);
                if x >= wide || y >= high {
                    z += 1;
                    continue;
                }
                let u = &units[y * wide + x];
                if !(3..=log2_ctb).contains(&u.log2.into()) || !unit(u, refs) {
                    return Err(wrong("a unit"));
                }
                let n = 1usize << (u.log2 - 3);
                let fits = z % (n * n) == 0 && x + n <= wide && y + n <= high;
                if !fits || (y..y + n).any(|y| units[y * wide + x..][..n].iter().any(|v| v != u)) {
                    return Err(wrong("a tree of units"));
                }
                z += n * n;
            }
        }
    }
    Ok(())
}

/// Whether a unit of a size there is makes sense by itself.
fn unit(u: &HevcEncUnit, refs: [u32; 2]) -> bool {
    let list = |l: usize| {
        let (r, mv) = (u.motion.refs[l], u.motion.mv[l]);
        if r == NO_REF {
            mv == HevcEncVector::default()
        } else {
            u32::from(r) < refs[l]
                && mv.x.unsigned_abs() <= LONGEST
                && mv.y.unsigned_abs() <= LONGEST
        }
    };
    let moves = u.motion.refs != [NO_REF; 2];
    list(0)
        && list(1)
        && u.chroma == 4
        && u.modes.iter().all(|m| *m <= 34)
        && match u.kind {
            INTER => moves && u.shape == WHOLE,
            INTRA => {
                !moves
                    && match u.shape {
                        WHOLE => true,
                        QUARTERS => u.log2 > 3,
                        NXN => u.log2 == 3,
                        _ => false,
                    }
            }
            _ => false,
        }
}

/// SAO parameters that `hevc_enc_measure` can choose.
pub(super) fn sao(sao: &[HevcSao], bit_depth: u32) -> DeviceResult<()> {
    let max = (1i16 << (bit_depth.min(10) - 5)) - 1;
    let small = -max..=max;
    let good = |s: &HevcSao| {
        // Chroma's components share the kind, and an edge's class.
        s.kind[1] == s.kind[2]
            && (s.kind[1] != 2 || s.class[1] == s.class[2])
            && (0..3).all(|c| match s.kind[c] {
                0 => true,
                1 => s.class[c] < 32 && s.offsets[c].iter().all(|o| small.contains(o)),
                2 => {
                    let [a, b, c4, d] = s.offsets[c];
                    let (up, down) = (0..=max, -max..=0);
                    s.class[c] < 4
                        && up.contains(&a)
                        && up.contains(&b)
                        && down.contains(&c4)
                        && down.contains(&d)
                }
                _ => false,
            })
    };
    if sao.iter().all(good) {
        Ok(())
    } else {
        Err(wrong("SAO parameters"))
    }
}

/// The packed levels, CTB by CTB: each holds the words its units (which
/// [`units`] has passed) say and no others, and every block flagged as coded
/// has levels that can be written, their hidden signs right.
pub(super) fn words(
    units: &[HevcEncUnit],
    tail: &Tail,
    (wide, high): (usize, usize),
    log2_ctb: u32,
) -> DeviceResult<()> {
    let side = 1usize << (log2_ctb - 3);
    let mut starts = tail.first.iter().map(|f| *f as usize);
    let mut at = 0;
    for cy in (0..high).step_by(side) {
        for cx in (0..wide).step_by(side) {
            if starts.next() != Some(at) {
                return Err(wrong("places of levels"));
            }
            let mut z = 0;
            while z < side * side {
                let (dx, dy) = cell_of(z as u32);
                let (x, y) = (cx + dx as usize, cy + dy as usize);
                if x >= wide || y >= high {
                    z += 1;
                    continue;
                }
                let u = &units[y * wide + x];
                at = unit_words(u, &tail.words, at).ok_or_else(|| wrong("levels"))?;
                z += 1 << (2 * (u.log2 - 3));
            }
        }
    }
    if at == tail.words.len() && starts.next().is_none() {
        Ok(())
    } else {
        Err(wrong("a number of levels"))
    }
}

/// Where the words of a unit that begin at `at` end, if they are right.
fn unit_words(u: &HevcEncUnit, words: &[u16], mut at: usize) -> Option<usize> {
    let mut next = || {
        at += 1;
        words.get(at - 1).copied()
    };
    let head = next()?;
    if head >= 2 * PACKED_QUARTERS {
        return None;
    }
    let mut u = *u;
    let quarters = head & PACKED_QUARTERS != 0;
    if u.kind == INTRA {
        let mut pair = |chroma: u16| {
            let v = next()?;
            let modes = [v & 63, v >> 6 & 63];
            let good = modes.iter().all(|m| *m <= 34) && v >> 12 <= chroma;
            good.then_some((modes.map(|m| m as u8), (v >> 12) as u8))
        };
        let (modes, chroma) = pair(4)?;
        u.modes[..2].copy_from_slice(&modes);
        u.chroma = chroma;
        if u.shape == NXN {
            u.modes[2..].copy_from_slice(&pair(0)?.0);
        }
        if quarters != (u.shape == QUARTERS) {
            return None;
        }
    }
    for comp in 0..3 {
        let log2 = transform_log2(&u, head, comp);
        // How many blocks the component has.
        let whole = u32::from(u.log2) - u32::from(comp != 0);
        let count = 1usize << (2 * (whole - log2));
        let flags = head >> (4 * comp) & 15;
        if count < 4 && flags > 1 {
            return None;
        }
        for i in (0..4).filter(|i| flags >> i & 1 != 0) {
            let mode = match (u.kind, comp) {
                (INTER, _) => 1,
                (_, 0) => u.modes[if u.shape == NXN { i } else { 0 }],
                _ => chroma_mode(&u),
            };
            block_words(log2, scan_of(comp, log2, mode), &mut next)?;
        }
    }
    Some(at)
}

/// The levels of 4x4 coefficients, by raster position there.
#[derive(Clone, Copy, Default)]
struct Group {
    some: u16,
    negative: u16,
    odd: bool,
}

/// Reads a transform block's words: runs of 16 levels there are, none of
/// them empty.
fn block_words(log2: u32, scan: u32, next: &mut impl FnMut() -> Option<u16>) -> Option<()> {
    let runs = 1usize << (2 * log2 - 4);
    let mut coded = 0u64;
    for w in 0..group_words(log2) {
        coded |= u64::from(next()?) << (16 * w);
    }
    if coded == 0 || runs < 64 && coded >> runs != 0 {
        return None;
    }
    let mut groups = [Group::default(); 64];
    while coded != 0 {
        let run = coded.trailing_zeros() as usize;
        coded &= coded - 1;
        let mut mask = next()?;
        if mask == 0 {
            return None;
        }
        while mask != 0 {
            let at = 16 * run + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let level = next()? as i16;
            if level == 0 {
                return None;
            }
            let (x, y) = (at & ((1 << log2) - 1), at >> log2);
            let g = &mut groups[(y >> 2 << (log2 - 2)) + (x >> 2)];
            let bit = 1 << (4 * (y & 3) + (x & 3));
            g.some |= bit;
            g.negative |= if level < 0 { bit } else { 0 };
            g.odd ^= level & 1 != 0;
        }
    }
    let good = |g: &Group| g.some == 0 || hidden_sign_is_right(*g, scan);
    groups[..runs].iter().all(good).then_some(())
}

/// The sign the writer leaves out has to be what a decoder makes of the
/// parity of the levels (7.4.9.11).
fn hidden_sign_is_right(g: Group, scan: u32) -> bool {
    let order = SCANS[scan as usize];
    let place = |i: u32| 1u16 << (order >> (4 * i) & 15);
    let mut there = (0..16).filter(|i| g.some & place(*i) != 0);
    let first = there.next().unwrap_or(0);
    let last = there.next_back().unwrap_or(first);
    last - first < 4 || g.odd == (g.negative & place(first) != 0)
}
