//! Streams whose headers are right and whose slice data is random bits.
//!
//! An arithmetic decoder turns random bits into symbols of about the
//! probabilities its contexts expect, and a variable-length one into short
//! codes; either way they are macroblocks, of every type, until one is not
//! allowed where it stands. The next slice then starts at that macroblock.
//! So a few thousand random slices cover pictures in every tool the
//! headers switch on, most of which this crate's encoder never writes.

use super::{Rng, check_planes, used};
use crate::bitwriter::BitWriter;
use crate::h264::H264Decoder;
use crate::h264::decoder::MB_DONE;
use crate::nal::escape_rbsp;

/// What the parameter sets say.
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "tools of a made-up stream, switched one by one"
)]
struct Shape {
    /// In macroblocks; the height is the frame's.
    mbs: (u32, u32),
    /// `chroma_format_idc`.
    chroma: u32,
    separate: bool,
    depth: (u32, u32),
    cabac: bool,
    t8x8: bool,
    /// `frame_mbs_only_flag` 0, and whether frames are MBAFF.
    interlaced: bool,
    mbaff: bool,
    bypass: bool,
    scaling: bool,
    constrained: bool,
    /// `weighted_pred_flag` and `weighted_bipred_idc`.
    weights: (bool, u32),
    /// Slice groups: how many, and the map's type.
    groups: Option<(u32, u32)>,
    /// Extended profile: SP and SI slices, data partitioning.
    extended: bool,
    /// Decode macroblocks again now and then, in pictures that are no
    /// reference and with the filter off: the software filters and pads a
    /// row when it has counted enough macroblocks of it.
    twice: bool,
}

impl Default for Shape {
    fn default() -> Self {
        Shape {
            mbs: (5, 4),
            chroma: 1,
            separate: false,
            depth: (8, 8),
            cabac: true,
            t8x8: true,
            interlaced: false,
            mbaff: false,
            bypass: false,
            scaling: false,
            constrained: false,
            weights: (false, 0),
            groups: None,
            extended: false,
            twice: false,
        }
    }
}

fn nal(kind: u8, ref_idc: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut n = vec![ref_idc << 5 | kind];
    n.extend(escape_rbsp(rbsp));
    n
}

/// A scaling matrix of `lists8` 8x8 lists, near flat.
fn scaling(w: &mut BitWriter, rng: &mut Rng, lists8: u32) {
    for i in 0..6 + lists8 {
        let present = !rng.one_in(3);
        w.flag(present);
        if !present {
            continue;
        }
        let (mut last, mut next) = (8, 8);
        for _ in 0..if i < 6 { 16 } else { 64 } {
            if next != 0 {
                let d = rng.range(-3, 6);
                w.se(d);
                next = (last + d + 256) % 256;
            }
            last = if next == 0 { last } else { next };
        }
    }
}

impl Shape {
    fn sps(&self, rng: &mut Rng) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(8, if self.extended { 88 } else { 244 });
        w.bits(8, 0);
        w.bits(8, 40);
        w.ue(0);
        if !self.extended {
            w.ue(self.chroma);
            if self.chroma == 3 {
                w.flag(self.separate);
            }
            w.ue(self.depth.0 - 8);
            w.ue(self.depth.1 - 8);
            w.flag(self.bypass);
            w.flag(self.scaling);
            if self.scaling {
                scaling(&mut w, rng, if self.chroma == 3 { 6 } else { 2 });
            }
        }
        w.ue(4);
        w.ue(0);
        w.ue(4);
        w.ue(4);
        w.flag(false);
        w.ue(self.mbs.0 - 1);
        w.ue(self.mbs.1 / if self.interlaced { 2 } else { 1 } - 1);
        w.flag(!self.interlaced);
        if self.interlaced {
            w.flag(self.mbaff);
        }
        w.flag(self.interlaced || rng.one_in(2));
        // Cropped by one unit at the left and two below.
        w.flag(true);
        for v in [1, 0, 0, 2] {
            w.ue(v);
        }
        w.flag(false);
        w.rbsp_trailing_bits();
        nal(7, 3, &w.into_rbsp())
    }

    fn pps(&self, rng: &mut Rng) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(0);
        w.ue(0);
        w.flag(self.cabac);
        w.flag(false);
        let units = self.mbs.0 * self.mbs.1 / if self.interlaced { 2 } else { 1 };
        match self.groups {
            None => w.ue(0),
            Some((n, kind)) => {
                w.ue(n - 1);
                w.ue(kind);
                match kind {
                    0 => (0..n).for_each(|i| w.ue(1 + i)),
                    2 => {
                        // One box in the middle; the rest is around it.
                        for _ in 0..n - 1 {
                            w.ue(self.mbs.0 + 1);
                            w.ue(self.mbs.0 + 3);
                        }
                    }
                    3..=5 => {
                        w.flag(rng.one_in(2));
                        w.ue(1);
                    }
                    6 => {
                        w.ue(units - 1);
                        let bits = 32 - (n - 1).leading_zeros();
                        (0..units).for_each(|_| w.bits(bits, rng.below(n)));
                    }
                    _ => {}
                }
            }
        }
        w.ue(1);
        w.ue(1);
        w.flag(self.weights.0);
        w.bits(2, self.weights.1);
        w.se(0);
        w.se(0);
        w.se(rng.range(-6, 6));
        w.flag(true);
        w.flag(self.constrained);
        w.flag(false);
        if !self.extended {
            w.flag(self.t8x8);
            w.flag(self.scaling);
            if self.scaling {
                let lists = if self.chroma == 3 { 6 } else { 2 };
                scaling(&mut w, rng, if self.t8x8 { lists } else { 0 });
            }
            w.se(rng.range(-6, 6));
        }
        w.rbsp_trailing_bits();
        nal(8, 3, &w.into_rbsp())
    }
}

/// One picture's place in the sequence.
#[derive(Clone, Copy)]
struct Pic {
    /// 0 P, 1 B, 2 I.
    kind: u32,
    idr: bool,
    reference: bool,
    frame_num: u32,
    poc: u32,
    /// The field, if it is one.
    field: Option<bool>,
    /// `slice_group_change_cycle`, one for the picture.
    cycle: u32,
}

impl Shape {
    /// A slice of `pic` from `first`; several NALs when partitioned.
    fn slice(&self, rng: &mut Rng, pic: Pic, plane: u32, first: u32) -> Vec<Vec<u8>> {
        let mut w = BitWriter::new();
        // Any picture may have intra slices, and all but B pictures P ones.
        let mut kind = match pic.kind {
            1 if rng.one_in(4) => 0,
            k if k < 2 && rng.one_in(6) => 2,
            k => k,
        };
        if self.extended && kind != 1 && rng.one_in(2) {
            kind = if kind == 0 { 3 } else { 4 };
        }
        w.ue(first);
        w.ue(kind);
        w.ue(0);
        if self.separate {
            w.bits(2, plane);
        }
        w.bits(8, pic.frame_num);
        if self.interlaced {
            w.flag(pic.field.is_some());
            if let Some(bottom) = pic.field {
                w.flag(bottom);
            }
        }
        if pic.idr {
            w.ue(0);
        }
        w.bits(8, pic.poc);
        if kind == 1 {
            w.flag(rng.one_in(2));
        }
        let (inter, lists) = (matches!(kind, 0 | 1 | 3), 1 + u32::from(kind == 1));
        let mut refs = [2; 2];
        if inter {
            let more = rng.one_in(2);
            w.flag(more);
            if more {
                for r in &mut refs[..lists as usize] {
                    *r = 1 + rng.below(5);
                    w.ue(*r - 1);
                }
            }
            (0..lists).for_each(|_| w.flag(false));
        }
        let weighted = match kind {
            0 | 3 => self.weights.0,
            1 => self.weights.1 == 1,
            _ => false,
        };
        if weighted {
            let denom = [rng.below(8), rng.below(8)];
            w.ue(denom[0]);
            // The software reads these for separate planes too, where the
            // syntax has none (7.3.3.2 asks for ChromaArrayType).
            if self.chroma != 0 {
                w.ue(denom[1]);
            }
            for r in &refs[..lists as usize] {
                for _ in 0..*r {
                    for (c, planes) in [(0, 1), (1, 2)] {
                        if c == 1 && self.chroma == 0 {
                            continue;
                        }
                        let on = !rng.one_in(3);
                        w.flag(on);
                        for _ in 0..if on { planes } else { 0 } {
                            let mid = 1i32 << denom[c];
                            w.se((mid + rng.range(-20, 20)).clamp(-128, 127));
                            w.se(rng.range(-30, 30));
                        }
                    }
                }
            }
        }
        if pic.reference {
            w.flag(false);
            if pic.idr {
                w.flag(false);
            }
        }
        if self.cabac && inter {
            w.ue(rng.below(3));
        }
        // QP'Y 0 in some slices of a stream that may bypass the transform.
        let qp = if self.bypass && rng.one_in(2) {
            -6 * (self.depth.0 as i32 - 8)
        } else {
            rng.range(8, 46)
        };
        w.se(qp - 26);
        if kind > 2 {
            if kind == 3 {
                w.flag(rng.one_in(3));
            }
            w.se(rng.range(-20, 20));
        }
        let disable = match rng.below(5) {
            _ if self.twice && !pic.reference => 1,
            0 => 1,
            1 => 2,
            _ => 0,
        };
        w.ue(disable);
        if disable != 1 {
            w.se(rng.range(-3, 6));
            w.se(rng.range(-3, 6));
        }
        if let Some((_, 3..=5)) = self.groups {
            let units = self.mbs.0 * self.mbs.1 / if self.interlaced { 2 } else { 1 };
            w.bits(crate::h264::fmo::change_cycle_bits(units, 2), pic.cycle);
        }
        let random = |w: &mut BitWriter, rng: &mut Rng| {
            let n = 40 + rng.below(1500);
            (0..n).for_each(|_| w.bits(8, rng.below(256)));
            w.rbsp_trailing_bits();
        };
        let ref_idc = u8::from(pic.reference) * 2;
        if self.extended && !pic.idr && rng.one_in(3) {
            w.ue(first);
            random(&mut w, rng);
            let mut out = vec![nal(2, ref_idc, &w.into_rbsp())];
            for part in [3, 4] {
                if !rng.one_in(5) {
                    let mut w = BitWriter::new();
                    w.ue(first);
                    random(&mut w, rng);
                    out.push(nal(part, ref_idc, &w.into_rbsp()));
                }
            }
            return out;
        }
        if self.cabac {
            w.align_one();
        }
        random(&mut w, rng);
        vec![nal(if pic.idr { 5 } else { 1 }, ref_idc, &w.into_rbsp())]
    }
}

/// The software decoder after `nals`.
fn replay(nals: &[Vec<u8>]) -> H264Decoder {
    let mut d = H264Decoder::with_threads(1);
    for n in nals {
        let _ = d.push_nal(n);
        while d.try_next_picture().is_some() {}
    }
    d
}

/// A whole stream of about `frames` frames.
fn babble(s: &Shape, frames: u32, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = Rng(seed);
    let mut nals = vec![s.sps(&mut rng), s.pps(&mut rng)];
    let mut dec = replay(&nals);
    let mut frame_num = 0;
    let mut refs_before = false;
    // Anchors every other frame, the B picture between two after both.
    for f in 0..frames {
        if refs_before {
            frame_num += 1;
        }
        let kind = match f {
            0 => 2,
            _ if f % 3 == 2 && (!s.extended || rng.one_in(2)) => 1,
            _ => 0,
        };
        let reference = f == 0 || rng.one_in(2) || (kind != 1 && !s.twice);
        let poc = match kind {
            1 => 8 * f - 12,
            _ => 8 * f,
        };
        let fields: &[Option<bool>] = match rng.below(5) {
            _ if !s.interlaced => &[None],
            0 | 1 => &[Some(false), Some(true)],
            2 => &[Some(true), Some(false)],
            // One without its pair.
            3 if f > 0 && rng.one_in(3) => &[Some(true)],
            _ => &[None],
        };
        for (i, &field) in fields.iter().enumerate() {
            let pic = Pic {
                kind: if i == 1 && kind == 2 { 0 } else { kind },
                idr: f == 0 && i == 0,
                reference,
                frame_num,
                poc: poc + i as u32,
                field,
                cycle: rng.below(4),
            };
            picture(s, &mut rng, &mut nals, &mut dec, pic);
        }
        refs_before = reference;
    }
    nals
}

fn picture(s: &Shape, rng: &mut Rng, nals: &mut Vec<Vec<u8>>, dec: &mut H264Decoder, pic: Pic) {
    let mbaff = s.mbaff && pic.field.is_none();
    let mbw = s.mbs.0 as usize;
    let mbs = mbw * s.mbs.1 as usize / if pic.field.is_some() { 2 } else { 1 };
    let mut done = vec![vec![false; mbs]; if s.separate { 3 } else { 1 }];
    // Slice addresses count pairs in an MBAFF frame.
    let units = if mbaff { mbs / 2 } else { mbs };
    let at = |unit: usize| {
        if mbaff {
            unit / mbw * 2 * mbw + unit % mbw
        } else {
            unit
        }
    };
    let mut started = false;
    let mut tries = 0;
    loop {
        // Where each plane goes on.
        let mut left: Vec<_> = (0..done.len())
            .filter_map(|p| (0..units).find(|&u| !done[p][at(u)]).map(|u| (p, u)))
            .collect();
        if left.is_empty() {
            return;
        }
        if s.twice && !pic.reference && started && rng.one_in(4) {
            // Again from a macroblock before.
            for (_, u) in &mut left {
                *u = 1.max(rng.below(1 + *u as u32) as usize);
            }
        }
        // The first slice has to be plane 0's; then any.
        let (plane, first) = left[if started {
            rng.below(left.len() as u32) as usize
        } else {
            0
        }];
        tries += 1;
        assert!(tries < 100_000, "stuck at {first} of plane {plane}: {s:?}");
        let before = nals.len();
        nals.extend(s.slice(rng, pic, plane as u32, first as u32));
        if nals[before][0] & 31 == 2 {
            // A partitioned slice waits for its last partition; a NAL of
            // another type ends the wait.
            nals.push(vec![12, 0x80]);
        }
        MB_DONE.take();
        for n in &nals[before..] {
            let _ = dec.push_nal(n);
            while dec.try_next_picture().is_some() {}
        }
        let new = MB_DONE.take();
        // Half a pair would have its top macroblock decoded twice, and the
        // software's row filters count macroblocks.
        let halves = mbaff && new.len() % 2 == 1;
        // A slice that got nowhere may stay, for what it left behind, unless
        // its first macroblock is 0: the next such slice is a new picture's.
        if halves || (new.is_empty() && (first == 0 || !rng.one_in(8))) {
            nals.truncate(before);
            *dec = replay(nals);
            continue;
        }
        started = true;
        for (p, a) in new {
            done[p][a] = true;
        }
    }
}

/// Streams per shape are `seeds` times `H26X_BABBLE`, from seed
/// `H26X_SEED`.
fn run(name: &str, s: &Shape, seeds: u32, frames: u32) {
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let seeds = u64::from(seeds) * env("H26X_BABBLE").unwrap_or(1);
    let from = env("H26X_SEED").unwrap_or(0);
    for seed in from..from + seeds {
        let seed = 0x9e37_79b9 + seed * 7919;
        let nals = babble(s, frames, seed);
        // The software decoder has only the first plane of these right (see
        // `streams::separate_planes`).
        let planes = if s.separate && s.interlaced { 1 } else { 3 };
        if planes == 3 {
            let id = format!("{name}{seed}")
                .bytes()
                .fold(0u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
            crate::gpu::keep(&format!("babble-{id:08x}.h264"), &nals);
        }
        let n = check_planes(&format!("{name}, seed {seed}"), &nals, planes);
        assert!(n + 1 >= frames as usize, "{name}: {n} pictures");
    }
}

#[test]
fn formats_and_depths() {
    for (chroma, separate) in [(0, false), (1, false), (2, false), (3, false), (3, true)] {
        for depth in [(8, 8), (10, 10), (8, 11), (14, 14)] {
            for cabac in [false, true] {
                let s = Shape {
                    chroma,
                    separate,
                    depth,
                    cabac,
                    ..Default::default()
                };
                run(&format!("{s:?}"), &s, 3, 5);
            }
        }
    }
}

#[test]
fn interlaced() {
    for (chroma, separate) in [(0, false), (1, false), (2, false), (3, false), (3, true)] {
        for (mbaff, cabac) in [(false, false), (false, true), (true, false), (true, true)] {
            for depth in [(8, 8), (10, 9)] {
                let s = Shape {
                    chroma,
                    separate,
                    depth,
                    cabac,
                    mbaff,
                    interlaced: true,
                    ..Default::default()
                };
                run(&format!("{s:?}"), &s, 3, 6);
            }
        }
    }
}

#[test]
fn weights_scaling_bypass_and_constrained_intra() {
    let mut rng = Rng(77);
    for i in 0..40 {
        let interlaced = rng.one_in(2);
        let s = Shape {
            chroma: i % 4,
            separate: i % 4 == 3 && rng.one_in(3),
            depth: [(8, 8), (10, 10), (12, 9)][rng.below(3) as usize],
            cabac: !rng.one_in(3),
            t8x8: !rng.one_in(3),
            interlaced,
            mbaff: interlaced && rng.one_in(2),
            bypass: rng.one_in(2),
            scaling: rng.one_in(2),
            constrained: rng.one_in(3),
            weights: (!rng.one_in(3), rng.below(3)),
            ..Default::default()
        };
        run(&format!("{s:?}"), &s, 2, 6);
    }
}

#[test]
fn slice_groups() {
    for kind in 0..=6 {
        for interlaced in [false, true] {
            let s = Shape {
                groups: Some((if (3..=5).contains(&kind) { 2 } else { 3 }, kind)),
                cabac: false,
                t8x8: false,
                interlaced,
                mbaff: interlaced && kind % 2 == 0,
                ..Default::default()
            };
            run(&format!("{s:?}"), &s, 2, 5);
        }
    }
}

#[test]
fn extended_profile() {
    for (interlaced, mbaff) in [(false, false), (true, false), (true, true)] {
        let s = Shape {
            extended: true,
            cabac: false,
            t8x8: false,
            interlaced,
            mbaff,
            ..Default::default()
        };
        run(&format!("{s:?}"), &s, 6, 6);
    }
    for k in ["residual 8 narrow", "residual 9 narrow"] {
        assert!(used(k) > 100, "{k}: {}", used(k));
    }
}

#[test]
fn macroblocks_decoded_twice() {
    for (interlaced, mbaff) in [(false, false), (true, false), (true, true)] {
        for cabac in [false, true] {
            let s = Shape {
                twice: true,
                cabac,
                interlaced,
                mbaff,
                ..Default::default()
            };
            run(&format!("{s:?}"), &s, 3, 5);
        }
    }
    assert!(used("picture in parts") > 10);
}
