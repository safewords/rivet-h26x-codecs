//! The picture walks over decisions a device made: what
//! `gpu::h264::enc` left of each macroblock, turned into the cheapest syntax
//! that says it.
//!
//! The device settles motion, modes and levels, and reconstructs from them,
//! so nothing here may change a sample. What is left is spelling: which
//! macroblock type covers the four quarters' motion, the vector and mode
//! predictions, the quantiser's deltas. The one thing the two sides both
//! derive is the skip and direct motion, which the device sends as a mark
//! and not as vectors.

use super::{
    BDecision, BMb, BMbKind, BlockMotion, ChromaFormat, DecKind, Geometry, InterDecision,
    InterMbKind, MbDecision, MbInfo, MbKind, MbMotionState, MbNeighbours, Mv, PMb, PicMotion,
    QpChain, coded_info, edge_modes, filter_kind, has_residual, nz_mask_of, part_edges_of,
};
use crate::encode::h264_intra::{as_syntax, predicted_mode};
use crate::gpu::h264::enc::kernels::{Head, K_DIRECT, K_I4, K_I8, K_I16, K_INTER, K_SKIP};
use crate::h264::cavlc::{part_index_of, sub_block_counts_8x8_scan};
use crate::h264::mb::{PRED_L0, PRED_L1, SubMbShape};

/// A coded picture as the device packed it.
pub(crate) struct DevicePicture {
    /// One a macroblock.
    pub heads: Vec<Head>,
    /// Their payloads, one after the other (`h264_enc_write`).
    pub words: Vec<u16>,
}

/// What a picture's records may say.
pub(crate) struct Limits {
    /// How many lists it predicts from.
    pub lists: u8,
    /// Its quantiser.
    pub qp: u8,
    /// Its macroblocks may have others.
    pub adaptive: bool,
    /// The 8x8 transform may be used.
    pub transform_8x8: bool,
    /// The largest vertical vector component, in quarter samples.
    pub reach: i32,
}

impl DevicePicture {
    /// Whether these are records that the kernels write. They come from
    /// another machine's memory, and the walks and the writers after them
    /// take what they are given: this is where anything else ends. What
    /// passes can be written, if not always as a picture worth seeing.
    pub fn check(&self, g: &Geometry, l: &Limits) -> std::result::Result<(), String> {
        let mbw = g.mbs_wide as usize;
        if self.heads.len() != mbw * g.mbs_high as usize {
            return Err(format!("{} macroblocks", self.heads.len()));
        }
        let mut rest = &self.words[..];
        for (mb, h) in self.heads.iter().enumerate() {
            let place = (mb % mbw > 0, mb >= mbw);
            let own = rest.split_at_checked(usize::from(h.len));
            let bad = match own {
                Some((words, after)) => {
                    rest = after;
                    check_head(*h, place, g, l).or_else(|| check_payload(*h, words, g, l))
                }
                None => Some("length"),
            };
            if let Some(what) = bad {
                return Err(format!("macroblock {mb}: {what} of {h:?}"));
            }
        }
        if !rest.is_empty() {
            return Err(format!("{} words of no macroblock", rest.len()));
        }
        Ok(())
    }
}

/// What is wrong with a head, if anything. `left` and `top` are whether there
/// are macroblocks there.
fn check_head(
    h: Head,
    (left, top): (bool, bool),
    g: &Geometry,
    l: &Limits,
) -> Option<&'static str> {
    let f = Fields::of(h);
    let subsampled = !matches!(g.chroma, ChromaFormat::Yuv444 | ChromaFormat::Monochrome);
    let apart = i32::from(l.adaptive) * crate::encode::aq::AQ_MAX_OFFSET;
    let coded = f.cbp_luma | f.cbp_chroma != 0;
    // Nothing predicts from what is not there: vertical, horizontal, DC and
    // plane, and chroma's order of them.
    let from = |vertical, horizontal, plane, mode| {
        (top || (mode != vertical && mode != plane))
            && (left || (mode != horizontal && mode != plane))
    };
    let checks = [
        (h.bits & 0xf000_8000 == 0, "the unused bits"),
        (
            match f.kind {
                K_INTER | K_SKIP => l.lists > 0,
                K_DIRECT => l.lists == 2,
                k => k <= K_I16,
            },
            "the kind",
        ),
        (
            (0..=51).contains(&f.qp) && (f.qp - i32::from(l.qp)).abs() <= apart,
            "the quantiser",
        ),
        (
            f.cbp_chroma <= if subsampled { 2 } else { 0 }
                && match f.kind {
                    K_SKIP => !coded,
                    K_DIRECT => coded,
                    K_I16 => f.cbp_luma == 0 || f.cbp_luma == 15,
                    _ => true,
                },
            "the coded block pattern",
        ),
        (
            match f.kind {
                K_I8 => f.t8x8 && l.transform_8x8,
                K_INTER | K_DIRECT => !f.t8x8 || (l.transform_8x8 && f.cbp_luma != 0),
                _ => !f.t8x8,
            },
            "the transform",
        ),
        (
            f.kind < K_I4
                || ((f.kind != K_I16 || from(0, 1, 3, f.mode16))
                    && (!subsampled || from(2, 1, 3, f.mode_c))),
            "the intra mode",
        ),
        (
            f.kind != K_INTER
                || (f.dir.iter().all(|&d| d > 0 && d >> l.lists == 0)
                    && (!f.one || f.dir == [f.dir[0]; 4])),
            "the lists",
        ),
    ];
    checks.iter().find(|c| !c.0).map(|c| c.1)
}

/// The same of the payload `words` of a macroblock whose head is right.
fn check_payload(h: Head, words: &[u16], g: &Geometry, l: &Limits) -> Option<&'static str> {
    let f = Fields::of(h);
    let mut w = Words { words, at: 0 };
    let mut fine = true;
    if f.kind == K_INTER {
        for q in 0..if f.one { 1 } else { 4 } {
            for _ in 0..f.dir[q].count_ones() {
                let mv = w.mv();
                // The syntax's bound, and the level's.
                fine &= (-8192..8192).contains(&mv.x) && i32::from(mv.y).abs() <= l.reach;
            }
        }
        if !fine {
            return Some("a vector");
        }
    }
    if f.kind == K_I4 || f.kind == K_I8 {
        for _ in 0..4 {
            let v = w.next();
            fine &= (0..4).all(|i| v >> (4 * i) & 15 <= 8);
        }
        if !fine {
            return Some("an intra mode");
        }
    }
    // A mask, of positions `may` has, and as many levels, none of them zero.
    let mut levels = |may: u16| {
        let mask = w.next();
        fine &= mask & !may == 0;
        for _ in 0..mask.count_ones() {
            fine &= w.next() != 0;
        }
    };
    let ac = if f.kind == K_I16 { 0xfffe } else { 0xffff };
    for _ in 0..if g.chroma == ChromaFormat::Yuv444 {
        3
    } else {
        1
    } {
        if f.kind == K_I16 {
            levels(0xffff);
        }
        for _ in 0..4 * f.cbp_luma.count_ones() {
            levels(ac);
        }
    }
    if f.cbp_chroma != 0 {
        let (cw, ch) = g.chroma_mb();
        let blocks = cw * ch / 16;
        for _ in 0..2 {
            levels(((1u32 << blocks) - 1) as u16);
            for _ in 0..if f.cbp_chroma == 2 { blocks } else { 0 } {
                levels(0xfffe);
            }
        }
    }
    if !fine {
        return Some("the levels");
    }
    (w.at != words.len()).then_some("the length")
}

/// The payload being read, which [`DevicePicture::check`] has been through:
/// there are zeros past its end, but nobody gets there.
struct Words<'a> {
    words: &'a [u16],
    at: usize,
}

impl Words<'_> {
    fn next(&mut self) -> u16 {
        let v = self.words.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        v
    }

    fn mv(&mut self) -> Mv {
        let x = self.next() as i16;
        Mv::new(x, self.next() as i16)
    }

    /// A mask and the levels it names, each at `to(position)`.
    fn levels(&mut self, mut to: impl FnMut(usize, i16)) -> u8 {
        let mut mask = self.next();
        let n = mask.count_ones() as u8;
        while mask != 0 {
            to(mask.trailing_zeros() as usize, self.next() as i16);
            mask &= mask - 1;
        }
        n
    }
}

/// The residual fields the three decision types share.
struct Residual<'a> {
    luma: &'a mut [[i16; 16]; 16],
    chroma_dc: &'a mut [[i16; 16]; 2],
    chroma_ac: &'a mut [[[i16; 16]; 16]; 2],
    nz_luma: &'a mut [u8; 16],
    nz_chroma: &'a mut [[u8; 16]; 2],
}

macro_rules! residual {
    ($d:expr) => {
        Residual {
            luma: &mut $d.luma,
            chroma_dc: &mut $d.chroma_dc,
            chroma_ac: &mut $d.chroma_ac,
            nz_luma: &mut $d.nz_luma,
            nz_chroma: &mut $d.nz_chroma,
        }
    };
}

/// A head's fields.
#[derive(Clone, Copy)]
struct Fields {
    kind: u8,
    t8x8: bool,
    cbp_luma: u8,
    cbp_chroma: u8,
    mode16: u8,
    mode_c: u8,
    one: bool,
    dir: [u8; 4],
    still: u8,
    qp: i32,
}

impl Fields {
    fn of(h: Head) -> Fields {
        let f = |shift: u32, bits: u32| (h.bits >> shift & ((1 << bits) - 1)) as u8;
        Fields {
            kind: f(0, 3),
            t8x8: f(3, 1) != 0,
            cbp_luma: f(4, 4),
            cbp_chroma: f(8, 2),
            mode16: f(10, 2),
            mode_c: f(12, 2),
            one: f(14, 1) != 0,
            dir: [f(16, 2), f(18, 2), f(20, 2), f(22, 2)],
            still: f(24, 4),
            qp: i32::from(h.qp),
        }
    }

    /// Reads the levels. `dc` takes an `Intra_16x16` plane's.
    fn residual(
        &self,
        g: &Geometry,
        w: &mut Words<'_>,
        r: &mut Residual<'_>,
        dc16: Option<&mut [i16; 16]>,
    ) {
        let c444 = g.chroma == ChromaFormat::Yuv444;
        let mut dc16 = dc16;
        for plane in 0..if c444 { 3 } else { 1 } {
            let (levels, nz) = if plane == 0 {
                (&mut *r.luma, &mut *r.nz_luma)
            } else {
                (&mut r.chroma_ac[plane - 1], &mut r.nz_chroma[plane - 1])
            };
            if let Some(luma_dc) = dc16.as_deref_mut() {
                let dc = if plane == 0 {
                    luma_dc
                } else {
                    &mut r.chroma_dc[plane - 1]
                };
                w.levels(|i, v| dc[i] = v);
            }
            for b in 0..16 {
                let quarter = if self.t8x8 {
                    b >> 2
                } else {
                    (b >> 2 & 2) | (b >> 1 & 1)
                };
                if self.cbp_luma >> quarter & 1 != 0 {
                    nz[b] = w.levels(|i, v| levels[b][i] = v);
                }
            }
            if self.t8x8 {
                for q in 0..4 {
                    let n = sub_block_counts_8x8_scan(
                        &levels.as_flattened()[q * 64..q * 64 + 64],
                        false,
                    );
                    for (i, r) in crate::encode::h264_intra::quad_rasters(q)
                        .into_iter()
                        .enumerate()
                    {
                        nz[r] = n[i];
                    }
                }
            }
        }
        if self.cbp_chroma != 0 && !c444 {
            let (cw, ch) = g.chroma_mb();
            let blocks = (cw * ch / 16) as usize;
            for c in 0..2 {
                w.levels(|i, v| r.chroma_dc[c][i] = v);
                if self.cbp_chroma == 2 {
                    for b in 0..blocks {
                        r.nz_chroma[c][b] = w.levels(|i, v| r.chroma_ac[c][b][i] = v);
                    }
                }
            }
        }
    }
}

/// The state every walk carries from macroblock to macroblock.
struct Walk<'a> {
    g: &'a Geometry,
    pic: &'a DevicePicture,
    w: Words<'a>,
    pm: PicMotion,
    chain: QpChain,
    left_modes: [Option<u8>; 4],
    top_modes: Vec<[Option<u8>; 4]>,
}

impl<'a> Walk<'a> {
    fn new(g: &'a Geometry, qp: u8, pic: &'a DevicePicture) -> Self {
        let (mbw, mbh) = (g.mbs_wide as usize, g.mbs_high as usize);
        Walk {
            g,
            pic,
            w: Words {
                words: &pic.words,
                at: 0,
            },
            pm: PicMotion::new(mbw, mbh),
            chain: QpChain::new(i32::from(qp), g.bit_depth),
            left_modes: [None; 4],
            top_modes: vec![[None; 4]; mbw],
        }
    }

    /// Every macroblock's address and position, with its fields.
    fn head(&mut self, mb_x: usize, mb_y: usize) -> (usize, Fields) {
        let addr = mb_y * self.g.mbs_wide as usize + mb_x;
        if mb_x == 0 {
            self.left_modes = [None; 4];
        }
        (addr, Fields::of(self.pic.heads[addr]))
    }

    fn intra(&mut self, addr: usize, mb_x: usize, f: &Fields, emit: impl FnOnce(&MbDecision)) {
        let mut d = MbDecision {
            kind: match f.kind {
                K_I4 => MbKind::I4x4,
                K_I8 => MbKind::I8x8,
                _ => MbKind::I16x16,
            },
            transform_8x8: f.kind == K_I8,
            intra16_mode: f.mode16,
            chroma_mode: f.mode_c,
            cbp_luma: f.cbp_luma,
            cbp_chroma: f.cbp_chroma,
            ..MbDecision::default()
        };
        let mut modes = [2u8; 16];
        if d.kind.is_nxn() {
            for four in modes.as_chunks_mut::<4>().0 {
                let v = self.w.next();
                for (i, m) in four.iter_mut().enumerate() {
                    *m = (v >> (4 * i) & 15) as u8;
                }
            }
            for (i, &m) in modes.iter().enumerate() {
                // An 8x8 block's predictions are its upper left 4x4's.
                let i0 = if d.transform_8x8 { i & !5 } else { i };
                let (x, y) = (i0 % 4, i0 / 4);
                let left = match x {
                    0 => self.left_modes[y],
                    _ => Some(modes[i0 - 1]),
                };
                let top = match y {
                    0 => self.top_modes[mb_x][x],
                    _ => Some(modes[i0 - 4]),
                };
                d.luma_pred[i] = as_syntax(m, predicted_mode(left, top));
            }
        }
        let dc = (d.kind == MbKind::I16x16).then_some(&mut d.luma_dc);
        f.residual(self.g, &mut self.w, &mut residual!(d), dc);
        let kind = filter_kind(d.kind);
        let q = self
            .chain
            .settle(f.qp, has_residual(kind, d.cbp_luma | (d.cbp_chroma << 4)));
        d.qp_delta = q.delta as i8;
        emit(&d);
        self.pm.commit(
            addr,
            coded_info(
                kind,
                nz_mask_of(&d.nz_luma, d.transform_8x8),
                d.transform_8x8,
                q,
                [0; 2],
            ),
            &[[BlockMotion::default(); 16]; 2],
        );
        (self.left_modes, self.top_modes[mb_x]) = edge_modes(d.kind, &modes);
    }

    /// After an inter macroblock.
    fn inter_modes(&mut self, mb_x: usize) {
        self.left_modes = [Some(2); 4];
        self.top_modes[mb_x] = [Some(2); 4];
    }

    /// The motion the payload writes out, per quarter and list; zero where
    /// a list is not used.
    fn motion(&mut self, f: &Fields) -> [[Mv; 2]; 4] {
        let mut mv = [[Mv::ZERO; 2]; 4];
        for q in 0..if f.one { 1 } else { 4 } {
            for l in 0..2 {
                if f.dir[q] >> l & 1 != 0 {
                    mv[q][l] = self.w.mv();
                }
            }
        }
        if f.one {
            mv = [mv[0]; 4];
        }
        mv
    }
}

/// The largest rectangles that hold equal quarters: whether the halves
/// above and below, or left and right, are each of one motion.
#[derive(PartialEq, Eq)]
enum Split {
    None,
    Rows,
    Columns,
    Quarters,
}

fn split_of(same: impl Fn(usize, usize) -> bool) -> Split {
    match (same(0, 1) && same(2, 3), same(0, 2) && same(1, 3)) {
        (true, true) => Split::None,
        (true, false) => Split::Rows,
        (false, true) => Split::Columns,
        _ => Split::Quarters,
    }
}

/// [`code_intra_picture`] of a device's decisions.
pub(super) fn walk_intra(
    g: &Geometry,
    qp: u8,
    pic: &DevicePicture,
    mut emit: impl FnMut(usize, usize, &MbDecision, bool) -> f64,
) -> PicMotion {
    let mut walk = Walk::new(g, qp, pic);
    for mb_y in 0..g.mbs_high as usize {
        for mb_x in 0..g.mbs_wide as usize {
            let (addr, f) = walk.head(mb_x, mb_y);
            walk.intra(addr, mb_x, &f, |d| {
                emit(mb_x, mb_y, d, false);
            });
        }
    }
    walk.pm
}

/// [`code_p_picture`] of a device's decisions.
pub(super) fn walk_p(
    g: &Geometry,
    qp: u8,
    pic: &DevicePicture,
    mut emit: impl FnMut(usize, usize, PMb<'_>, bool) -> f64,
) -> PicMotion {
    let mut walk = Walk::new(g, qp, pic);
    let mut dnb = MbNeighbours::default();
    let mut st = MbMotionState::new();
    for mb_y in 0..g.mbs_high as usize {
        for mb_x in 0..g.mbs_wide as usize {
            let (addr, f) = walk.head(mb_x, mb_y);
            if f.kind >= K_I4 {
                walk.intra(addr, mb_x, &f, |d| {
                    emit(mb_x, mb_y, PMb::Intra(d), false);
                });
                continue;
            }
            st.start(&walk.pm.frame, &walk.pm.info, addr, &mut dnb);
            if f.kind == K_SKIP {
                let mv = st.skip_mv();
                st.commit_part(0, 0, 16, 16, [Some(mv), None]);
                let d = InterDecision {
                    kind: InterMbKind::PSkip,
                    ..InterDecision::default()
                };
                let q = walk.chain.settle(f.qp, false);
                emit(mb_x, mb_y, PMb::Skip(&d), false);
                walk.pm.commit(
                    addr,
                    coded_info(DecKind::PSkip, 0, false, q, [0; 2]),
                    st.motion(),
                );
                walk.inter_modes(mb_x);
                continue;
            }
            let mv = walk.motion(&f);
            let mut d = InterDecision {
                kind: match split_of(|a, b| mv[a] == mv[b]) {
                    Split::None => InterMbKind::P16x16,
                    Split::Rows => InterMbKind::P16x8,
                    Split::Columns => InterMbKind::P8x16,
                    Split::Quarters => InterMbKind::P8x8,
                },
                transform_8x8: f.t8x8,
                cbp_luma: f.cbp_luma,
                cbp_chroma: f.cbp_chroma,
                ..InterDecision::default()
            };
            let mut rects = [(0usize, 0usize, 0usize, 0usize); 16];
            let n = d.rects(&mut rects);
            for &(x, y, w, h) in &rects[..n] {
                let mv = mv[part_index_of(x, y)][0];
                let p = st.predict(0, 0, x, y, w, h);
                let mvd = Mv::new(mv.x.wrapping_sub(p.x), mv.y.wrapping_sub(p.y));
                for by in y / 4..(y + h) / 4 {
                    d.mvd[by * 4 + x / 4..by * 4 + (x + w) / 4].fill(mvd);
                }
                st.commit_part(x, y, w, h, [Some(mv), None]);
            }
            f.residual(g, &mut walk.w, &mut residual!(d), None);
            let kind = d.kind.dec_kind();
            let q = walk
                .chain
                .settle(f.qp, has_residual(kind, d.cbp_luma | (d.cbp_chroma << 4)));
            d.qp_delta = q.delta as i8;
            emit(mb_x, mb_y, PMb::Coded(&d), false);
            walk.pm.commit(
                addr,
                coded_info(
                    kind,
                    nz_mask_of(&d.nz_luma, d.transform_8x8),
                    d.transform_8x8,
                    q,
                    part_edges_of(&rects[..n]),
                ),
                st.motion(),
            );
            walk.inter_modes(mb_x);
        }
    }
    walk.pm
}

/// Spatial direct's lists and vectors (8.4.1.2.2), the quarters whose
/// co-located block stands still being the device's to know.
fn direct(st: &MbMotionState, still: u8) -> (u8, [[Mv; 2]; 4]) {
    let r = st.direct_ref_idx();
    let mut mv = [[Mv::ZERO; 2]; 4];
    if r[0] < 0 && r[1] < 0 {
        return (PRED_L0 | PRED_L1, mv);
    }
    let mut dir = 0;
    for l in 0..2 {
        if r[l] < 0 {
            continue;
        }
        dir |= [PRED_L0, PRED_L1][l];
        let p = st.predict(l, r[l], 0, 0, 16, 16);
        for (q, mv) in mv.iter_mut().enumerate() {
            if still >> q & 1 == 0 {
                mv[l] = p;
            }
        }
    }
    (dir, mv)
}

/// [`code_b_picture`] of a device's decisions.
pub(super) fn walk_b(
    g: &Geometry,
    qp: u8,
    pic: &DevicePicture,
    mut emit: impl FnMut(usize, usize, BMb<'_>, bool) -> f64,
) -> PicMotion {
    let mut walk = Walk::new(g, qp, pic);
    let mut dnb = MbNeighbours::default();
    let mut st = MbMotionState::new();
    for mb_y in 0..g.mbs_high as usize {
        for mb_x in 0..g.mbs_wide as usize {
            let (addr, f) = walk.head(mb_x, mb_y);
            if f.kind >= K_I4 {
                walk.intra(addr, mb_x, &f, |d| {
                    emit(mb_x, mb_y, BMb::Intra(d), false);
                });
                continue;
            }
            st.start(&walk.pm.frame, &walk.pm.info, addr, &mut dnb);
            let (free_dir, free) = direct(&st, f.still);
            let (dir, mv) = if f.kind == K_INTER {
                (f.dir, walk.motion(&f))
            } else {
                ([free_dir; 4], free)
            };
            let same = |a: usize, b: usize| dir[a] == dir[b] && mv[a] == mv[b];
            let mut d = BDecision {
                kind: match f.kind {
                    K_SKIP => BMbKind::BSkip,
                    K_DIRECT => BMbKind::BDirect16,
                    _ => match split_of(same) {
                        Split::None => BMbKind::B16,
                        Split::Rows => BMbKind::B16x8,
                        Split::Columns => BMbKind::B8x16,
                        Split::Quarters => BMbKind::B8x8,
                    },
                },
                transform_8x8: f.t8x8,
                dir,
                cbp_luma: f.cbp_luma,
                cbp_chroma: f.cbp_chroma,
                ..BDecision::default()
            };
            for q in 0..4 {
                d.ref_idx[q] = [0, 1].map(|l| if dir[q] >> l & 1 != 0 { 0 } else { -1 });
                if d.kind == BMbKind::B8x8 && dir[q] == free_dir && mv[q] == free[q] {
                    d.sub_shape[q] = SubMbShape::Direct;
                }
            }
            let mut rects = [(0usize, 0usize, 0usize, 0usize); 16];
            let n = d.rects(&mut rects);
            for &(x, y, w, h) in &rects[..n] {
                let part = part_index_of(x, y);
                let used = d.used(part);
                let free = d.is_direct_part(part);
                for l in 0..2 {
                    let mut mvd = Mv::ZERO;
                    if used[l] && !free {
                        let p = st.predict(l, 0, x, y, w, h);
                        let v = mv[part][l];
                        mvd = Mv::new(v.x.wrapping_sub(p.x), v.y.wrapping_sub(p.y));
                    }
                    for by in y / 4..(y + h) / 4 {
                        for b in by * 4 + x / 4..by * 4 + (x + w) / 4 {
                            d.mvd[l][b] = mvd;
                            d.mv[b][l] = mv[part][l];
                        }
                    }
                }
                st.commit_part(x, y, w, h, [0, 1].map(|l| used[l].then_some(mv[part][l])));
            }
            f.residual(g, &mut walk.w, &mut residual!(d), None);
            let kind = d.kind.dec_kind();
            let residual =
                d.kind != BMbKind::BSkip && has_residual(kind, d.cbp_luma | (d.cbp_chroma << 4));
            let q = walk.chain.settle(f.qp, residual);
            d.qp_delta = q.delta as i8;
            emit(
                mb_x,
                mb_y,
                match d.kind {
                    BMbKind::BSkip => BMb::Skip(&d),
                    BMbKind::BDirect16 => BMb::Direct(&d),
                    _ => BMb::Explicit(&d),
                },
                false,
            );
            let sub_direct = if d.kind == BMbKind::B8x8 {
                (0..4).map(|p| u8::from(d.is_direct_part(p)) << p).sum()
            } else {
                0
            };
            walk.pm.commit(
                addr,
                MbInfo {
                    sub_direct,
                    ..coded_info(
                        kind,
                        nz_mask_of(&d.nz_luma, d.transform_8x8),
                        d.transform_8x8,
                        q,
                        part_edges_of(&rects[..n]),
                    )
                },
                st.motion(),
            );
            walk.inter_modes(mb_x);
        }
    }
    walk.pm
}
