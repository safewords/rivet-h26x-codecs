//! The CPU's side of a picture: the cheapest legal syntax for what the
//! device did, and its entropy coding with the software encoder's writers.

use std::sync::{Arc, OnceLock};

use super::check;
use super::gpu::{Tail, cell_of, chroma_mode};
use super::kernels::{
    HevcEncUnit, HevcEncVector, INTER, INTRA, NO_REF, NXN, PACKED_QUARTERS, QUARTERS, group_words,
};
use crate::bitwriter::BitWriter;
use crate::cabac_enc::BinEnc;
use crate::encode::gop::Kind;
use crate::encode::h265::{
    CodedUnit, TreeCtx, write_cu_inter, write_cu_intra_i, write_cu_intra_in_p, write_sao_for,
    write_tree,
};
use crate::encode::h265_intra::{CuDecision, TreeCu, as_syntax, mpm_from_pair};
use crate::encode::h265_me::{InterCuDecision, InterCuKind};
use crate::encode::h265_sao::SaoPlan;
use crate::encode::h265_syntax as syn;
use crate::gpu::device::DeviceResult;
use crate::gpu::hevc::kernels::HevcSao;
use crate::hevc::ctu::SaoMerge;
use crate::hevc::ctx::Contexts;
use crate::hevc::frame::{Frame, MotionInfo, Mv};
use crate::hevc::mvpred::{PuPos, RefCtx, amvp, merge_candidates};
use crate::hevc::pic::{Geometry, PicInfo, SaoParams};

/// A picture to write: everything its bytes depend on.
pub(super) struct Job {
    pub geom: syn::Geometry,
    pub geo: Arc<Geometry>,
    pub header: syn::SliceHeader,
    pub pps_qp: i32,
    pub nal: u8,
    /// Parameter sets and messages, before the slice.
    pub before: Vec<u8>,
    /// The picture's units and motion, and the collocated one's.
    pub motion: Arc<Motion>,
    pub col: Option<Arc<Motion>>,
    /// Picture order counts of the lists.
    pub pocs: [Vec<i32>; 2],
    pub poc: i32,
    pub tail: Tail,
}

/// A picture's units, and its motion, which the first writer that wants it
/// makes: the device waits for the thread that launches, not for these.
pub(super) struct Motion {
    pub units: Vec<HevcEncUnit>,
    /// The coded size.
    pub size: (u32, u32),
    pub depth: u32,
    pub poc: i32,
    /// Picture order counts of the lists.
    pub pocs: [Vec<i32>; 2],
    pub frame: OnceLock<Frame<u8>>,
}

impl Motion {
    fn frame(&self) -> &Frame<u8> {
        self.frame
            .get_or_init(|| motion_of(&self.units, self.size, self.depth, self.poc, &self.pocs))
    }
}

/// The motion of a picture as merge and vector prediction read it.
fn motion_of(
    units: &[HevcEncUnit],
    (w, h): (u32, u32),
    depth: u32,
    poc: i32,
    pocs: &[Vec<i32>; 2],
) -> Frame<u8> {
    let (w, h) = (w as usize, h as usize);
    let mut f = Frame::<u8>::motion_only(w, h, crate::ChromaFormat::Yuv420, depth, depth);
    f.poc = poc;
    let w4 = f.w4;
    for (cells, rows) in units
        .chunks_exact(w / 8)
        .zip(f.motion.chunks_exact_mut(2 * w4))
    {
        let (upper, lower) = rows.split_at_mut(w4);
        for (u, pair) in cells.iter().zip(upper.as_chunks_mut::<2>().0) {
            let mut m = MotionInfo::INTRA;
            if u.kind == INTER {
                m = MotionInfo {
                    flags: 0,
                    ..MotionInfo::default()
                };
                m.ref_idx = [-1; 2];
                for (list, pocs) in pocs.iter().enumerate() {
                    let r = u.motion.refs[list];
                    if r != NO_REF {
                        m.mv[list] = vector(u.motion.mv[list]);
                        m.ref_idx[list] = r as i8;
                        m.ref_delta[list] = (poc - pocs[r as usize]) as i16;
                    }
                }
            }
            *pair = [m; 2];
        }
        lower.copy_from_slice(upper);
    }
    f
}

fn vector(v: HevcEncVector) -> Mv {
    Mv { x: v.x, y: v.y }
}

/// A coding unit on its way through the tree writer.
struct Unit {
    /// What the device made of it.
    u: HevcEncUnit,
    /// Its first word, and where its transform blocks' follow.
    head: u16,
    at: usize,
    kind: InterCuKind,
}

impl Unit {
    fn coded(&self) -> bool {
        self.head & (PACKED_QUARTERS - 1) != 0
    }
}

impl CodedUnit for Unit {
    fn qp_y(&self) -> i32 {
        0
    }
    fn set_qp_y(&mut self, _: i32) {}
    fn any_cbf(&self) -> bool {
        self.coded()
    }
    fn skipped(&self) -> bool {
        matches!(self.kind, InterCuKind::Skip { .. })
    }
}

/// log2 of the size of a unit's transform blocks of a component, and of how
/// far apart they are.
pub(super) fn transform_log2(u: &HevcEncUnit, head: u16, comp: usize) -> u32 {
    let split = head & PACKED_QUARTERS != 0 || u.shape == NXN;
    let log2 = u32::from(u.log2);
    if comp == 0 {
        log2 - u32::from(split)
    } else {
        log2 - 1 - u32::from(split && log2 > 3)
    }
}

/// Walks the words of a unit's transform blocks from `at` on. `put` gets
/// the component, the block's place and the words of each. Returns where
/// they end.
fn each_block(
    u: &HevcEncUnit,
    head: u16,
    words: &[u16],
    mut at: usize,
    mut put: impl FnMut(usize, usize, u32, &[u16]),
) -> usize {
    for comp in 0..3 {
        let log2 = transform_log2(u, head, comp);
        for i in 0..4 {
            if head >> (4 * comp + i) & 1 == 0 {
                continue;
            }
            let masks = group_words(log2) as usize;
            let groups: u32 = words[at..at + masks].iter().map(|m| m.count_ones()).sum();
            let mut end = at + masks;
            for _ in 0..groups {
                end += 1 + words[end].count_ones() as usize;
            }
            put(comp, i, log2, &words[at..end]);
            at = end;
        }
    }
    at
}

/// A transform block's levels from its words, in raster order.
fn unpack(words: &[u16], log2: u32, out: &mut [i16]) {
    let out = &mut out[..1 << (2 * log2)];
    out.fill(0);
    let masks = group_words(log2) as usize;
    let mut at = masks;
    for (w, &which) in words[..masks].iter().enumerate() {
        let mut which = which;
        while which != 0 {
            let g = 16 * w + which.trailing_zeros() as usize;
            which &= which - 1;
            let mut mask = words[at];
            at += 1;
            let group = &mut out[16 * g..16 * g + 16];
            while mask != 0 {
                group[mask.trailing_zeros() as usize] = words[at] as i16;
                at += 1;
                mask &= mask - 1;
            }
        }
    }
}

/// What vector prediction needs to know of a picture.
struct Prediction<'a> {
    info: PicInfo,
    motion: &'a Frame<u8>,
    refs: RefCtx<'a, u8>,
}

impl Prediction<'_> {
    /// The cheapest way to say how the unit at (`x`, `y`) moves.
    fn spell(&self, u: &HevcEncUnit, x: usize, y: usize, coded: bool) -> InterCuKind {
        let n = 1i32 << u.log2;
        let pu = PuPos {
            x_cb: x as i32,
            y_cb: y as i32,
            n_cb: n,
            x_pb: x as i32,
            y_pb: y as i32,
            w: n,
            h: n,
            part_idx: 0,
        };
        let refs = u
            .motion
            .refs
            .map(|r| if r == NO_REF { -1 } else { r as i8 });
        let mv = u.motion.mv.map(vector);
        let merge = merge_candidates(&self.info, self.motion, &self.refs, &pu);
        let merge = merge.iter().position(|c| {
            c.ref_idx == refs && (0..2).all(|list| refs[list] < 0 || c.mv[list] == mv[list])
        });
        if let Some(i) = merge {
            let merge_idx = i as u8;
            return if coded {
                InterCuKind::Merge { merge_idx }
            } else {
                InterCuKind::Skip { merge_idx }
            };
        }
        let mut mvd = [Mv::ZERO; 2];
        let mut mvp_flag = [0u8; 2];
        for list in 0..2 {
            if refs[list] < 0 {
                continue;
            }
            let from = [0, 1].map(|flag| {
                let p = amvp(
                    &self.info,
                    self.motion,
                    &self.refs,
                    &pu,
                    list,
                    refs[list],
                    flag,
                );
                Mv {
                    x: mv[list].x.wrapping_sub(p.x),
                    y: mv[list].y.wrapping_sub(p.y),
                }
            });
            let size = |d: Mv| difference_bits(d.x) + difference_bits(d.y);
            let second = size(from[1]) < size(from[0]);
            mvp_flag[list] = u8::from(second);
            mvd[list] = from[usize::from(second)];
        }
        if self.refs.is_b {
            InterCuKind::BAmvp {
                idc: match refs {
                    [_, -1] => 0,
                    [-1, _] => 1,
                    _ => 2,
                },
                mvd,
                mvp_flag,
            }
        } else {
            InterCuKind::Amvp {
                mvp_flag: mvp_flag[0],
                mvd: mvd[0],
            }
        }
    }
}

/// The bits of a vector difference's component (7.3.8.9), nearly.
fn difference_bits(d: i16) -> u32 {
    match d.unsigned_abs() {
        0 => 1,
        1 => 3,
        a => 3 + 2 * a.ilog2(),
    }
}

/// The parameters as the writer takes them, and which a CTB can copy.
fn sao_plan(sao: &[HevcSao], wide: usize) -> SaoPlan {
    let params: Vec<[SaoParams; 3]> = sao
        .iter()
        .map(|s| {
            [0, 1, 2].map(|c| SaoParams {
                type_idx: s.kind[c],
                band_or_class: s.class[c],
                offsets: s.offsets[c],
            })
        })
        .collect();
    let merges = (0..params.len())
        .map(|i| {
            if i % wide > 0 && params[i - 1] == params[i] {
                Some(SaoMerge::Left)
            } else if i >= wide && params[i - wide] == params[i] {
                Some(SaoMerge::Up)
            } else {
                None
            }
        })
        .collect();
    SaoPlan {
        params,
        merges,
        predicted: [0; 3],
    }
}

/// The access unit of a picture; an error when the device's words are not
/// what its kernels make.
pub(super) fn write(job: Job) -> DeviceResult<Vec<u8>> {
    let g = &job.geom;
    let cells = ((g.coded_width / 8) as usize, (g.coded_height / 8) as usize);
    check::words(&job.motion.units, &job.tail, cells, g.log2_ctb)?;
    if job.header.sao.is_some_and(|s| s.luma) {
        check::sao(&job.tail.sao, g.bit_depth)?;
    }
    Ok(write_checked(job))
}

fn write_checked(job: Job) -> Vec<u8> {
    let Job {
        geom: g,
        geo,
        header,
        pps_qp,
        nal,
        before,
        motion,
        col,
        pocs,
        poc,
        tail,
    } = job;
    let units = &motion.units;
    let (kind, qp) = (header.kind, header.qp);
    let inter = !kind.is_intra();
    let is_b = kind == Kind::B;
    let sao_on = header.sao.is_some_and(|s| s.luma);
    let mut w = BitWriter::with_capacity(2 * tail.words.len() + 1024);
    syn::write_slice_header(&header, pps_qp, nal, true, &mut w);
    w.flag(true); // byte_alignment()
    w.align_zero();

    let (pw, ph) = (g.coded_width as usize, g.coded_height as usize);
    let (wide, w4) = (pw / 8, pw / 4);
    // The whole picture is marked decoded: what comes later in decoding
    // order is unavailable by its place alone.
    let mut info = PicInfo::new(geo);
    info.ctb_slice.fill(0);
    info.ctb_slice_addr.fill(0);
    for (cells, rows) in units
        .chunks_exact(wide)
        .zip(info.pred_mode.chunks_exact_mut(2 * w4))
    {
        for row in rows.chunks_exact_mut(w4) {
            for (u, pair) in cells.iter().zip(row.as_chunks_mut::<2>().0) {
                *pair = [u8::from(u.kind == INTRA); 2];
            }
        }
    }
    let nref = [pocs[0].len() as u32, pocs[1].len() as u32];
    let tmvp = header.tmvp.is_some_and(|t| t.enabled);
    let prediction = Prediction {
        info,
        motion: motion.frame(),
        refs: RefCtx {
            long_term: [vec![false; pocs[0].len()], vec![false; pocs[1].len()]],
            num_ref_idx: [pocs[0].len(), pocs[1].len()],
            col: col.as_deref().filter(|_| tmvp).map(Motion::frame),
            cur_poc: poc,
            no_backward_pred: pocs.iter().flatten().all(|&p| p <= poc),
            pocs,
            tmvp,
            max_merge_cand: crate::encode::h265_me::MAX_MERGE_CAND,
            log2_par_mrg_level: 2,
            is_b,
            col_from_l0: !is_b,
        },
    };
    let plan = sao_on.then(|| sao_plan(&tail.sao, g.ctbs_wide as usize));

    // Luma modes per 4x4, 1 where a unit is not intra (8.4.2).
    let mut modes = vec![1u8; w4 * (ph / 4)];
    let mut intra = Box::<CuDecision>::default();
    let mut moved = Box::<InterCuDecision>::default();
    let init = match kind {
        Kind::Idr | Kind::I => 0,
        Kind::P => 1,
        Kind::B => 2,
    };
    let mut cx = Contexts::new(init, qp);
    let mut tc = TreeCtx::new(&g);
    let ctbs = (g.ctbs_wide * g.ctbs_high) as usize;
    let side = 1usize << (g.log2_ctb - 3);
    let mut ctu: Vec<TreeCu<Unit>> = Vec::with_capacity(side * side);
    {
        let mut e = crate::cabac_enc::CabacWriter::new(&mut w);
        for addr in 0..ctbs {
            let (cxu, cy) = (addr % g.ctbs_wide as usize, addr / g.ctbs_wide as usize);
            write_sao_for(
                &mut e,
                &mut cx,
                plan.as_ref(),
                addr,
                cxu,
                cy,
                g.bit_depth,
                1,
            );
            ctu.clear();
            let mut at = tail.first[addr] as usize;
            let mut z = 0;
            while z < side * side {
                let (dx, dy) = cell_of(z as u32);
                let (x, y) = (cxu * side + dx as usize, cy * side + dy as usize);
                if 8 * x >= pw || 8 * y >= ph {
                    z += 1;
                    continue;
                }
                let cell = y * wide + x;
                let mut u = units[cell];
                let head = tail.words[at];
                let mut first = at + 1;
                if u.kind == INTRA {
                    // The modes it ended with.
                    let mut pair = || {
                        let v = tail.words[first];
                        first += 1;
                        ([v & 63, v >> 6 & 63].map(|m| m as u8), (v >> 12) as u8)
                    };
                    let ([a, b], chroma) = pair();
                    let [c, d] = if u.shape == NXN { pair().0 } else { [a; 2] };
                    (u.modes, u.chroma) = ([a, b, c, d], chroma);
                }
                let u = &u;
                at = each_block(u, head, &tail.words, first, |_, _, _, _| ());
                let mut d = Unit {
                    u: *u,
                    head,
                    at: first,
                    kind: InterCuKind::UseIntra,
                };
                if u.kind == INTER {
                    d.kind = prediction.spell(u, 8 * x, 8 * y, d.coded());
                }
                ctu.push(TreeCu {
                    x0: 8 * x,
                    y0: 8 * y,
                    log2: u32::from(u.log2),
                    depth: g.log2_ctb - u32::from(u.log2),
                    bits: 0.0,
                    d,
                });
                z += 1 << (2 * (u.log2 - 3));
            }
            write_tree(
                &mut e,
                &mut cx,
                &ctu,
                (cxu << g.log2_ctb, cy << g.log2_ctb),
                g.log2_ctb,
                &mut tc,
                None,
                &mut |e, cx, cu, left, above, _| {
                    let u = &cu.d.u;
                    let head = cu.d.head;
                    let flags = |comp: usize| (head >> (4 * comp)) & 15;
                    let quarters = [0, 1, 2, 3];
                    if u.kind == INTRA {
                        let d = &mut *intra;
                        d.log2_cu = u32::from(u.log2);
                        d.sign_hiding = true;
                        d.nxn = u.shape == NXN;
                        d.split_tu = u.shape == QUARTERS;
                        d.qp_y = qp;
                        d.luma_modes = u.modes;
                        d.chroma_syntax = u.chroma;
                        d.chroma_mode = chroma_mode(u);
                        for i in quarters {
                            d.cbf_luma[4 * i] = flags(0) >> i & 1 != 0;
                        }
                        for c in 0..2 {
                            d.cbf_chroma[c] = flags(c + 1) != 0;
                            d.cbf_chroma_tu[c] =
                                quarters.map(|i| d.split_tu && flags(c + 1) >> i & 1 != 0);
                        }
                        each_block(u, head, &tail.words, cu.d.at, |comp, i, log2, words| {
                            let to = if comp == 0 {
                                &mut d.luma
                            } else {
                                &mut d.chroma[comp - 1]
                            };
                            unpack(words, log2, &mut to[i << (2 * log2)..]);
                        });
                        let parts = if d.nxn { 4 } else { 1 };
                        let size = (1usize << u.log2) / if d.nxn { 2 } else { 1 };
                        for i in 0..parts {
                            let (x, y) = (cu.x0 + (i & 1) * size, cu.y0 + (i >> 1) * size);
                            let near = |there: bool, x: usize, y: usize| {
                                if there {
                                    u32::from(modes[(y >> 2) * w4 + (x >> 2)])
                                } else {
                                    1
                                }
                            };
                            let a = near(x > 0, x.wrapping_sub(1), y);
                            // Never from the CTB row above.
                            let b = near(y & ((1 << g.log2_ctb) - 1) != 0, x, y.wrapping_sub(1));
                            d.luma_syntax[i] = as_syntax(u.modes[i], mpm_from_pair(a, b));
                            PicInfo::fill4(&mut modes, w4, x, y, size, size, u.modes[i]);
                        }
                        if inter {
                            write_cu_intra_in_p(e, cx, d, left, above, 1, false, None);
                        } else {
                            write_cu_intra_i(e, cx, d, false, 1, None);
                        }
                    } else {
                        let d = &mut *moved;
                        d.log2_cu = u32::from(u.log2);
                        d.sign_hiding = true;
                        d.qp_y = qp;
                        d.kind = cu.d.kind;
                        let refs = u
                            .motion
                            .refs
                            .map(|r| if r == NO_REF { -1 } else { r as i8 });
                        [d.ref_idx, d.ref_idx_l1] = refs;
                        [d.mv, d.mv_l1] = u.motion.mv.map(vector);
                        d.rqt_root_cbf = cu.d.coded();
                        d.split_tu = head & PACKED_QUARTERS != 0;
                        d.cbf_luma = flags(0) != 0;
                        d.cbf_luma_tu = quarters.map(|i| flags(0) >> i & 1 != 0);
                        for c in 0..2 {
                            d.cbf_chroma[c] = flags(c + 1) != 0;
                            d.cbf_chroma_tu[c] = quarters.map(|i| flags(c + 1) >> i & 1 != 0);
                        }
                        each_block(u, head, &tail.words, cu.d.at, |comp, i, log2, words| {
                            let to = if comp == 0 {
                                &mut d.luma
                            } else {
                                &mut d.chroma[comp - 1]
                            };
                            unpack(words, log2, &mut to[i << (2 * log2)..]);
                        });
                        write_cu_inter(e, cx, d, left, above, 1, false, None, nref, cu.depth, is_b);
                    }
                },
            );
            e.encode_terminate(u32::from(addr + 1 == ctbs));
        }
    }
    w.align_zero();
    let mut out = before;
    out.extend_from_slice(&syn::annexb(nal, &w.into_nal()));
    out
}
