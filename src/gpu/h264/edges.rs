//! Boundary strengths and the order edges are filtered in.
//!
//! The standard filters macroblocks in raster order, each over what the
//! ones before left. A macroblock's left edge changes the three columns of
//! its left neighbour nearest to it, and its top edge the three rows of its
//! upper one; nothing else crosses a macroblock boundary. So it has to come
//! after its left neighbour if it has a left edge, and if it has a top edge
//! after its upper neighbour, and after the upper right one if that has a
//! left edge: those three columns end in rows this top edge reads. The
//! level is one more than the highest of these. In an MBAFF frame the same
//! holds for macroblock pairs, the bottom one coming after the top one.

use super::kernels::{DbMb, Edge, Range};
use super::record::Recorder;
use crate::h264::deblock::{DeblockParams, Side, bs_mbaff, internal_edge, mb_strengths};
use crate::h264::frame::Frame;
use crate::h264::mb::PicInfo;
use crate::picture::ChromaFormat;
use crate::sample::Sample;

/// Marks in [`Recorder::mb_level`] a macroblock with a left edge.
const HAS_LEFT: u32 = 1 << 31;

/// A byte per strength to four bits.
fn nibbles(bs: u32) -> u16 {
    ((bs & 0xf) | (bs >> 4 & 0xf0) | (bs >> 8 & 0xf00) | (bs >> 12 & 0xf000)) as u16
}

impl Recorder {
    /// The records of a picture that is no MBAFF frame.
    pub(super) fn edges<S: Sample>(
        &mut self,
        frame: &Frame<S>,
        info: &PicInfo,
        slices: &[DeblockParams],
        plane: usize,
    ) {
        let (mbw, mbh) = (info.mb_width, info.mb_height);
        let c422 = frame.chroma == ChromaFormat::Yuv422;
        self.mb_level.clear();
        self.mb_level.resize(mbw * mbh, 0);
        for addr in 0..mbw * mbh {
            let m = &info.mbs[addr];
            if !m.decoded {
                continue;
            }
            let par = slices[m.slice as usize];
            if par.disable_idc == 1 {
                continue;
            }
            let Some(s) = mb_strengths(frame, info, slices, addr, c422) else {
                continue;
            };
            let (x, y) = (addr % mbw, addr / mbw);
            let of = |a: usize| self.mb_level[a] & !HAS_LEFT;
            let mut level = 0;
            if s.v[0] != 0 {
                level = of(s.left);
            }
            if s.h[0] != 0 {
                level = level.max(of(s.above));
                if x + 1 < mbw && self.mb_level[s.above + 1] & HAS_LEFT != 0 {
                    level = level.max(of(s.above + 1));
                }
            }
            level += 1;
            self.mb_level[addr] = level | if s.v[0] != 0 { HAS_LEFT } else { 0 };
            let qp = |a: usize| {
                let m = &info.mbs[a];
                [m.qp, m.qpc[0], m.qpc[1]]
            };
            // A colour plane on its own is a luma plane.
            let qp = |a: usize| {
                if self.separate {
                    [info.mbs[a].qp; 3]
                } else {
                    qp(a)
                }
            };
            let rec = DbMb {
                x: x as u16,
                y: y as u16,
                v: s.v.map(nibbles),
                h: s.h.map(nibbles),
                qp: qp(addr),
                qp_left: qp(s.left),
                qp_above: qp(s.above),
                offset_a: par.offset_a as i8,
                offset_b: par.offset_b as i8,
                flags: u8::from(!s.internal_odd) | (plane as u8) << 1,
            };
            self.deblock.push(level, rec);
        }
    }

    /// The edges of an MBAFF frame (see `deblock_mbaff_pairs`, which this
    /// follows edge by edge).
    pub(super) fn mbaff_edges<S: Sample>(
        &mut self,
        frame: &Frame<S>,
        info: &PicInfo,
        slices: &[DeblockParams],
        plane: usize,
    ) {
        let (mbw, pairs) = (info.mb_width, info.mb_height / 2);
        self.mb_level.clear();
        self.mb_level.resize(mbw * pairs, 0);
        for pair in 0..mbw * pairs {
            let (x, y) = (pair % mbw, pair / mbw);
            let mut level = 0;
            if x > 0 {
                level = self.mb_level[pair - 1];
            }
            if y > 0 {
                level = level.max(self.mb_level[pair - mbw]);
                if x + 1 < mbw {
                    level = level.max(self.mb_level[pair - mbw + 1]);
                }
            }
            for bottom in 0..2 {
                if self.mbaff_mb(frame, info, slices, plane, (x, y, bottom), level + 1) {
                    level += 1;
                }
            }
            self.mb_level[pair] = level;
        }
    }

    /// One macroblock of a pair; whether it has any edges.
    fn mbaff_mb<S: Sample>(
        &mut self,
        frame: &Frame<S>,
        info: &PicInfo,
        slices: &[DeblockParams],
        first_plane: usize,
        (x, pr, bottom): (usize, usize, usize),
        level: u32,
    ) -> bool {
        struct Line {
            vertical: bool,
            /// Luma position along the edge's direction of travel: the
            /// column of a vertical edge, the row of a horizontal one.
            at: usize,
            /// The first line, and how far apart lines are, in rows of the
            /// macroblock (vertical); rows of the picture from q0 to q1 and
            /// q0's row in the pair (horizontal).
            first: usize,
            step: usize,
            bs: u32,
            pa: usize,
            /// A half edge, of the sort only mixed left edges have.
            half: bool,
        }

        let mbw = info.mb_width;
        let top_addr = 2 * pr * mbw + x;
        let sa = top_addr + bottom * mbw;
        let m = &info.mbs[sa];
        if !m.decoded {
            return false;
        }
        let par = slices[m.slice as usize];
        if par.disable_idc == 1 {
            return false;
        }
        let avail = |t: usize| {
            info.mbs[t].decoded && (par.disable_idc != 2 || info.mbs[t].slice == m.slice)
        };
        let left = (x > 0 && avail(top_addr.wrapping_sub(1))).then(|| top_addr - 1);
        let above = (pr > 0 && avail(top_addr.wrapping_sub(2 * mbw))).then(|| top_addr - 2 * mbw);
        let mf = m.field;
        let bs = |pa: usize, pb: usize, qb: usize, mixed: bool, vertical: bool| -> u8 {
            bs_mbaff(
                frame,
                info,
                slices,
                Side { addr: pa, blk: pb },
                Side { addr: sa, blk: qb },
                mixed,
                vertical,
                info.mbs[pa].nz_mask,
                m.nz_mask,
            )
        };
        let intra = m.kind.is_intra() || par.sp_si;
        let internal = |e: usize, vertical: bool| -> u32 {
            if intra {
                return 0x0303_0303;
            }
            let shift = if vertical { 1 } else { 4 };
            let coef = m.nz_mask | m.nz_mask >> shift;
            let part = m.part_edges[usize::from(!vertical)];
            internal_edge(frame, sa, coef, part, e, vertical, if mf { 2 } else { 4 })
        };

        // Every edge in order, for each plane: where, how many lines a
        // strength covers, the strengths, and the other side.
        let dy = if mf { 2 } else { 1 };
        let mut lines: Vec<(Line, Option<Line>)> = Vec::with_capacity(10);
        if let Some(lt) = left {
            if info.mbs[lt].field == mf {
                let pa = lt + bottom * mbw;
                let b = u32::from_le_bytes(std::array::from_fn(|k| {
                    bs(pa, k * 4 + 3, k * 4, false, true)
                }));
                lines.push((
                    Line {
                        vertical: true,
                        at: 0,
                        first: 0,
                        step: 1,
                        bs: b,
                        pa,
                        half: false,
                    },
                    None,
                ));
            } else {
                // Each line's p samples are one of the two left macroblocks'.
                let mut line_bs = [0u8; 16];
                let mut line_pa = [0usize; 16];
                for k in 0..16 {
                    let (second, row) = if mf {
                        let l = 2 * k + bottom;
                        (l / 16, l % 16)
                    } else {
                        let l = 16 * bottom + k;
                        (l % 2, l / 2)
                    };
                    line_pa[k] = lt + second * mbw;
                    line_bs[k] = bs(line_pa[k], row / 4 * 4 + 3, k / 4 * 4, true, true);
                }
                let half = frame.chroma == ChromaFormat::Yuv420;
                for g in 0..2 {
                    let (first, span) = if mf { (g * 8, 1) } else { (g, 2) };
                    let pack = |at: &dyn Fn(usize) -> usize| {
                        u32::from_le_bytes(std::array::from_fn(|j| line_bs[at(j)]))
                    };
                    let luma = Line {
                        vertical: true,
                        at: 0,
                        first,
                        step: span,
                        bs: pack(&|j| first + span * 2 * j),
                        pa: line_pa[first],
                        half: true,
                    };
                    // A 4:2:0 chroma line takes the strength of the luma
                    // line at its place in the same field.
                    let chroma = half.then(|| {
                        let (first, span) = if mf { (g * 4, 1) } else { (g, 2) };
                        let luma_of = |j: usize| {
                            let k = first + span * j;
                            if !mf && k % 2 == 1 { 2 * k - 1 } else { 2 * k }
                        };
                        Line {
                            vertical: true,
                            at: 0,
                            first,
                            step: span,
                            bs: pack(&luma_of),
                            pa: line_pa[luma_of(0)],
                            half: true,
                        }
                    });
                    lines.push((luma, chroma));
                }
            }
        }
        for e in 1..4 {
            lines.push((
                Line {
                    vertical: true,
                    at: e * 4,
                    first: 0,
                    step: 1,
                    bs: internal(e, true),
                    pa: sa,
                    half: false,
                },
                None,
            ));
        }
        let mut top = |pa: usize, mixed: bool, first: usize, step: usize| {
            let b = u32::from_le_bytes(std::array::from_fn(|k| bs(pa, 12 + k, k, mixed, false)));
            lines.push((
                Line {
                    vertical: false,
                    at: 0,
                    first,
                    step,
                    bs: b,
                    pa,
                    half: false,
                },
                None,
            ));
        };
        if !mf && bottom == 1 {
            top(sa - mbw, false, 0, 1);
        } else if let Some(at) = above {
            let field = info.mbs[at + mbw].field;
            if mf {
                let pa = if field { at + bottom * mbw } else { at + mbw };
                top(pa, !field, 0, 2);
            } else if field {
                // The two fields of the pair above, one after the other.
                top(at, true, 0, 2);
                top(at + mbw, true, 1, 2);
            } else {
                top(at + mbw, false, 0, 1);
            }
        }
        for e in 1..4 {
            lines.push((
                Line {
                    vertical: false,
                    at: e * 4,
                    first: 0,
                    step: dy,
                    bs: internal(e, false),
                    pa: sa,
                    half: false,
                },
                None,
            ));
        }

        let c422 = frame.chroma == ChromaFormat::Yuv422;
        // The software filters only luma of a 4:4:4 MBAFF frame.
        let chroma = c422 || frame.chroma == ChromaFormat::Yuv420;
        let mut any = false;
        for p in 0..if chroma { 3 } else { 1 } {
            let (base, pitch) = self.plane(p + first_plane);
            let (mb_w, mb_h) = match (p, c422) {
                (0, _) => (16, 16),
                (_, true) => (8, 16),
                (_, false) => (8, 8),
            };
            let origin = base
                + (pr * 2 * mb_h + if mf { bottom } else { mb_h * bottom }) as u32 * pitch
                + (x * mb_w) as u32;
            let first = self.edges.len() as u32;
            for (luma, halved) in &lines {
                let l = match halved {
                    Some(c) if p > 0 => c,
                    _ => luma,
                };
                let odd = l.at % 8 != 0;
                let has = match p {
                    0 => !odd || !m.transform_8x8,
                    // The software drops the odd horizontal edges of 4:2:2
                    // chroma nowhere, and has no odd vertical ones.
                    _ => !odd || (c422 && !l.vertical),
                };
                if l.bs == 0 || !has {
                    continue;
                }
                let qp = |a: usize| {
                    let i = &info.mbs[a];
                    i32::from(if p == 0 { i.qp } else { i.qpc[p - 1] })
                };
                let pitch = pitch as usize;
                let (at, along, across, lines) = if l.vertical {
                    let row = l.first * dy * pitch;
                    let lines = if l.half { mb_h / 8 } else { mb_h / 4 };
                    (row + l.at * mb_w / 16, l.step * dy * pitch, 1, lines)
                } else {
                    let row = l.first + l.at * mb_h / 16 * dy;
                    (row * pitch, 1, l.step * pitch, mb_w / 4)
                };
                self.edges.push(Edge {
                    off: origin + at as u32,
                    along: along as u32,
                    across: across as u32,
                    bs: nibbles(l.bs),
                    lines: lines as u8,
                    plane: (p + first_plane) as u8,
                    qp: ((qp(l.pa) + qp(sa) + 1) >> 1) as i8,
                    offset_a: par.offset_a as i8,
                    offset_b: par.offset_b as i8,
                    chroma: u8::from(p > 0),
                });
            }
            let count = self.edges.len() as u32 - first;
            if count > 0 {
                self.ranges.push(level, Range { first, count });
                any = true;
            }
        }
        any
    }
}
