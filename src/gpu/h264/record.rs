//! Writes down what a picture's macroblocks do to its samples.

use std::collections::HashMap;

use super::Geometry;
#[allow(
    clippy::wildcard_imports,
    reason = "the blocks and flags the kernels share with this side"
)]
use super::kernels::*;
use crate::h264::deblock::DeblockParams;
use crate::h264::frame::{Frame, PARITY_FRAME};
use crate::h264::inter::{MbGeom, Weighting};
use crate::h264::intra::{IntraAvail, mode_nxn_available};
use crate::h264::mb::{MbKind, MbLayer, MbNeighbours, PicInfo, SliceCtx, raster_of_blk};
use crate::h264::recon::{
    SliceRefs, accumulate_bypass, hv_mode, intra_avail_4x4, intra_avail_8x8, intra_left_ok,
    intra_ok, mb_geom,
};
use crate::h264::transform::{
    Dequant, chroma_dc_transform_420, chroma_dc_transform_422, luma_dc_transform,
};
use crate::picture::ChromaFormat;
use crate::sample::Sample;
use crate::{Error, Result};

/// The level every part of a plane is finished at: 0 for what the inter and
/// residual launches write, else that of the intra block over it. A cell is
/// `1 << xs` samples wide and `1 << ys` rows high.
#[derive(Default)]
struct LevelMap {
    cells: Vec<u32>,
    per_row: usize,
    xs: u32,
    ys: u32,
    dirty: bool,
}

/// A block's place for the level map: position and size in samples, and the
/// distance between its rows.
#[derive(Clone, Copy)]
struct Place {
    x: usize,
    y: usize,
    step: usize,
    w: usize,
    h: usize,
}

impl LevelMap {
    fn reset(&mut self, w: usize, h: usize, xs: u32, ys: u32) {
        let n = (w >> xs) * (h >> ys);
        if self.dirty || self.cells.len() != n || (self.xs, self.ys) != (xs, ys) {
            self.cells.clear();
            self.cells.resize(n, 0);
        }
        (self.per_row, self.xs, self.ys, self.dirty) = (w >> xs, xs, ys, false);
    }

    fn at(&self, x: usize, y: usize) -> u32 {
        self.cells[(y >> self.ys) * self.per_row + (x >> self.xs)]
    }

    /// Rows of `p` that lie in different cells.
    fn rows(&self, p: Place) -> impl Iterator<Item = usize> + use<> {
        let by = if self.ys == 0 { 1 } else { 1 << self.ys };
        (0..p.h).step_by(by).map(move |i| p.y + i * p.step)
    }

    /// The first level a block at `p` reading the neighbours `avail` names
    /// can run at.
    fn after(&self, p: Place, avail: u32) -> u32 {
        let mut l = 0;
        if avail & A_TOP != 0 {
            let w = if avail & A_TR != 0 { 2 * p.w } else { p.w };
            for x in (p.x..p.x + w).step_by(1 << self.xs) {
                l = l.max(self.at(x, p.y - p.step));
            }
        }
        if avail & A_TL != 0 {
            l = l.max(self.at(p.x - 1, p.y - p.step));
        }
        if avail & A_LEFT != 0 {
            for y in self.rows(p) {
                l = l.max(self.at(p.x - 1, y));
            }
        }
        l + 1
    }

    fn set(&mut self, p: Place, level: u32) {
        self.dirty = true;
        for y in self.rows(p) {
            let row = (y >> self.ys) * self.per_row;
            self.cells[row + (p.x >> self.xs)..=row + ((p.x + p.w - 1) >> self.xs)].fill(level);
        }
    }
}

/// Commands to run level by level.
pub(super) struct Levels<T> {
    items: Vec<T>,
    level: Vec<u32>,
    /// `items` by level, once [`Levels::sort`] ran.
    pub sorted: Vec<T>,
    /// Where level `l + 1` starts and ends.
    pub starts: Vec<u32>,
}

impl<T> Default for Levels<T> {
    fn default() -> Self {
        Levels {
            items: Vec::new(),
            level: Vec::new(),
            sorted: Vec::new(),
            starts: Vec::new(),
        }
    }
}

impl<T: Copy> Levels<T> {
    fn clear(&mut self) {
        self.items.clear();
        self.level.clear();
        self.sorted.clear();
        self.starts.clear();
    }

    /// Adds a command at `level`, 1 or later.
    pub fn push(&mut self, level: u32, item: T) {
        self.items.push(item);
        self.level.push(level - 1);
    }

    fn sort(&mut self) {
        let n = self.level.iter().max().map_or(0, |&m| m as usize + 1);
        self.starts.resize(n + 1, 0);
        for &l in &self.level {
            self.starts[l as usize + 1] += 1;
        }
        for l in 0..n {
            self.starts[l + 1] += self.starts[l];
        }
        self.sorted.extend_from_slice(&self.items);
        let mut at = self.starts.clone();
        for (&l, &i) in self.level.iter().zip(&self.items) {
            self.sorted[at[l as usize] as usize] = i;
            at[l as usize] += 1;
        }
    }

    /// Per level, the first command and how many.
    pub fn launches(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.starts.windows(2).map(|w| (w[0], w[1] - w[0]))
    }
}

/// Where a part of a picture's commands ends. A picture is one part unless
/// a macroblock is decoded twice, which a damaged stream can do: the second
/// time has to come after everything the first one did.
#[derive(Clone, Copy, Default)]
pub(super) struct Part {
    pub mc: u32,
    pub residual: u32,
    /// The highest intra level so far.
    pub level: u32,
}

/// One picture's commands. Kept and reused for its allocations.
#[derive(Default)]
pub(crate) struct Recorder {
    /// The picture's planes.
    pub(super) geo: Option<Geometry>,
    /// The slot it is reconstructed in.
    pub(super) slot: u32,
    /// 0 / 1 a field, [`PARITY_FRAME`].
    pub(super) parity: u8,
    pub(super) mbaff: bool,
    /// The sample type is 8 bits.
    pub(super) narrow: bool,
    pub(super) separate: bool,
    pub(super) chroma: Option<ChromaFormat>,
    pub(super) depth: [u32; 2],
    /// Reference pictures: slot and parity.
    pub(super) views: Vec<(u32, u8)>,
    pub(super) weights: Vec<Weight>,
    weight_index: HashMap<Weight, u32>,
    pub(super) mc: Vec<Mc>,
    pub(super) residual: Vec<Blk>,
    pub(super) coefs: Vec<i16>,
    pub(super) intra: Levels<Blk>,
    pub(super) deblock: Levels<DbMb>,
    pub(super) ranges: Levels<Range>,
    pub(super) edges: Vec<Edge>,
    /// The parts, each by its end.
    pub(super) parts: Vec<Part>,
    /// The highest intra level, and that of the parts before this one.
    top_level: u32,
    base_level: u32,
    /// Per macroblock of each colour plane, whether this part has it: 0, or
    /// 1 as a frame macroblock and 2 as a field one.
    seen: Vec<u8>,
    luma_levels: [LevelMap; 3],
    chroma_levels: LevelMap,
    /// Each plane's first sample and row distance in this picture (a field
    /// picture's are its field's).
    base: [u32; 3],
    pitch: [u32; 3],
    /// Levels of macroblocks, for the deblocking records.
    pub(super) mb_level: Vec<u32>,
}

/// The flags of what an `Intra_NxN` block of `mode` reads, of what there is.
pub(super) fn nxn_reads(mode: u8, av: IntraAvail, eight: bool) -> u32 {
    let (top, left, corner) = match mode {
        0 | 3 | 7 => (true, false, false),
        1 | 8 => (false, true, false),
        2 => (true, true, false),
        _ => (true, true, true),
    };
    let (top, left) = (top && av.top, left && av.left);
    // The 8x8 edge filter reaches one sample past what the mode uses.
    let tr = top && av.top_right && (eight || matches!(mode, 3 | 7));
    let tl = av.top_left && (corner || (eight && (top || left)));
    flags_of(top, left, tl, tr)
}

#[allow(
    clippy::fn_params_excessive_bools,
    reason = "one per neighbour, in the order of the flags"
)]
pub(super) fn flags_of(top: bool, left: bool, tl: bool, tr: bool) -> u32 {
    let bit = |on: bool, f: u32| if on { f } else { 0 };
    bit(top, A_TOP) | bit(left, A_LEFT) | bit(tl, A_TL) | bit(tr, A_TR)
}

fn missing(what: &str) -> Error {
    Error::bitstream(format!("{what} prediction without its neighbours"))
}

impl Recorder {
    /// Starts a picture of `cur`'s shape in `slot`.
    pub fn start<S: Sample>(&mut self, geo: Geometry, slot: u32, parity: u8, cur: &Frame<S>) {
        self.geo = Some(geo);
        self.slot = slot;
        self.parity = parity;
        self.mbaff = cur.mbaff && parity == PARITY_FRAME;
        self.narrow = S::BYTES == 1;
        self.separate = cur.colour_planes.is_some();
        self.chroma = Some(cur.chroma);
        self.depth = if self.separate {
            [cur.bit_depth; 2]
        } else {
            [cur.bit_depth, cur.chroma_bit_depth()]
        };
        self.views.clear();
        self.weights.clear();
        self.weight_index.clear();
        self.mc.clear();
        self.residual.clear();
        self.coefs.clear();
        self.intra.clear();
        self.deblock.clear();
        self.ranges.clear();
        self.edges.clear();
        self.parts.clear();
        (self.top_level, self.base_level) = (0, 0);
        self.reset_part(geo);
        let field = parity != PARITY_FRAME;
        for p in 0..3 {
            self.base[p] = geo.off[p] + if parity == 1 { geo.width[p] } else { 0 };
            self.pitch[p] = geo.width[p] << u32::from(field);
        }
    }

    /// Nothing of the picture is decoded in this part yet.
    fn reset_part(&mut self, geo: Geometry) {
        let field = self.parity != PARITY_FRAME;
        // A field macroblock's blocks are on every other row: cells are
        // single rows in an MBAFF frame.
        let ys = if self.mbaff { 0 } else { 2 };
        let h = geo.height[0] as usize >> u32::from(field);
        let n = if self.separate { 3 } else { 1 };
        for m in &mut self.luma_levels[..n] {
            m.reset(geo.width[0] as usize, h, 2, ys);
        }
        if matches!(
            self.chroma,
            Some(ChromaFormat::Yuv420 | ChromaFormat::Yuv422)
        ) {
            let h = geo.height[1] as usize >> u32::from(field);
            self.chroma_levels.reset(geo.width[1] as usize, h, 3, ys);
        }
        self.seen.clear();
        let mbs = (geo.width[0] / 16 * (geo.height[0] / 16)) as usize;
        self.seen.resize(mbs * n, 0);
    }

    /// Notes that the macroblock at `addr` of plane `k` is decoded, in a
    /// new part if it was before.
    fn note(&mut self, k: usize, addr: usize, mbw: usize, field: bool) {
        let mbs = self.seen.len() / if self.separate { 3 } else { 1 };
        let kind = 1 + u8::from(field);
        let at = k * mbs + addr;
        let mut again = self.seen[at] != 0;
        if self.mbaff {
            // The pair's other macroblock covers these rows too if it is of
            // the other kind.
            let other = k * mbs
                + if (addr / mbw).is_multiple_of(2) {
                    addr + mbw
                } else {
                    addr - mbw
                };
            again |= self.seen[other] != 0 && self.seen[other] != kind;
        }
        if again {
            self.close_part();
            self.reset_part(self.geo.expect("started"));
        }
        self.seen[at] = kind;
    }

    fn close_part(&mut self) {
        self.parts.push(Part {
            mc: self.mc.len() as u32,
            residual: self.residual.len() as u32,
            level: self.top_level,
        });
        self.base_level = self.top_level;
    }

    /// Adds an intra command at `level` of this part.
    fn push_intra(&mut self, level: u32, b: Blk) {
        let level = self.base_level + level;
        self.top_level = self.top_level.max(level);
        self.intra.push(level, b);
    }

    /// The planes one inter command or deblocking record stands for.
    pub(super) fn planes(&self) -> u32 {
        if self.separate || self.chroma == Some(ChromaFormat::Monochrome) {
            1
        } else {
            3
        }
    }

    /// Puts the commands in launch order.
    pub fn finish(&mut self) {
        self.close_part();
        self.intra.sort();
        self.deblock.sort();
        self.ranges.sort();
    }

    /// What [`crate::h264::recon::reconstruct`] does, written down.
    pub fn macroblock<S: Sample>(
        &mut self,
        ctx: &SliceCtx,
        dq: &Dequant,
        cur: &Frame<S>,
        info: &PicInfo,
        nb: &MbNeighbours,
        layer: &MbLayer,
        refs: &SliceRefs<S>,
    ) -> Result<()> {
        let geom = mb_geom(ctx, cur, info, nb, layer, refs);
        self.note(ctx.scaling_plane, nb.addr, info.mb_width, geom.step == 2);
        if !layer.kind.is_intra() {
            self.inter(ctx, layer, refs, geom);
            self.inter_residual(ctx, dq, cur.chroma, layer, geom);
            return Ok(());
        }
        // 4:4:4 codes all three planes as luma.
        let planes = if cur.chroma == ChromaFormat::Yuv444 {
            3
        } else {
            1
        };
        match layer.kind {
            MbKind::IPcm => {
                self.pcm(ctx, cur.chroma, layer, geom);
                return Ok(());
            }
            MbKind::I16x16 => {
                let av = IntraAvail {
                    top: intra_ok(info, ctx, nb.b),
                    left: intra_left_ok(info, ctx, nb, 0, 16),
                    top_left: intra_ok(info, ctx, nb.d),
                    top_right: false,
                };
                self.i16x16(ctx, dq, layer, geom, av, planes)?;
            }
            _ => {
                let eight = layer.kind == MbKind::I8x8;
                for p in 0..planes {
                    for blk in 0..if eight { 4 } else { 16 } {
                        let (raster, av) = if eight {
                            let raster = (blk >> 1) * 8 + (blk & 1) * 2;
                            (raster, intra_avail_8x8(info, ctx, nb, blk))
                        } else {
                            let r = raster_of_blk(blk);
                            (r, intra_avail_4x4(info, ctx, nb, r % 4, r / 4))
                        };
                        self.nxn(ctx, layer, geom, p, raster, av, eight)?;
                    }
                }
            }
        }
        self.intra_chroma(ctx, dq, cur.chroma, info, nb, layer, geom)
    }

    // ------------------------------------------------------------------
    // Residual values
    // ------------------------------------------------------------------

    /// Stores `v`; the flag for how, and where.
    fn values(&mut self, v: &[i32]) -> (u32, u32) {
        let at = self.coefs.len() as u32;
        if self.narrow {
            // As the software's 16-bit kernels take them.
            self.coefs
                .extend(v.iter().map(|&c| c.clamp(-32768, 32767) as i16));
            (0, at)
        } else if v.iter().all(|&c| c == i32::from(c as i16)) {
            self.coefs.extend(v.iter().map(|&c| c as i16));
            (0, at)
        } else {
            self.coefs
                .extend(v.iter().flat_map(|&c| [c as i16, (c >> 16) as i16]));
            (WIDE, at)
        }
    }

    /// The residual of a transform block of dequantised coefficients, its
    /// DC given apart or not: `(flags, coef)`.
    fn transform(&mut self, c: &[i32], dc: Option<i32>) -> (u32, u32) {
        let eight = c.len() == 64;
        let first = match (dc, self.narrow) {
            (Some(d), true) => i32::from(d as i16),
            (Some(d), false) => d,
            (None, true) => c[0].clamp(-32768, 32767),
            (None, false) => c[0],
        };
        if c[1..].iter().all(|&v| v == 0) {
            let v = if self.narrow {
                i32::from((first as i16).wrapping_add(32) >> 6)
            } else {
                first.wrapping_add(32) >> 6
            };
            return match v {
                0 => (T_NONE, 0),
                v => (if eight { T_DC8 } else { T_DC4 }, v as u32),
            };
        }
        let mut all = [0i32; 64];
        all[..c.len()].copy_from_slice(c);
        all[0] = first;
        let (wide, at) = self.values(&all[..c.len()]);
        (if eight { T_IDCT8 } else { T_IDCT4 } | wide, at)
    }

    /// The residual of a lossless block: what to add, sample by sample.
    fn lossless(&mut self, r: &[i32]) -> (u32, u32) {
        if r.iter().all(|&v| v == 0) {
            return (T_NONE, 0);
        }
        // Sums of 16-bit levels; clamping them could change a sample.
        let narrow = std::mem::replace(&mut self.narrow, false);
        let (wide, at) = self.values(r);
        self.narrow = narrow;
        (if r.len() == 64 { T_ADD8 } else { T_ADD4 } | wide, at)
    }

    /// An SP / SI block's quantisers and levels.
    fn switching(&mut self, kind: u32, head: [i32; 3], levels: &[&[i32]]) -> (u32, u32) {
        let mut v = head.to_vec();
        for l in levels {
            v.extend_from_slice(l);
        }
        let narrow = std::mem::replace(&mut self.narrow, false);
        let (wide, at) = self.values(&v);
        self.narrow = narrow;
        (kind | wide, at)
    }

    // ------------------------------------------------------------------
    // Blocks
    // ------------------------------------------------------------------

    /// The macroblock's place in luma-shaped plane `p`.
    fn luma_place(&self, p: usize, g: MbGeom) -> (u32, u32) {
        let off = self.base[p] + g.y_dst as u32 * self.pitch[p] + g.x as u32;
        (off, self.pitch[p] * g.step as u32)
    }

    /// The macroblock's place in 4:2:0 or 4:2:2 chroma plane `p`.
    fn chroma_place(&self, p: usize, g: MbGeom) -> (u32, u32) {
        let off = self.base[p] + g.yc_dst as u32 * self.pitch[p] + g.x as u32 / 2;
        (off, self.pitch[p] * g.step as u32)
    }

    fn add(&mut self, off: u32, stride: u32, plane: usize, (flags, coef): (u32, u32)) {
        if flags != T_NONE {
            self.residual.push(Blk {
                off,
                stride,
                coef,
                flags: flags | (plane as u32) << S_PLANE,
            });
        }
    }

    fn pcm(&mut self, ctx: &SliceCtx, chroma: ChromaFormat, layer: &MbLayer, g: MbGeom) {
        let mut at = 0;
        let mut plane = |r: &mut Self, p: usize, (off, stride): (u32, u32), w: usize, h: usize| {
            for (by, bx) in (0..h / 8).flat_map(|y| (0..w / 8).map(move |x| (y, x))) {
                let first = r.coefs.len() as u32;
                for y in 0..8 {
                    let s = at + (by * 8 + y) * w + bx * 8;
                    let row = &layer.pcm[s..s + 8];
                    r.coefs.extend(row.iter().map(|&v| v as i16));
                }
                let o = off + (by * 8) as u32 * stride + (bx * 8) as u32;
                r.add(o, stride, p, (T_SET8, first));
            }
            at += w * h;
        };
        let k = ctx.scaling_plane;
        plane(self, k, self.luma_place(k, g), 16, 16);
        let (w, h) = match chroma {
            ChromaFormat::Monochrome => return,
            ChromaFormat::Yuv420 => (8, 8),
            ChromaFormat::Yuv422 => (8, 16),
            ChromaFormat::Yuv444 => (16, 16),
        };
        for p in 1..3 {
            let place = if w == 16 {
                self.luma_place(p, g)
            } else {
                self.chroma_place(p, g)
            };
            plane(self, p, place, w, h);
        }
    }

    fn i16x16(
        &mut self,
        ctx: &SliceCtx,
        dq: &Dequant,
        layer: &MbLayer,
        g: MbGeom,
        av: IntraAvail,
        planes: usize,
    ) -> Result<()> {
        let mode = layer.intra16_mode;
        let reads = match mode {
            0 if av.top => flags_of(true, false, false, false),
            1 if av.left => flags_of(false, true, false, false),
            2 => flags_of(av.top, av.left, false, false),
            3 if av.top && av.left && av.top_left => flags_of(true, true, true, false),
            _ => return Err(missing("Intra_16x16")),
        };
        let place = Place {
            x: g.x,
            y: g.y_dst,
            step: g.step,
            w: 16,
            h: 16,
        };
        let level = self.luma_levels[ctx.scaling_plane].after(place, reads);
        for p in 0..planes {
            let k = p + ctx.scaling_plane;
            let (off, stride) = self.luma_place(k, g);
            let qp = [layer.qp_prime, layer.qpc_prime[0], layer.qpc_prime[1]][p];
            let mut dc = layer.dc[p];
            let mut lossless = [0i32; 256];
            if layer.bypass {
                for (i, r) in lossless.iter_mut().enumerate() {
                    let (x, y) = (i % 16, i / 16);
                    let blk = y / 4 * 4 + x / 4;
                    let pos = y % 4 * 4 + x % 4;
                    *r = if pos == 0 {
                        dc[blk]
                    } else {
                        layer.coef[p][blk * 16 + pos]
                    };
                }
                accumulate_bypass(&mut lossless, 16, 16, hv_mode(mode));
            } else {
                luma_dc_transform(&mut dc, dq.scale4[k][(qp % 6) as usize][0], qp);
            }
            for blk in 0..16 {
                let (bx, by) = (blk % 4, blk / 4);
                let (t, coef) = if layer.bypass {
                    self.lossless(&sub_block(&lossless, 16, bx * 4, by * 4))
                } else {
                    self.transform(&layer.coef[p][blk * 16..blk * 16 + 16], Some(dc[blk]))
                };
                self.push_intra(
                    level,
                    Blk {
                        off,
                        stride,
                        coef,
                        flags: t
                            | (k as u32) << S_PLANE
                            | P_16X16 << S_PRED
                            | u32::from(mode) << S_MODE
                            | reads
                            | (bx as u32) << S_BX
                            | (by as u32) << S_BY,
                    },
                );
            }
        }
        self.luma_levels[ctx.scaling_plane].set(place, level);
        Ok(())
    }

    /// An `Intra_4x4` or `Intra_8x8` block, at 4x4 block `raster`.
    #[allow(clippy::too_many_arguments)]
    fn nxn(
        &mut self,
        ctx: &SliceCtx,
        layer: &MbLayer,
        g: MbGeom,
        p: usize,
        raster: usize,
        av: IntraAvail,
        eight: bool,
    ) -> Result<()> {
        let (bx, by) = (raster % 4, raster / 4);
        let n = if eight { 8 } else { 4 };
        let mode = layer.intra_modes[raster];
        if !mode_nxn_available(mode, av) {
            return Err(missing(if eight { "Intra_8x8" } else { "Intra_4x4" }));
        }
        let reads = nxn_reads(mode, av, eight);
        let k = p + ctx.scaling_plane;
        let nz = |b: usize| layer.nz[p][b] != 0;
        let coefs = if eight {
            let blk8 = by + bx / 2;
            &layer.coef[p][blk8 * 64..blk8 * 64 + 64]
        } else {
            &layer.coef[p][raster * 16..raster * 16 + 16]
        };
        let coded = if eight {
            nz(raster) || nz(raster + 1) || nz(raster + 4) || nz(raster + 5)
        } else {
            nz(raster)
        };
        let (t, coef) = if layer.kind == MbKind::Si {
            self.switching(T_SP4, [layer.qp_prime, ctx.sp_qs, 1], &[coefs])
        } else if !coded {
            (T_NONE, 0)
        } else if layer.bypass {
            let mut r = [0i32; 64];
            r[..n * n].copy_from_slice(coefs);
            accumulate_bypass(&mut r[..n * n], n, n, hv_mode(mode));
            self.lossless(&r[..n * n])
        } else {
            self.transform(coefs, None)
        };
        let place = Place {
            x: g.x + bx * 4,
            y: g.y_dst + by * 4 * g.step,
            step: g.step,
            w: n,
            h: n,
        };
        // The planes of a 4:4:4 picture have the same modes, so the levels
        // luma has set are theirs too; they read them before that.
        let map = &mut self.luma_levels[ctx.scaling_plane];
        let level = if p == 0 {
            let level = map.after(place, reads);
            map.set(place, level);
            level
        } else {
            map.at(place.x, place.y)
        };
        let (off, stride) = self.luma_place(k, g);
        let class = if eight { P_8X8 } else { P_4X4 };
        self.push_intra(
            level,
            Blk {
                off: off + (by * 4) as u32 * stride + (bx * 4) as u32,
                stride,
                coef,
                flags: t
                    | (k as u32) << S_PLANE
                    | class << S_PRED
                    | u32::from(mode) << S_MODE
                    | reads,
            },
        );
        Ok(())
    }

    /// 4:2:0 and 4:2:2 chroma of an intra macroblock.
    #[allow(clippy::too_many_arguments)]
    fn intra_chroma(
        &mut self,
        ctx: &SliceCtx,
        dq: &Dequant,
        chroma: ChromaFormat,
        info: &PicInfo,
        nb: &MbNeighbours,
        layer: &MbLayer,
        g: MbGeom,
    ) -> Result<()> {
        let h = match chroma {
            ChromaFormat::Yuv420 => 8usize,
            ChromaFormat::Yuv422 => 16,
            _ => return Ok(()),
        };
        let av = IntraAvail {
            top: intra_ok(info, ctx, nb.b),
            left: intra_left_ok(info, ctx, nb, 0, 16),
            top_left: intra_ok(info, ctx, nb.d),
            top_right: false,
        };
        // DC takes each block row's left samples on their own.
        let per_block = 4 * 16 / h as i32;
        let mut rows = 0u32;
        for i in 0..h as i32 / 4 {
            if intra_left_ok(info, ctx, nb, i * per_block, (i + 1) * per_block) {
                rows |= 1 << i;
            }
        }
        let reads = match layer.chroma_mode {
            0 => flags_of(av.top, rows != 0, false, false) | rows << S_ROWS,
            1 if av.left => flags_of(false, true, false, false),
            2 if av.top => flags_of(true, false, false, false),
            3 if av.top && av.left && av.top_left => flags_of(true, true, true, false),
            _ => return Err(missing("chroma")),
        };
        let place = Place {
            x: g.x / 2,
            y: g.yc_dst,
            step: g.step,
            w: 8,
            h,
        };
        let level = self.chroma_levels.after(place, reads);
        let si = layer.kind == MbKind::Si;
        let coded = layer.cbp & 0x30 != 0 && !si;
        for comp in 0..2 {
            let (off, stride) = self.chroma_place(1 + comp, g);
            let mut parts = [(T_NONE, 0); 8];
            if coded {
                self.chroma_residual(dq, layer, comp, h, true, &mut parts);
            }
            for (blk, &(t, coef)) in parts[..h / 2].iter().enumerate() {
                let class = if h == 8 { P_C8 } else { P_C16 };
                self.push_intra(
                    level,
                    Blk {
                        off,
                        stride,
                        coef,
                        flags: t
                            | (1 + comp as u32) << S_PLANE
                            | class << S_PRED
                            | u32::from(layer.chroma_mode) << S_MODE
                            | reads
                            | (blk as u32 % 2) << S_BX
                            | (blk as u32 / 2) << S_BY,
                    },
                );
            }
            if si {
                // The switching transform needs the whole 8x8 predicted.
                let (t, coef) = self.sp_chroma(ctx, layer, comp, true);
                self.push_intra(
                    level + 1,
                    Blk {
                        off,
                        stride,
                        coef,
                        flags: t | (1 + comp as u32) << S_PLANE,
                    },
                );
            }
        }
        self.chroma_levels.set(place, level + u32::from(si));
        Ok(())
    }

    /// The residual of each 4x4 block of chroma component `comp`.
    fn chroma_residual(
        &mut self,
        dq: &Dequant,
        layer: &MbLayer,
        comp: usize,
        h: usize,
        intra: bool,
        out: &mut [(u32, u32); 8],
    ) {
        let (ac, mut dc) = (&layer.chroma_ac[comp], layer.chroma_dc[comp]);
        if layer.bypass {
            let mut r = [0i32; 128];
            for (i, r) in r[..8 * h].iter_mut().enumerate() {
                let (x, y) = (i % 8, i / 8);
                let blk = y / 4 * 2 + x / 4;
                let pos = y % 4 * 4 + x % 4;
                *r = if pos == 0 { dc[blk] } else { ac[blk][pos] };
            }
            let hor = match (intra, layer.chroma_mode) {
                (true, 1) => Some(true),
                (true, 2) => Some(false),
                _ => None,
            };
            accumulate_bypass(&mut r[..8 * h], 8, h, hor);
            for (blk, o) in out[..h / 2].iter_mut().enumerate() {
                *o = self.lossless(&sub_block(&r, 8, blk % 2 * 4, blk / 2 * 4));
            }
            return;
        }
        let scale = &dq.scale4[if intra { 1 + comp } else { 4 + comp }];
        let qp = layer.qpc_prime[comp];
        if h == 16 {
            chroma_dc_transform_422(&mut dc, scale[((qp + 3) % 6) as usize][0], qp);
        } else {
            let mut dc4 = [dc[0], dc[1], dc[2], dc[3]];
            chroma_dc_transform_420(&mut dc4, scale[(qp % 6) as usize][0], qp);
            dc[..4].copy_from_slice(&dc4);
        }
        for (blk, o) in out[..h / 2].iter_mut().enumerate() {
            *o = self.transform(&ac[blk], Some(dc[blk]));
        }
    }

    fn sp_chroma(
        &mut self,
        ctx: &SliceCtx,
        layer: &MbLayer,
        comp: usize,
        switching: bool,
    ) -> (u32, u32) {
        let ac = &layer.chroma_ac[comp];
        self.switching(
            T_SPC,
            [
                layer.qpc_prime[comp],
                ctx.sp_qsc[comp],
                i32::from(switching),
            ],
            &[&layer.chroma_dc[comp][..4], &ac[0], &ac[1], &ac[2], &ac[3]],
        )
    }

    // ------------------------------------------------------------------
    // Inter macroblocks
    // ------------------------------------------------------------------

    fn view(&mut self, slot: u32, parity: u8) -> u8 {
        let v = (slot, parity);
        let at = if let Some(i) = self.views.iter().position(|&o| o == v) {
            i
        } else {
            self.views.push(v);
            self.views.len() - 1
        };
        // At most sixteen frames and a stand-in, three ways each.
        debug_assert!(at < NO_REF as usize);
        at.min(NO_REF as usize - 1) as u8
    }

    fn weight(&mut self, w: Weighting) -> u32 {
        let Weighting::Weighted { log_wd, w, o } = w else {
            return 0;
        };
        let mut w = Weight { log_wd, w, o };
        if self.separate {
            // Each colour plane is weighted as luma.
            w = Weight {
                log_wd: [log_wd[0]; 3],
                w: [w.w[0]; 3],
                o: [w.o[0]; 3],
            };
        }
        if let Some(l) = self.weights.last()
            && *l == w
        {
            return self.weights.len() as u32;
        }
        *self.weight_index.entry(w).or_insert_with(|| {
            self.weights.push(w);
            self.weights.len() as u32
        })
    }

    fn inter<S: Sample>(
        &mut self,
        ctx: &SliceCtx,
        layer: &MbLayer,
        refs: &SliceRefs<S>,
        g: MbGeom,
    ) {
        let field_mb = g.step == 2;
        for &(x, y, w, h, r0, mv0, r1, mv1) in layer.jobs.as_slice() {
            let mut views = [NO_REF; 2];
            for (list, ri) in [(0usize, r0), (1, r1)] {
                if ri >= 0 {
                    let (i, parity) = refs.resolve(list, ri, field_mb, g.parity);
                    let slot = refs.shared[list][i].slot.as_ref();
                    views[list] = self.view(slot.map_or(u32::MAX, |s| s.index()), parity);
                }
            }
            let weight = self.weight(refs.weighting(r0, r1, field_mb, g.parity));
            let (pw, ph) = (w.min(8), h.min(8));
            for (dy, dx) in (0..h)
                .step_by(8)
                .flat_map(|y| (0..w).step_by(8).map(move |x| (y, x)))
            {
                self.mc.push(Mc {
                    x: (g.x + x + dx) as u16,
                    y: (g.y_pic + y + dy) as u16,
                    mv: [[mv0.x, mv0.y], [mv1.x, mv1.y]],
                    refs: views,
                    size: (pw | ph << 4) as u8,
                    flags: if field_mb { g.parity } else { PARITY_FRAME }
                        | (ctx.scaling_plane as u8) << 2,
                    weight,
                });
            }
        }
    }

    fn inter_residual(
        &mut self,
        ctx: &SliceCtx,
        dq: &Dequant,
        chroma: ChromaFormat,
        layer: &MbLayer,
        g: MbGeom,
    ) {
        if ctx.sp {
            // Every block, coded or not, is requantised.
            let (off, stride) = self.luma_place(0, g);
            for b in 0..16usize {
                let levels = &layer.coef[0][b * 16..b * 16 + 16];
                let head = [layer.qp_prime, ctx.sp_qs, i32::from(ctx.sp_switch)];
                let t = self.switching(T_SP4, head, &[levels]);
                let o = off + (b / 4 * 4) as u32 * stride + (b % 4 * 4) as u32;
                self.add(o, stride, 0, t);
            }
            if chroma == ChromaFormat::Yuv420 {
                for comp in 0..2 {
                    let (off, stride) = self.chroma_place(1 + comp, g);
                    let t = self.sp_chroma(ctx, layer, comp, ctx.sp_switch);
                    self.add(off, stride, 1 + comp, t);
                }
            }
            return;
        }
        let planes = if chroma == ChromaFormat::Yuv444 { 3 } else { 1 };
        for p in 0..planes {
            let k = p + ctx.scaling_plane;
            let nz = &layer.nz[p];
            if u128::from_ne_bytes(*nz) == 0 {
                continue;
            }
            let (off, stride) = self.luma_place(k, g);
            let (n, side) = if layer.transform_8x8 { (4, 8) } else { (16, 4) };
            for b in 0..n {
                let (x, y) = (b % (16 / side) * side, b / (16 / side) * side);
                let coded = if side == 8 {
                    let r = y + x / 4;
                    layer.cbp & (1 << b) != 0 && (nz[r] | nz[r + 1] | nz[r + 4] | nz[r + 5]) != 0
                } else {
                    nz[b] != 0
                };
                if !coded {
                    continue;
                }
                let c = &layer.coef[p][b * side * side..(b + 1) * side * side];
                let t = if layer.bypass {
                    self.lossless(c)
                } else {
                    self.transform(c, None)
                };
                self.add(off + y as u32 * stride + x as u32, stride, k, t);
            }
        }
        let h = match chroma {
            ChromaFormat::Yuv420 => 8,
            ChromaFormat::Yuv422 => 16,
            _ => return,
        };
        if layer.cbp & 0x30 == 0 {
            return;
        }
        for comp in 0..2 {
            let (off, stride) = self.chroma_place(1 + comp, g);
            let mut parts = [(T_NONE, 0); 8];
            self.chroma_residual(dq, layer, comp, h, false, &mut parts);
            for (b, &t) in parts[..h / 2].iter().enumerate() {
                let o = off + (b / 2 * 4) as u32 * stride + (b % 2 * 4) as u32;
                self.add(o, stride, 1 + comp, t);
            }
        }
    }

    // ------------------------------------------------------------------
    // Deblocking
    // ------------------------------------------------------------------

    /// The picture's deblocking, once all of it is derived: `info` per
    /// colour plane.
    pub fn deblock<S: Sample>(
        &mut self,
        cur: &Frame<S>,
        infos: &[&PicInfo],
        slices: &[DeblockParams],
    ) {
        for (k, info) in infos.iter().enumerate() {
            if self.mbaff {
                self.mbaff_edges(cur.plane_frame(k), info, slices, k);
            } else {
                self.edges(cur.plane_frame(k), info, slices, k);
            }
        }
    }

    /// Plane `p`'s first sample and the distance of its rows.
    pub(super) fn plane(&self, p: usize) -> (u32, u32) {
        (self.base[p], self.pitch[p])
    }
}

/// The 4x4 block at `(x, y)` of a raster `w` wide.
fn sub_block(r: &[i32], w: usize, x: usize, y: usize) -> [i32; 16] {
    std::array::from_fn(|i| r[(y + i / 4) * w + x + i % 4])
}
