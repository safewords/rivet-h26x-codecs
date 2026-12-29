//! From a picture's records to one upload and a list of launches.

use super::kernels::{
    ADD, CORNER, CROSS, DCT, DST, HORIZONTAL, HevcBlock, HevcEdge, HevcInter, HevcIntra,
    HevcPicture, HevcRef, HevcSao, HevcWeight, KEEP_P, KEEP_Q, LOG2_ROWS, NO_BLOCK, NO_REF,
    PART_BITS, RDPCM_H, RDPCM_V, ROTATE, SAO_CELL_LOG2, log2_lines,
};
use super::record::{Layout, Mark, Recorder};
use super::{HevcDeviceStats, KERNELS, KernelId};
use crate::gpu::device::bytes_of;
use crate::hevc::ctu::chroma_qp;
use crate::hevc::deblock::boundary_strengths;
use crate::hevc::frame::{Frame, Sample};
use crate::hevc::pic::PicInfo;
use crate::hevc::pps::Pps;
use crate::hevc::sao::Neighbours;
use crate::hevc::tables_gen::{BETA_TABLE, TC_TABLE};

/// The arrays of a picture's upload, in this order.
#[derive(Clone, Copy)]
pub(super) enum Section {
    Inter,
    Weights,
    Blocks,
    Order,
    Coeffs,
    Intra,
    Edges,
    Sao,
    Exempt,
}
const SECTIONS: usize = 9;

/// The reference table's size: a decoded picture buffer never holds more.
pub(super) const MAX_REFS: usize = 16;

const PARAMS: usize = size_of::<HevcPicture>().next_multiple_of(16);
/// Where the arrays start: behind the parameter block and the references.
const ARRAYS: usize = PARAMS + (MAX_REFS * size_of::<HevcRef>()).next_multiple_of(16);

#[derive(Debug, Clone, Copy)]
pub(super) struct Launch {
    pub kernel: KernelId,
    pub first: u32,
    pub count: u32,
}

/// Everything a picture's reconstruction uploads and launches. Addresses
/// are filled in when it is submitted.
pub(super) struct Commands {
    bytes: Vec<u8>,
    at: [usize; SECTIONS],
    exempt: bool,
    log2_ctb: u32,
    ctbs_wide: u32,
    pub launches: Vec<Launch>,
    /// The last launch is SAO, whose output is the picture.
    pub sao: bool,
    /// Some blocks are missing: their samples need a value.
    pub damaged: bool,
    pub tally: HevcDeviceStats,
}

impl Commands {
    /// The upload for a picture at `recon` (finished at `output`), the
    /// buffer being at `base`.
    pub fn finish(
        &mut self,
        base: u64,
        recon: u64,
        output: u64,
        residual: u64,
        refs: &[u64],
        l: &Layout,
    ) -> &[u8] {
        let array = |s: Section| base + self.at[s as usize] as u64;
        let plane = |b: u64, c: usize| b + 2 * l.start(c) as u64;
        let p = HevcPicture {
            recon: [0, 1, 2].map(|c| plane(recon, c) as *mut u16),
            output: [0, 1, 2].map(|c| plane(output, c) as *mut u16),
            refs: (base + PARAMS as u64) as *const HevcRef,
            inter: array(Section::Inter) as *const HevcInter,
            weights: array(Section::Weights) as *const HevcWeight,
            blocks: array(Section::Blocks) as *const HevcBlock,
            order: array(Section::Order) as *const u32,
            coeffs: array(Section::Coeffs) as *const i16,
            intra: array(Section::Intra) as *const HevcIntra,
            edges: array(Section::Edges) as *const HevcEdge,
            sao: array(Section::Sao) as *const HevcSao,
            exempt: if self.exempt {
                array(Section::Exempt) as *const u8
            } else {
                std::ptr::null()
            },
            residual: [0, 1, 2].map(|c| plane(residual, c) as *mut i16),
            width: l.width,
            height: l.height,
            bit_depth: l.depth,
            components: l.components(),
            chroma_shift_x: l.shift[0],
            chroma_shift_y: l.shift[1],
            log2_ctb: self.log2_ctb,
            ctbs_wide: self.ctbs_wide,
        };
        let table: Vec<HevcRef> = refs
            .iter()
            .map(|&r| HevcRef {
                planes: [0, 1, 2].map(|c| plane(r, c) as *const u16),
            })
            .collect();
        // SAFETY: neither struct has padding (`kernels::tests`' sizes).
        let (p, table) = (std::slice::from_ref(&p), &table[..]);
        let (p, table) = unsafe { (bytes_of(p), bytes_of(table)) };
        self.bytes[..p.len()].copy_from_slice(p);
        self.bytes[PARAMS..PARAMS + table.len()].copy_from_slice(table);
        &self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    fn array<T: Copy>(&mut self, s: Section, v: &[T]) {
        self.bytes.resize(self.bytes.len().next_multiple_of(16), 0);
        self.at[s as usize] = self.bytes.len();
        // SAFETY: the command structs have no padding (their sizes are the
        // sums of their fields', asserted in the tests).
        self.bytes.extend_from_slice(unsafe { bytes_of(v) });
    }

    fn launch(&mut self, kernel: KernelId, first: usize, end: usize) {
        if end > first {
            debug_assert!((kernel as usize) < KERNELS.len());
            self.launches.push(Launch {
                kernel,
                first: first as u32,
                count: (end - first) as u32,
            });
        }
    }
}

/// How deep in the picture's intra dependencies each block is: the launch
/// that finishes it, 0 for what is finished before any intra prediction.
pub(super) struct Levels {
    /// Per 4x4 samples of luma, and of chroma (both components alike: they
    /// have the same blocks).
    map: [Vec<u32>; 2],
    wide: [usize; 2],
}

impl Levels {
    pub fn new(l: &Layout) -> Levels {
        let wide = [0, 1].map(|c| l.width[c].div_ceil(4) as usize);
        Levels {
            map: [0, 1].map(|c| vec![0; wide[c] * l.height[c].div_ceil(4) as usize]),
            wide,
        }
    }

    /// Begins another picture.
    pub fn clear(&mut self) {
        self.map.iter_mut().for_each(|m| m.fill(0));
    }

    /// The level of `c`: one more than the deepest neighbour it reads.
    pub fn place(&mut self, c: &HevcIntra, shift: [u32; 2]) -> u32 {
        self.place_after(c, shift, 0)
    }

    /// The same, for a block that has to come after level `least` as well.
    pub fn place_after(&mut self, c: &HevcIntra, shift: [u32; 2], least: u32) -> u32 {
        let class = usize::from(c.comp != 0);
        let (map, wide) = (&mut self.map[class], self.wide[class]);
        let shift = if class == 0 { [0; 2] } else { shift };
        let (x, y) = (c.x as usize, c.y as usize);
        let mut level = least;
        let mut m = c.left;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let row = (y + i * (4 >> shift[1])) >> 2;
            level = level.max(map[row * wide + ((x - 1) >> 2)]);
        }
        let mut m = c.top;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let column = (x + i * (4 >> shift[0])) >> 2;
            level = level.max(map[((y - 1) >> 2) * wide + column]);
        }
        if c.flags & CORNER != 0 {
            level = level.max(map[((y - 1) >> 2) * wide + ((x - 1) >> 2)]);
        }
        let n = 1usize << (c.log2 - 2);
        for row in map.chunks_exact_mut(wide).skip(y >> 2).take(n) {
            row[x >> 2..(x >> 2) + n].fill(level + 1);
        }
        level + 1
    }
}

/// The numbers that turn counts per bucket into first positions.
pub(super) fn starts(counts: &[u32]) -> Vec<u32> {
    let mut at = 0;
    counts
        .iter()
        .map(|&n| {
            at += n;
            at - n
        })
        .collect()
}

/// Which of the filters run.
#[derive(Clone, Copy)]
pub(crate) struct Filters {
    pub deblock: bool,
    pub sao: bool,
}

/// Puts a picture together from what its substreams recorded. `frame` is
/// read for its motion only.
pub(super) fn build<S: Sample>(
    layout: &Layout,
    mut pieces: Vec<&mut Recorder>,
    frame: &Frame<S>,
    info: &PicInfo,
    pps: &Pps,
    filters: Filters,
    errors: bool,
) -> Commands {
    pieces.sort_by_key(|p| p.order);
    for p in &mut pieces {
        let end = p.mark(u32::MAX);
        p.ctbs.push(end);
    }
    // A CTB sent twice counts as sent last.
    let ctbs = info.wc * info.hc;
    let mut owner: Vec<Option<(u32, u32)>> = vec![None; ctbs];
    for (i, p) in pieces.iter().enumerate() {
        for (k, m) in p.ctbs[..p.ctbs.len() - 1].iter().enumerate() {
            owner[m.ts as usize] = Some((i as u32, k as u32));
        }
    }

    let total = |f: fn(&Recorder) -> usize| pieces.iter().map(|p| f(p)).sum::<usize>();
    let mut out = Commands {
        bytes: Vec::new(),
        at: [0; SECTIONS],
        exempt: false,
        log2_ctb: info.log2_ctb,
        ctbs_wide: info.wc as u32,
        launches: Vec::new(),
        sao: false,
        damaged: errors || owner.iter().any(|o| o.is_none()),
        tally: HevcDeviceStats::default(),
    };

    // Whole arrays, renumbered.
    let mut weights: Vec<HevcWeight> = Vec::with_capacity(total(|p| p.weights.len()));
    let mut blocks: Vec<HevcBlock> = Vec::with_capacity(total(|p| p.blocks.len()));
    let mut coeffs: Vec<i16> = Vec::with_capacity(total(|p| p.coeffs.len()));
    let mut bases = Vec::with_capacity(pieces.len());
    for p in &pieces {
        let (w, b, c) = (
            weights.len() as u32,
            blocks.len() as u32,
            coeffs.len() as u32,
        );
        bases.push((w, b));
        weights.extend_from_slice(&p.weights);
        blocks.extend(p.blocks.iter().map(|x| HevcBlock {
            coeffs: x.coeffs + c,
            luma: if x.luma == NO_BLOCK {
                NO_BLOCK
            } else {
                x.luma + b
            },
            ..*x
        }));
        coeffs.extend_from_slice(&p.coeffs);
    }

    // The lists, CTB by CTB in decoding order.
    let mut inter: Vec<HevcInter> = Vec::with_capacity(total(|p| p.inter.len()));
    let mut plain: Vec<u32> = Vec::with_capacity(total(|p| p.plain.len()));
    let mut cross: Vec<u32> = Vec::new();
    let mut intra: Vec<HevcIntra> = Vec::with_capacity(total(|p| p.intra.len()));
    let mut level: Vec<u32> = Vec::with_capacity(intra.capacity());
    let mut levels = Levels::new(layout);
    for &(i, k) in owner.iter().flatten() {
        let (p, (w, b)) = (&pieces[i as usize], bases[i as usize]);
        let (from, to): (Mark, Mark) = (p.ctbs[k as usize], p.ctbs[k as usize + 1]);
        inter.extend(p.inter[from.inter..to.inter].iter().map(|x| HevcInter {
            weight: if x.weight == 0 { 0 } else { x.weight + w },
            ..*x
        }));
        plain.extend(p.plain[from.plain..to.plain].iter().map(|x| x + b));
        cross.extend(p.cross[from.cross..to.cross].iter().map(|x| x + b));
        for x in &p.intra[from.intra..to.intra] {
            level.push(levels.place(x, layout.shift) - 1);
            intra.push(HevcIntra {
                block: if x.block == NO_BLOCK {
                    NO_BLOCK
                } else {
                    x.block + b
                },
                ..*x
            });
        }
    }

    // Which block's which part each item does. Items next to each other do
    // blocks of a size: they take as long as each other.
    assert!(blocks.len().max(intra.len()) < 1 << (31 - PART_BITS));
    let mut order: Vec<u32> = Vec::with_capacity(4 * blocks.len() + 2 * intra.len());
    let added = plain.iter().map(|&b| (b, ADD));
    let kept = intra.iter().filter(|x| x.block != NO_BLOCK);
    let kept = kept.map(|x| x.block).chain(cross.iter().copied());
    let mut whole: Vec<(u32, u32)> = Vec::new();
    let mut sized: [Vec<(u32, u32)>; 4] = Default::default();
    for (b, add) in added.chain(kept.map(|b| (b, 0))) {
        match blocks[b as usize].kind {
            DCT | DST => sized[blocks[b as usize].log2 as usize - 2].push((b, add)),
            _ => whole.push((b, add)),
        }
    }
    let parts = |order: &mut Vec<u32>, b: u32, n: u32, add: u32| {
        order.extend((0..n).map(|i| b << PART_BITS | i | add));
    };
    for &(b, add) in &whole {
        parts(&mut order, b, 1, add);
    }
    let n_whole = order.len();
    for (log2, list) in (2..).zip(&sized) {
        for &(b, add) in list {
            let cols = u32::from(blocks[b as usize].cols);
            parts(&mut order, b, cols.div_ceil(1 << log2_lines(log2)), add);
        }
    }
    let n_columns = order.len();
    for (log2, list) in (2..).zip(&sized) {
        for &(b, add) in list {
            parts(&mut order, b, 1 << (log2 - log2_lines(log2)), add);
        }
    }
    let n_rows = order.len();
    let rows = |log2: u8| 1u32 << (u32::from(log2) - LOG2_ROWS);
    for &b in &cross {
        parts(&mut order, b, rows(blocks[b as usize].log2), 0);
    }
    let n_cross = order.len();

    // Intra blocks by level, and by size in a level.
    let depth = level.iter().max().map_or(0, |&l| l as usize + 1);
    let slot = |x: &HevcIntra, l: u32| 4 * l as usize + x.log2 as usize - 2;
    let mut counts = vec![0u32; 4 * depth];
    for (x, &l) in intra.iter().zip(&level) {
        counts[slot(x, l)] += 1;
    }
    let mut at = starts(&counts);
    let mut by_level = intra.clone();
    for (x, &l) in intra.iter().zip(&level) {
        let at = &mut at[slot(x, l)];
        by_level[*at as usize] = *x;
        *at += 1;
    }

    out.launch(KernelId::InterLuma, 0, inter.len());
    if layout.components() == 3 {
        out.launch(KernelId::InterChroma, 0, inter.len());
    }
    out.launch(KernelId::Blocks, 0, n_whole);
    out.launch(KernelId::Columns, n_whole, n_columns);
    out.launch(KernelId::Rows, n_columns, n_rows);
    out.launch(KernelId::Cross, n_rows, n_cross);
    let mut first = 0;
    for l in 0..depth {
        let n: u32 = counts[4 * l..4 * l + 4].iter().sum();
        let of = first..first + n as usize;
        first = of.end;
        let start = order.len();
        for i in of.clone() {
            parts(&mut order, i as u32, 1 << (2 * (by_level[i].log2 - 2)), 0);
        }
        let end = order.len();
        for x in by_level[of].iter().filter(|x| x.flags & CROSS != 0) {
            parts(&mut order, x.block, rows(x.log2), 0);
        }
        out.launch(KernelId::Intra, start, end);
        out.launch(KernelId::Cross, end, order.len());
    }

    // The filters.
    let mut edges = Vec::new();
    if filters.deblock {
        let vertical = deblock_edges(layout, frame, info, pps, &mut edges);
        out.launch(KernelId::Deblock, 0, vertical);
        out.launch(KernelId::Deblock, vertical, edges.len());
    }
    let mut sao = Vec::new();
    if filters.sao {
        sao = sao_parameters(layout, info, pps);
        out.sao = sao.iter().any(|s| s.kind != [0; 3]);
    }
    if out.sao {
        let cells = |n: u32| n.div_ceil(1 << SAO_CELL_LOG2) as usize;
        out.launch(
            KernelId::Sao,
            0,
            cells(layout.width[0]) * cells(layout.height[0]),
        );
        out.exempt = info.filter_exempt.iter().any(|e| e & 1 != 0);
    }

    let t = &mut out.tally;
    t.inter_blocks = inter.len() as u64;
    t.bi_blocks = inter.iter().filter(|x| !x.refs.contains(&NO_REF)).count() as u64;
    t.weighted_blocks = inter.iter().filter(|x| x.weight != 0).count() as u64;
    for x in &blocks {
        t.residual_blocks[x.kind as usize] += 1;
        t.rotated_blocks += u64::from(x.flags & ROTATE != 0);
        t.rdpcm_blocks += u64::from(x.flags & (RDPCM_H | RDPCM_V) != 0);
        t.cross_component_blocks += u64::from(x.luma != NO_BLOCK);
    }
    t.intra_blocks.resize(35, 0);
    for x in &intra {
        t.intra_blocks[x.mode as usize] += 1;
    }
    t.intra_levels = depth as u64;
    for x in &edges {
        t.edges[usize::from(x.comp != 0)] += 1;
    }
    for x in &sao {
        for k in x.kind {
            t.sao_band += u64::from(k == 1);
            t.sao_edge += u64::from(k == 2);
        }
    }

    out.bytes.reserve(
        ARRAYS
            + 256
            + size_of_val(&inter[..])
            + size_of_val(&weights[..])
            + size_of_val(&blocks[..])
            + size_of_val(&order[..])
            + size_of_val(&coeffs[..])
            + size_of_val(&by_level[..])
            + size_of_val(&edges[..])
            + size_of_val(&sao[..])
            + info.filter_exempt.len(),
    );
    out.bytes.resize(ARRAYS, 0);
    out.array(Section::Inter, &inter);
    out.array(Section::Weights, &weights);
    out.array(Section::Blocks, &blocks);
    out.array(Section::Order, &order);
    out.array(Section::Coeffs, &coeffs);
    out.array(Section::Intra, &by_level);
    out.array(Section::Edges, &edges);
    if out.sao {
        out.array(Section::Sao, &sao);
    }
    if out.exempt {
        let exempt: Vec<u8> = info.filter_exempt.iter().map(|e| e & 1).collect();
        out.array(Section::Exempt, &exempt);
    }
    out
}

/// The segments to deblock: every vertical one, then every horizontal one;
/// returns how many are vertical. The decisions of
/// [`crate::hevc::deblock::deblock_rows`], for the whole picture.
pub(super) fn deblock_edges<S: Sample>(
    layout: &Layout,
    frame: &Frame<S>,
    info: &PicInfo,
    pps: &Pps,
    out: &mut Vec<HevcEdge>,
) -> usize {
    let (mut ver, mut hor) = (Vec::new(), Vec::new());
    let or = boundary_strengths(frame, info, pps, 0, info.h4, &mut ver, &mut hor);
    let w4 = info.w4;
    let [sx, sy] = layout.shift;
    let cat = match (layout.components(), layout.shift) {
        (1, _) => 0,
        (_, [1, 1]) => 1,
        (_, [1, 0]) => 2,
        _ => 3,
    };
    let mut vertical = 0;
    for (pass, bs) in [ver, hor].iter().enumerate() {
        let back = if pass == 0 { 1 } else { w4 };
        // Along the edge, a luma segment is this many chroma lines.
        let lines = 4u8 >> if pass == 0 { sy } else { sx };
        let mut chroma: Vec<HevcEdge> = Vec::new();
        if or[pass] != 0 {
            for (q, &b) in bs.iter().enumerate() {
                if b == 0 {
                    continue;
                }
                let (bx, by) = (q % w4, q / w4);
                let p = q - back;
                let sl = &info.slices[info.ctb_slice[info.ctb_of(bx * 4, by * 4)] as usize];
                let qp = (i32::from(info.qp_y[p]) + i32::from(info.qp_y[q]) + 1) >> 1;
                let mut flags = if pass == 0 { 0 } else { HORIZONTAL };
                if info.filter_exempt[p] & 5 != 0 {
                    flags |= KEEP_P;
                }
                if info.filter_exempt[q] & 5 != 0 {
                    flags |= KEEP_Q;
                }
                let scale = |c: usize| layout.depth[c] - 8;
                let beta = BETA_TABLE[(qp + sl.beta_offset).clamp(0, 51) as usize];
                let tc =
                    TC_TABLE[(qp + 2 * (i32::from(b) - 1) + sl.tc_offset).clamp(0, 53) as usize];
                if beta != 0 && tc != 0 {
                    out.push(HevcEdge {
                        x: (bx * 4) as u16,
                        y: (by * 4) as u16,
                        beta: u16::from(beta) << scale(0),
                        tc: u16::from(tc) << scale(0),
                        comp: 0,
                        flags,
                        lines: 4,
                        spare: 0,
                    });
                }
                // Chroma: bS 2, on its own 8x8 grid.
                let on_grid = if pass == 0 {
                    bx % (2 << sx) == 0
                } else {
                    by % (2 << sy) == 0
                };
                if cat == 0 || b != 2 || !on_grid {
                    continue;
                }
                for (comp, offset) in [(1u8, sl.cb_qp_offset), (2, sl.cr_qp_offset)] {
                    let qpi = qp + offset;
                    let qpc = if qpi < 0 { qpi } else { chroma_qp(cat, qpi) };
                    let tc = TC_TABLE[(qpc + 2 + sl.tc_offset).clamp(0, 53) as usize];
                    if tc != 0 {
                        chroma.push(HevcEdge {
                            x: ((bx * 4) >> sx) as u16,
                            y: ((by * 4) >> sy) as u16,
                            beta: 0,
                            tc: u16::from(tc) << scale(1),
                            comp,
                            flags,
                            lines,
                            spare: 0,
                        });
                    }
                }
            }
        }
        // Luma and chroma apart: their items differ in length.
        out.append(&mut chroma);
        if pass == 0 {
            vertical = out.len();
        }
    }
    vertical
}

/// The SAO parameters of every CTB.
pub(super) fn sao_parameters(layout: &Layout, info: &PicInfo, pps: &Pps) -> Vec<HevcSao> {
    let mut out = Vec::with_capacity(info.wc * info.hc);
    for ry in 0..info.hc {
        for rx in 0..info.wc {
            let addr = ry * info.wc + rx;
            let mut s = HevcSao {
                kind: [0; 3],
                class: [0; 3],
                usable: 0,
                offsets: [[0; 4]; 3],
            };
            if info.ctb_slice[addr] != u16::MAX {
                for c in 0..layout.components() as usize {
                    let p = &info.sao[addr][c];
                    s.kind[c] = p.type_idx;
                    s.class[c] = p.band_or_class;
                    s.offsets[c] = p.offsets;
                }
                if s.kind != [0; 3] {
                    s.usable = Neighbours::of(info, pps, rx, ry).mask();
                }
            }
            out.push(s);
        }
    }
    out
}
