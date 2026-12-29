//! The kernels against the software decoder's functions with random input,
//! and the whole device decoder against the software decoder: on streams
//! from this crate's encoder, and on streams whose parameter sets switch
//! every tool on and whose slice data is noise. The arithmetic decoder
//! makes some legal syntax of any bits, so noise reaches what no encoder at
//! hand writes: 4:2:2, transform skip, RDPCM, cross-component prediction,
//! PCM, tiles, dependent slices, vectors far outside the picture.

use super::kernels::*;
use super::*;
use crate::dsp::hevc::{HevcDsp, chroma_edge_scalar, luma_edge_scalar};
use crate::gpu::device::HostDevice;
use crate::hevc::HevcDecoder;
use crate::hevc::frame::Mv;
use crate::hevc::inter::{McScratch, Weighting, predict_block};
use crate::hevc::intra::{IntraScratch, predict};
use crate::{Error, Result};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    /// `lo..=hi`.
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo + 1) as u32) as i32
    }
    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }
}

// ----------------------------------------------------------------------
// Kernels one at a time
// ----------------------------------------------------------------------

/// `HevcDevice::upload` takes the structs' bytes: none of them may be
/// padding.
#[test]
fn the_commands_have_no_padding() {
    assert_eq!(size_of::<HevcInter>(), 4 + 2 + 2 + 8 + 4);
    assert_eq!(size_of::<HevcWeight>(), 15 * 4);
    assert_eq!(size_of::<HevcBlock>(), 8 + 4 + 8);
    assert_eq!(size_of::<HevcIntra>(), 4 + 12 + 4);
    assert_eq!(size_of::<HevcEdge>(), 8 + 4);
    assert_eq!(size_of::<HevcSao>(), 3 + 3 + 2 + 24);
    assert_eq!(size_of::<HevcRef>(), 24);
    assert_eq!(size_of::<HevcFill>(), 8 + 8);
    assert_eq!(size_of::<HevcPack>(), 32 + 9 * 4 + 4);
    assert_eq!(
        size_of::<HevcPicture>(),
        6 * 8 + 10 * 8 + 3 * 8 + 9 * 4 + 5 * 4
    );
}

#[test]
fn kernel_ids_name_their_kernels() {
    for (id, name) in [
        (KernelId::InterLuma, "hevc_inter_luma"),
        (KernelId::InterChroma, "hevc_inter_chroma"),
        (KernelId::Blocks, "hevc_blocks"),
        (KernelId::Columns, "hevc_columns"),
        (KernelId::Rows, "hevc_rows"),
        (KernelId::Cross, "hevc_cross"),
        (KernelId::Intra, "hevc_intra"),
        (KernelId::Deblock, "hevc_deblock"),
        (KernelId::Sao, "hevc_sao"),
        (KernelId::Fill, "hevc_fill"),
        (KernelId::Pack, "hevc_pack"),
    ] {
        assert_eq!(KERNELS[id as usize].name, name);
    }
}

const FORMATS: [ChromaFormat; 4] = [
    ChromaFormat::Yuv420,
    ChromaFormat::Yuv422,
    ChromaFormat::Yuv444,
    ChromaFormat::Monochrome,
];

/// A picture for the kernels: the planes one after the other, and a
/// parameter block that points at nothing else yet.
struct Canvas {
    samples: Vec<u16>,
    layout: Layout,
}

impl Canvas {
    fn new(rng: &mut Rng, w: u32, h: u32, format: ChromaFormat, depth: [u32; 2]) -> Canvas {
        let (sw, sh) = format.subsampling();
        let chroma = format != ChromaFormat::Monochrome;
        let (cw, ch) = if chroma { (w / sw, h / sh) } else { (0, 0) };
        let layout = Layout {
            width: [w, cw, cw],
            height: [h, ch, ch],
            depth: [depth[0], depth[1], depth[1]],
            shift: [sw.trailing_zeros(), sh.trailing_zeros()],
        };
        let mut samples = vec![0; layout.start(3)];
        for c in 0..3 {
            // Noise, or something close to flat (what the strong filters
            // and thresholds are about).
            let max = (1 << layout.depth[c]) - 1;
            let noise = [max, 3, 1][rng.below(3) as usize];
            let base = rng.range(0, max - noise);
            for s in &mut samples[layout.start(c)..layout.start(c) + layout.plane(c)] {
                *s = (base + rng.range(0, noise)) as u16;
            }
        }
        Canvas { samples, layout }
    }

    fn params(&mut self) -> HevcPicture {
        let l = self.layout;
        let base = self.samples.as_mut_ptr();
        let planes = [0, 1, 2].map(|c| base.wrapping_add(l.start(c)));
        HevcPicture {
            recon: planes,
            output: planes,
            refs: std::ptr::null(),
            inter: std::ptr::null(),
            weights: std::ptr::null(),
            blocks: std::ptr::null(),
            order: std::ptr::null(),
            coeffs: std::ptr::null(),
            intra: std::ptr::null(),
            edges: std::ptr::null(),
            sao: std::ptr::null(),
            exempt: std::ptr::null(),
            residual: [std::ptr::null_mut(); 3],
            width: l.width,
            height: l.height,
            bit_depth: l.depth,
            components: l.components(),
            chroma_shift_x: l.shift[0],
            chroma_shift_y: l.shift[1],
            log2_ctb: 6,
            ctbs_wide: 1,
        }
    }

    /// The same samples as the software decoder's frame.
    fn frame(&self, format: ChromaFormat) -> Frame<u16> {
        let l = &self.layout;
        let mut f = Frame::<u16>::with_depths(
            l.width[0] as usize,
            l.height[0] as usize,
            format,
            l.depth[0],
            l.depth[1],
        );
        for (c, p) in [&mut f.y, &mut f.cb, &mut f.cr].into_iter().enumerate() {
            for y in 0..p.height {
                let at = p.offset(0, y as isize);
                let from = l.start(c) + y * p.width;
                p.data[at..at + p.width].copy_from_slice(&self.samples[from..from + p.width]);
            }
        }
        f.extend_rows(0, l.height[0] as usize);
        f
    }

    fn assert_same(&self, f: &Frame<u16>, what: &dyn Fn() -> String) {
        for (c, p) in [&f.y, &f.cb, &f.cr].into_iter().enumerate() {
            for y in 0..p.height {
                let at = p.offset(0, y as isize);
                let from = self.layout.start(c) + y * p.width;
                assert_eq!(
                    &self.samples[from..from + p.width],
                    &p.data[at..at + p.width],
                    "component {c} row {y}: {}",
                    what()
                );
            }
        }
    }
}

/// Every intra mode, size, depth, chroma format and flag, with random
/// neighbours missing: what the kernel makes of the full availability, and
/// of the part of it `trim` leaves.
#[test]
fn intra_prediction_is_the_software_decoders() {
    let mut rng = Rng(1);
    let dsp = HevcDsp::<u16>::scalar();
    let mut trimmed = 0;
    for round in 0..12 {
        for format in FORMATS {
            for (log2, mode) in (2..=5u32).flat_map(|l| (0..35u32).map(move |m| (l, m))) {
                let depth = [rng.range(8, 12) as u32, rng.range(8, 12) as u32];
                let n = 1usize << log2;
                let comp = if format == ChromaFormat::Monochrome {
                    0
                } else {
                    rng.below(3) as usize
                };
                let mut canvas = Canvas::new(&mut rng, 208, 208, format, depth);
                let (sw, sh) = if comp == 0 {
                    (1, 1)
                } else {
                    let (a, b) = format.subsampling();
                    (a as usize, b as usize)
                };
                let (x, y) = (32usize, 32usize);
                let mut sc = IntraScratch::default();
                let missing = [0, 10, 50, 90, 100][round % 5];
                let (ut, ul) = (4 / sw, 4 / sh);
                let (mut left, mut top) = (0u32, 0u32);
                for i in 0..2 * n / ul {
                    let on = !rng.chance(missing);
                    left |= u32::from(on) << i;
                    sc.avail.left[i * ul..(i + 1) * ul].fill(on);
                }
                for i in 0..2 * n / ut {
                    let on = !rng.chance(missing);
                    top |= u32::from(on) << i;
                    sc.avail.top[i * ut..(i + 1) * ut].fill(on);
                }
                sc.avail.corner = !rng.chance(missing);
                let (smooth, boundary) = (rng.chance(80), rng.chance(70) && comp == 0);
                let strong = rng.chance(60);
                let mut f = canvas.frame(format);
                let plane = match comp {
                    0 => &mut f.y,
                    1 => &mut f.cb,
                    _ => &mut f.cr,
                };
                predict(
                    &dsp,
                    plane,
                    &mut sc,
                    x,
                    y,
                    n,
                    mode,
                    comp,
                    smooth,
                    boundary,
                    canvas.layout.depth[comp],
                    strong,
                );
                let flags = [
                    (sc.avail.corner, CORNER),
                    (smooth, SMOOTH),
                    (boundary, BOUNDARY),
                    (strong && comp == 0, STRONG),
                ];
                let whole = HevcIntra {
                    x: x as u16,
                    y: y as u16,
                    left,
                    top,
                    block: NO_BLOCK,
                    log2: log2 as u8,
                    comp: comp as u8,
                    mode: mode as u8,
                    flags: flags.iter().map(|&(on, f)| if on { f } else { 0 }).sum(),
                };
                let mut part = whole;
                super::record::trim(
                    &mut part,
                    if comp == 0 {
                        [0; 2]
                    } else {
                        canvas.layout.shift
                    },
                );
                assert_eq!((part.left & !left, part.top & !top), (0, 0));
                trimmed += u32::from(part != whole);
                let before = canvas.samples.clone();
                for c in [whole, part] {
                    canvas.samples.copy_from_slice(&before);
                    let mut p = canvas.params();
                    p.intra = &raw const c;
                    for part in (0..1u32 << (2 * (log2 - 2))).rev() {
                        p.order = &raw const part;
                        unsafe { hevc_intra(&p, 0) };
                    }
                    canvas.assert_same(&f, &|| format!("{format:?} {depth:?} {c:?} of {whole:?}"));
                }
            }
        }
    }
    assert!(trimmed > 1000, "{trimmed}");
}

/// Every kind and size of residual, alone and with a share of luma's,
/// against the functions the CTU decoder uses.
#[test]
fn residuals_are_the_software_decoders() {
    use crate::hevc::residual::{rdpcm_residual, rotate_residual4, transform_skip_residual};

    /// Blocks that share a residual are one size.
    fn kinds_differ(cross: bool, kind: u8, log2: u32, n: usize) -> bool {
        cross && kind == DST && (1 << log2) != n
    }

    let mut rng = Rng(2);
    let dsp = HevcDsp::<u16>::scalar();
    for round in 0..4000 {
        let depth = [rng.range(8, 12) as u32, rng.range(8, 12) as u32];
        let mut canvas = Canvas::new(&mut rng, 64, 64, ChromaFormat::Yuv444, depth);
        let layout = canvas.layout;
        let log2 = 2 + rng.below(4);
        let n = 1usize << log2;
        let mut rec = Recorder::default();
        rec.start((0, 0), &layout, [vec![], vec![]]);
        rec.begin_transform_unit();
        let cross = round % 3 == 0;
        // One luma block and one of chroma, each its own kind.
        let mut frame = canvas.frame(ChromaFormat::Yuv444);
        let mut luma = Vec::new();
        let mut kinds = [DCT; 2];
        for (comp, kind) in kinds.iter_mut().enumerate() {
            *kind = match rng.below(6) {
                1 if comp == 0 => DST,
                2 => BYPASS,
                3 => SKIP,
                4 if comp == 1 && cross => NOTHING,
                _ => DCT,
            };
            let log2 = if *kind == DST { 2 } else { log2 };
            if kinds_differ(cross, *kind, log2, n) {
                *kind = DCT;
            }
        }
        for (comp, &kind) in kinds.iter().enumerate() {
            let log2 = if kind == DST { 2 } else { log2 };
            let n = 1usize << log2;
            let bd = layout.depth[comp];
            let mut v = vec![0i16; n * n];
            let (cols, rows) = (1 + rng.below(n as u32), 1 + rng.below(n as u32));
            let (cols, rows) = (cols as usize, rows as usize);
            let size = [32767, 300, 20][rng.below(3) as usize];
            for y in 0..rows {
                for x in 0..cols {
                    if rng.chance(40) {
                        v[y * n + x] = rng.range(-size - 1, size) as i16;
                    }
                }
            }
            let mut flags = 0;
            if kind == BYPASS || kind == SKIP {
                flags = [0, RDPCM_H, RDPCM_V][rng.below(3) as usize];
                if n == 4 && rng.chance(50) {
                    flags |= ROTATE;
                }
            }
            let scale = if comp == 1 && cross {
                [-8, -4, -2, -1, 1, 2, 4, 8][rng.below(8) as usize]
            } else {
                0
            };
            if kind == NOTHING {
                rec.luma_share(comp, 8, 16, log2, false, scale);
            } else {
                let c = Coefficients {
                    values: &v,
                    cols,
                    rows,
                    kind,
                    flags,
                };
                rec.residual(comp, 8, 16, log2, c, false, comp == 0 && cross, scale);
            }
            // The software decoder's.
            let mut r = v.clone();
            let shift = 20 - bd as i32;
            match kind {
                DCT => (dsp.idct[log2 as usize - 2])(&mut r, shift, cols - 1, rows - 1),
                DST => (dsp.idst4)(&mut r, shift, cols - 1, rows - 1),
                NOTHING => r.fill(0),
                _ => {
                    if flags & ROTATE != 0 {
                        rotate_residual4(&mut r);
                    }
                    if kind == SKIP {
                        transform_skip_residual(&mut r, log2, bd);
                    }
                    if flags & (RDPCM_H | RDPCM_V) != 0 {
                        rdpcm_residual(&mut r, log2, flags & RDPCM_V != 0);
                    }
                }
            }
            if comp == 0 {
                luma = r.clone();
            } else if cross {
                for (r, &l) in r.iter_mut().zip(&luma) {
                    let l = (i32::from(l) << depth[1]) >> depth[0];
                    *r = (i32::from(*r) + ((scale * l) >> 3)).clamp(-32768, 32767) as i16;
                }
            }
            let plane = if comp == 0 {
                &mut frame.y
            } else {
                &mut frame.cb
            };
            let at = plane.offset(8, 16);
            (dsp.add_residual)(&mut plane.data[at..], plane.stride, &r, n, (1 << bd) - 1);
        }
        let mut p = canvas.params();
        p.blocks = rec.blocks.as_ptr();
        p.coeffs = rec.coeffs.as_ptr();
        let mut left = vec![0x5555i16; canvas.samples.len()];
        let base = left.as_mut_ptr();
        p.residual = [0, 1, 2].map(|c| base.wrapping_add(layout.start(c)));
        // Every part of `block` by `kernel`, the last one first.
        let mut run = |kernel: unsafe fn(&HevcPicture, u32), block: u32, parts: u32, add: u32| {
            for i in (0..parts).rev() {
                let order = block << PART_BITS | i | add;
                p.order = &raw const order;
                unsafe { kernel(&p, 0) };
            }
        };
        let plain = rec.plain.iter().map(|&b| (b, ADD));
        for (i, add) in plain.chain(rec.cross.iter().map(|&b| (b, 0))) {
            let b = &rec.blocks[i as usize];
            let log2 = u32::from(b.log2);
            if matches!(b.kind, DCT | DST) {
                let columns = u32::from(b.cols).div_ceil(1 << log2_lines(log2));
                run(hevc_columns, i, columns, 0);
                run(hevc_rows, i, 1 << (log2 - log2_lines(log2)), add);
            } else {
                run(hevc_blocks, i, 1, add);
            }
        }
        for &i in &rec.cross {
            let log2 = u32::from(rec.blocks[i as usize].log2);
            run(hevc_cross, i, 1 << (log2 - LOG2_ROWS), 0);
        }
        assert_eq!(rec.plain.len() + rec.cross.len(), 2);
        canvas.assert_same(&frame, &|| format!("{depth:?} {:?}", rec.blocks));
    }
}

/// Every phase of both filters in every format, blocks inside, across and
/// far outside the picture, one and two references, default and explicit
/// weights.
#[test]
fn inter_prediction_is_the_software_decoders() {
    let mut rng = Rng(3);
    let dsp = HevcDsp::<u16>::scalar();
    let mut mc = McScratch::<u16>::new();
    for round in 0..6000u32 {
        let format = FORMATS[round as usize % 4];
        let depth = [rng.range(8, 12) as u32, rng.range(8, 12) as u32];
        let mut canvas = Canvas::new(&mut rng, 96, 80, format, depth);
        let layout = canvas.layout;
        let mut refs = [0, 1].map(|_| Canvas::new(&mut rng, 96, 80, format, depth));
        let ref_frames = [refs[0].frame(format), refs[1].frame(format)];
        let table = [0, 1].map(|i: usize| HevcRef {
            planes: refs[i].params().recon.map(|p| p.cast_const()),
        });
        let (w, h) = [
            (8, 4),
            (4, 8),
            (8, 8),
            (12, 16),
            (16, 12),
            (64, 48),
            (32, 24),
            (64, 16),
        ][rng.below(8) as usize];
        let (x, y) = (
            4 * rng.below((96 - w) / 4 + 1) as usize,
            4 * rng.below((80 - h) / 4 + 1) as usize,
        );
        // Whole 8th-sample phases come by over the rounds.
        let mv = [0, 1].map(|l| {
            let reach = [40, 600, 32767][rng.below(3) as usize];
            let phase = ((round / 4) >> (6 * l)) as i32;
            let (a, b) = (rng.range(-reach, reach) & !7, rng.range(-reach, reach) & !7);
            Mv::new((a | (phase & 7)) as i16, (b | ((phase >> 3) & 7)) as i16)
        });
        let ref_idx = [[0, -1], [-1, 0], [0, 0]][rng.below(3) as usize];
        let explicit = rng.chance(50);
        let weighting = [0, 1, 2].map(|c: usize| {
            if explicit {
                let bd = layout.depth[c] as i32;
                Weighting::Explicit {
                    log2_wd: 14 - bd + rng.range(0, 7),
                    w: [rng.range(-128, 255), rng.range(-128, 255)],
                    o: [0, 1].map(|_| rng.range(-(1 << (bd - 1)), (1 << (bd - 1)) - 1)),
                }
            } else {
                Weighting::Default
            }
        });
        let mut rec = Recorder::default();
        rec.start((0, 0), &layout, [vec![0], vec![1]]);
        rec.inter(x, y, w as usize, h as usize, ref_idx, mv, || weighting);
        let mut frame = canvas.frame(format);
        let of = |l: usize| (ref_idx[l] >= 0).then(|| (&ref_frames[l], mv[l]));
        predict_block(
            &dsp,
            &mut mc,
            &mut frame,
            x,
            y,
            w as usize,
            h as usize,
            of(0),
            of(1),
            weighting,
        );
        let mut p = canvas.params();
        p.refs = table.as_ptr();
        p.inter = rec.inter.as_ptr();
        p.weights = rec.weights.as_ptr();
        for i in 0..rec.inter.len() as u32 {
            unsafe {
                hevc_inter_luma(&p, i);
                if layout.components() == 3 {
                    hevc_inter_chroma(&p, i);
                }
            }
        }
        canvas.assert_same(&frame, &|| {
            format!("{format:?} {depth:?} {x},{y} {w}x{h} {mv:?} {ref_idx:?} {weighting:?}")
        });
    }
}

/// Edge segments with steps of every size across them.
#[test]
fn deblocking_is_the_software_decoders() {
    let mut rng = Rng(4);
    let (mut strong, mut touched) = (0, 0);
    for _ in 0..40000 {
        let depth = [rng.range(8, 12) as u32, rng.range(8, 12) as u32];
        let mut canvas = Canvas::new(&mut rng, 16, 16, ChromaFormat::Yuv444, depth);
        let layout = canvas.layout;
        let comp = rng.below(3) as usize;
        let horizontal = rng.chance(50);
        let bd = layout.depth[comp];
        let max = (1 << bd) - 1;
        let step = rng.range(-20, 20) << (bd - 8);
        let start = layout.start(comp);
        for y in 0..16 {
            for x in 0..16 {
                if (if horizontal { y } else { x }) >= 8 {
                    let s = &mut canvas.samples[start + y * 16 + x];
                    *s = (i32::from(*s) + step).clamp(0, max) as u16;
                }
            }
        }
        let along = 4 * rng.below(3) as u16;
        let e = HevcEdge {
            x: if horizontal { along } else { 8 },
            y: if horizontal { 8 } else { along },
            beta: (rng.below(65) as u16) << (bd - 8),
            tc: (1 + rng.below(24) as u16) << (bd - 8),
            comp: comp as u8,
            flags: rng.below(8) as u8 & !HORIZONTAL | u8::from(horizontal),
            lines: if comp == 0 { 4 } else { 1 << rng.below(3) },
            spare: 0,
        };
        let mut want = canvas.samples.clone();
        let at = start + e.y as usize * 16 + e.x as usize;
        let (across, next) = if horizontal { (16, 1) } else { (1, 16) };
        let (no_p, no_q) = (e.flags & KEEP_P != 0, e.flags & KEEP_Q != 0);
        let (beta, tc) = (i32::from(e.beta), i32::from(e.tc));
        if comp == 0 {
            luma_edge_scalar(&mut want, at, across, next, beta, tc, no_p, no_q, max);
        } else {
            let lines = e.lines as usize;
            chroma_edge_scalar(&mut want, at, across, next, lines, tc, no_p, no_q, max);
        }
        touched += u32::from(want != canvas.samples);
        // Only the strong filter reaches the third sample.
        strong += u32::from(comp == 0 && want[at + 2 * across] != canvas.samples[at + 2 * across]);
        let mut p = canvas.params();
        p.edges = &raw const e;
        unsafe { hevc_deblock(&p, 0) };
        assert_eq!(canvas.samples, want, "{depth:?} {e:?}");
    }
    assert!(strong > 500 && touched > 10000, "{strong} {touched}");
}

// ----------------------------------------------------------------------
// Whole streams
// ----------------------------------------------------------------------

/// What came out of a decoder: size, POC and samples of every picture, and
/// how many warnings there were.
type Decoded = (Vec<(u32, u32, i32, Vec<u8>)>, u64);

fn decode(mut d: HevcDecoder, nals: &[Vec<u8>]) -> (Decoded, Option<HevcDeviceStats>) {
    let mut out = Vec::new();
    let mut keep = |p: Picture| out.push((p.width, p.height, p.poc, p.into_packed()));
    for n in nals {
        d.push_nal(n).expect("a stream the software decoder took");
        while let Some(p) = d.try_next_picture() {
            keep(p);
        }
    }
    d.flush().expect("flush");
    while let Some(p) = d.next_picture() {
        keep(p);
    }
    ((out, d.warnings()), d.device_stats())
}

fn on_device(threads: usize, device_threads: usize) -> HevcDecoder {
    HevcDecoder::with_device(threads, Box::new(HostDevice::new(device_threads)))
}

fn assert_same(want: &Decoded, got: &Decoded, what: &str) {
    assert_eq!(want.0.len(), got.0.len(), "pictures: {what}");
    for (i, (a, b)) in want.0.iter().zip(&got.0).enumerate() {
        assert_eq!((a.0, a.1, a.2), (b.0, b.1, b.2), "picture {i}: {what}");
        if let Some(at) = a.3.iter().zip(&b.3).position(|(a, b)| a != b) {
            panic!(
                "picture {i} differs from byte {at} of {}: {what}",
                a.3.len()
            );
        }
        assert_eq!(a.3.len(), b.3.len());
    }
    assert_eq!(want.1, got.1, "warnings: {what}");
}

fn nals(stream: &[u8]) -> Vec<Vec<u8>> {
    crate::nal::annexb_nals(stream)
        .map(|n| n.to_vec())
        .collect()
}

/// Decodes `nals` in software and on the host device, with and without
/// parsing threads, and returns what the device did.
fn compare(nals: &[Vec<u8>], what: &str) -> HevcDeviceStats {
    let (want, _) = decode(HevcDecoder::with_threads(1), nals);
    let mut stats = None;
    for (threads, device_threads) in [(1, 1), (1, 5), (4, 3)] {
        let what = format!("{what}, {threads} threads, {device_threads} on the device");
        let (got, s) = decode(on_device(threads, device_threads), nals);
        assert_same(&want, &got, &what);
        let s = s.expect("a device");
        if let Some(before) = stats.replace(s.clone()) {
            assert_eq!(before, s, "{what}");
        }
    }
    stats.unwrap()
}

#[test]
fn the_vendored_stream_decodes_alike() {
    let s = compare(
        &nals(include_bytes!("../../../tests/data/tiny.265")),
        "tiny.265",
    );
    assert_eq!((s.pictures, s.damaged_pictures, s.downloads), (12, 0, 12));
    assert!(s.bi_blocks > 0 && s.weighted_blocks > 0 && s.sao_band > 0 && s.sao_edge > 0);
}

/// Moving gradients with noise, `w` x `h`.
fn clip(w: u32, h: u32, format: ChromaFormat, depth: u32, frames: usize) -> Vec<Vec<u8>> {
    let mut rng = Rng(5);
    let (sw, sh) = format.subsampling();
    let max = (1i32 << depth) - 1;
    (0..frames)
        .map(|t| {
            let mut out = Vec::new();
            for c in 0..if format == ChromaFormat::Monochrome {
                1
            } else {
                3
            } {
                let (w, h) = if c == 0 {
                    (w, h)
                } else {
                    (w.div_ceil(sw), h.div_ceil(sh))
                };
                for y in 0..h as i32 {
                    for x in 0..w as i32 {
                        let (u, v) = (x + 3 * t as i32, y - 2 * t as i32);
                        let mut s = (u * 5 + v * 3 + 40 * c) & 255;
                        if (u / 16 + v / 16) & 1 == 0 {
                            s = 255 - s / 2;
                        }
                        let s = ((s << (depth - 8)) + rng.range(-3, 3)).clamp(0, max);
                        if depth > 8 {
                            out.extend((s as u16).to_le_bytes());
                        } else {
                            out.push(s as u8);
                        }
                    }
                }
            }
            out
        })
        .collect()
}

fn encode(cfg: crate::encode::Config, frames: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut e = crate::encode::h265::H265Encoder::new(cfg).expect("configuration");
    let mut out = Vec::new();
    for f in frames {
        for a in e.push(f).expect("encode") {
            out.extend(nals(&a.data));
        }
    }
    for a in e.flush().expect("flush") {
        out.extend(nals(&a.data));
    }
    out
}

#[test]
fn the_encoders_streams_decode_alike() {
    use crate::encode::{Config, InterParts, RateControl};
    let cases = [
        (ChromaFormat::Yuv420, 8, 130, 70),
        (ChromaFormat::Yuv420, 10, 98, 66),
        (ChromaFormat::Yuv422, 8, 64, 48),
        (ChromaFormat::Yuv422, 10, 70, 50),
        (ChromaFormat::Yuv444, 8, 67, 45),
        (ChromaFormat::Yuv444, 12, 80, 64),
        (ChromaFormat::Monochrome, 8, 75, 41),
        (ChromaFormat::Yuv420, 12, 200, 120),
    ];
    let mut total = HevcDeviceStats::default();
    for (i, (chroma, bit_depth, width, height)) in cases.into_iter().enumerate() {
        let frames = clip(width, height, chroma, bit_depth, 7);
        for (k, rate) in [
            RateControl::ConstantQp(24 + 3 * i as u8),
            RateControl::Lossless,
        ]
        .into_iter()
        .enumerate()
        {
            let cfg = Config {
                width,
                height,
                bit_depth,
                chroma,
                rate,
                gop: 5,
                bframes: if i % 2 == 0 { 2 } else { 0 },
                max_refs: 1 + (i % 3) as u32,
                sao: k == 0,
                aq_strength: if k == 0 && i % 2 == 1 { 1.0 } else { 0.0 },
                weighted_pred: i % 3 == 0 && k == 0,
                inter_parts: InterParts::Symmetric,
                threads: 2,
                ..Config::default()
            };
            let what = format!("{chroma:?} {bit_depth} bits {width}x{height} {rate:?}");
            total.add(&compare(&encode(cfg, &frames), &what));
        }
    }
    assert!(total.inter_blocks > 0 && total.bi_blocks > 0);
    assert!(
        total.residual_blocks[..3].iter().all(|&n| n > 0),
        "{total:?}"
    );
}

// ----------------------------------------------------------------------
// Streams of noise
// ----------------------------------------------------------------------

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    n: u32,
}

impl Bits {
    fn u(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let bit = ((v >> i) & 1) as u8;
            *self.bytes.last_mut().unwrap() |= bit << (7 - self.n % 8);
            self.n += 1;
        }
    }
    fn flag(&mut self, v: bool) {
        self.u(1, u32::from(v));
    }
    fn flags(&mut self, v: &[bool]) {
        for &v in v {
            self.flag(v);
        }
    }
    fn ue(&mut self, v: u32) {
        let bits = 32 - (v + 1).leading_zeros();
        self.u(bits - 1, 0);
        self.u(bits, v + 1);
    }
    fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v - 1 } else { -2 * v } as u32);
    }
    /// A one and zeros up to the next byte: `rbsp_trailing_bits()` and
    /// `byte_alignment()` alike.
    fn end(&mut self) {
        self.u(1, 1);
        while !self.n.is_multiple_of(8) {
            self.u(1, 0);
        }
    }
    /// The NAL unit, start code emulation prevented.
    fn nal(self, unit_type: u8) -> Vec<u8> {
        let mut out = vec![unit_type << 1, 1];
        let mut zeros = 0;
        for b in self.bytes {
            if zeros == 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            zeros = if b == 0 { zeros + 1 } else { 0 };
            out.push(b);
        }
        out
    }
}

/// The tools of a stream of noise: whatever its parameter sets say that its
/// slice headers depend on.
#[allow(
    clippy::struct_excessive_bools,
    reason = "tools of a made-up stream, switched one by one"
)]
struct Noise {
    rng: Rng,
    chroma: u32,
    depth: [u32; 2],
    width: u32,
    height: u32,
    log2_ctb: u32,
    sao: bool,
    tmvp: bool,
    high_precision: bool,
    cabac_init: bool,
    refs: u32,
    chroma_qp_offsets: bool,
    qp_offset_lists: bool,
    weighted: [bool; 2],
    tiles: Option<(u32, u32)>,
    wpp: bool,
    dependent: bool,
    across_slices: bool,
    deblock_override: bool,
    deblock_disabled: bool,
}

impl Noise {
    fn new(seed: u64) -> Noise {
        let mut rng = Rng(seed);
        let chroma = rng.below(4);
        let log2_ctb = 4 + rng.below(3);
        // A few CTBs, the last row and column cut off somewhere.
        let side = |rng: &mut Rng| {
            let ctbs = [2 + rng.below(6), 2 + rng.below(3), 1 + rng.below(3)];
            8 * ((ctbs[log2_ctb as usize - 4] << (log2_ctb - 3)) + rng.below(1 << (log2_ctb - 3)))
        };
        let (width, height) = (side(&mut rng), side(&mut rng));
        let wpp = rng.chance(25);
        let depth = rng.range(8, 12) as u32;
        let wc = width.div_ceil(1 << log2_ctb);
        let hc = height.div_ceil(1 << log2_ctb);
        let tiles = (!wpp && rng.chance(30))
            .then(|| (1 + rng.below(wc.min(3)), 1 + rng.below(hc.min(3))))
            .filter(|t| *t != (1, 1));
        Noise {
            chroma,
            depth: [
                depth,
                if rng.chance(30) {
                    rng.range(8, 12) as u32
                } else {
                    depth
                },
            ],
            width,
            height,
            log2_ctb,
            sao: rng.chance(80),
            tmvp: rng.chance(60),
            high_precision: rng.chance(30),
            cabac_init: rng.chance(30),
            refs: 1 + rng.below(2),
            chroma_qp_offsets: rng.chance(30),
            qp_offset_lists: chroma != 0 && rng.chance(30),
            weighted: [rng.chance(50), rng.chance(50)],
            tiles,
            wpp,
            dependent: rng.chance(50),
            across_slices: rng.chance(60),
            deblock_override: rng.chance(30),
            deblock_disabled: rng.chance(10),
            rng,
        }
    }

    fn sps(&mut self) -> Vec<u8> {
        let mut b = Bits::default();
        let rng = &mut self.rng;
        b.u(4, 0);
        b.u(3, 0);
        b.flag(true);
        b.u(8, 4); // general_profile_idc: format range extensions
        b.u(32, 0);
        b.u(32, 0);
        b.u(16, 0);
        b.u(8, 120);
        b.ue(0);
        b.ue(self.chroma);
        if self.chroma == 3 {
            b.flag(false);
        }
        b.ue(self.width);
        b.ue(self.height);
        let crop = rng.chance(40);
        b.flag(crop);
        if crop {
            for _ in 0..4 {
                b.ue(rng.below(3));
            }
        }
        b.ue(self.depth[0] - 8);
        b.ue(self.depth[1] - 8);
        b.ue(4); // 8 bits of POC
        b.flag(true);
        b.ue(4);
        b.ue(0);
        b.ue(0);
        b.ue(0); // 8x8 coding blocks
        b.ue(self.log2_ctb - 3);
        b.ue(0); // 4x4 transform blocks
        b.ue(rng.below(3).min(self.log2_ctb - 3) + 1);
        b.ue(rng.below(4));
        b.ue(rng.below(4));
        let lists = rng.chance(40);
        b.flag(lists);
        if lists {
            b.flag(false); // the default ones
        }
        b.flag(rng.chance(70)); // amp
        b.flag(self.sao);
        let pcm = rng.chance(50);
        b.flag(pcm);
        if pcm {
            b.u(4, rng.range(4, self.depth[0] as i32) as u32 - 1);
            b.u(4, rng.range(4, self.depth[1] as i32) as u32 - 1);
            b.ue(0);
            b.ue(rng.below(self.log2_ctb.min(5) - 2));
            b.flag(rng.chance(50));
        }
        b.ue(0);
        b.flag(false);
        b.flag(self.tmvp);
        b.flag(rng.chance(70)); // strong intra smoothing
        b.flag(false);
        b.flag(true);
        b.u(8, 0x80); // the range extension
        b.flags(&[
            rng.chance(50), // rotation
            rng.chance(50),
            rng.chance(50), // implicit RDPCM
            rng.chance(50), // explicit RDPCM
            false,
            rng.chance(15), // no intra smoothing
            self.high_precision,
            rng.chance(50),
            rng.chance(15),
        ]);
        b.end();
        b.nal(33)
    }

    fn pps(&mut self) -> Vec<u8> {
        let mut b = Bits::default();
        let rng = &mut self.rng;
        b.ue(0);
        b.ue(0);
        b.flag(self.dependent);
        b.flag(false);
        b.u(3, 0);
        b.flag(rng.chance(50)); // sign hiding
        b.flag(self.cabac_init);
        b.ue(self.refs - 1);
        b.ue(self.refs - 1);
        b.se(rng.range(-10, 10));
        b.flag(rng.chance(30)); // constrained intra
        let skip = rng.chance(60);
        b.flag(skip);
        let delta = rng.chance(50);
        b.flag(delta);
        if delta {
            b.ue(rng.below(self.log2_ctb - 2));
        }
        b.se(rng.range(-12, 12));
        b.se(rng.range(-12, 12));
        b.flag(self.chroma_qp_offsets);
        b.flags(&self.weighted);
        b.flag(rng.chance(40)); // transquant bypass
        b.flag(self.tiles.is_some());
        b.flag(self.wpp);
        if let Some((columns, rows)) = self.tiles {
            b.ue(columns - 1);
            b.ue(rows - 1);
            b.flag(true);
            b.flag(rng.chance(50));
        }
        b.flag(self.across_slices);
        b.flag(true);
        b.flag(self.deblock_override);
        b.flag(self.deblock_disabled);
        if !self.deblock_disabled {
            b.se(rng.range(-6, 6));
            b.se(rng.range(-6, 6));
        }
        b.flag(false);
        b.flag(false);
        b.ue(rng.below(self.log2_ctb - 1));
        b.flag(false);
        b.flag(true);
        b.u(8, 0x80); // the range extension
        if skip {
            b.ue(rng.below(4));
        }
        b.flag(self.chroma == 3 && rng.chance(75)); // cross-component
        b.flag(self.qp_offset_lists);
        if self.qp_offset_lists {
            b.ue(rng.below(self.log2_ctb - 2));
            let n = 1 + rng.below(6);
            b.ue(n - 1);
            for _ in 0..2 * n {
                b.se(rng.range(-12, 12));
            }
        }
        b.ue(rng.below(self.depth[0].saturating_sub(10) + 1));
        b.ue(rng.below(self.depth[1].saturating_sub(10) + 1));
        b.end();
        b.nal(34)
    }

    /// A slice segment from CTB `address` on, with noise for data. `poc` is
    /// also the picture's number: it can refer to the two before it.
    fn slice(&mut self, poc: u32, kind: u32, address: u32, dependent: bool) -> Vec<u8> {
        let mut b = Bits::default();
        let rng = &mut self.rng;
        let wc = self.width.div_ceil(1 << self.log2_ctb);
        let hc = self.height.div_ceil(1 << self.log2_ctb);
        b.flag(address == 0);
        if poc == 0 {
            b.flag(false);
        }
        b.ue(0);
        if address > 0 {
            if self.dependent {
                b.flag(dependent);
            }
            b.u(32 - (wc * hc - 1).leading_zeros(), address);
        }
        if !dependent {
            b.ue(kind);
            let mut tmvp = false;
            if poc > 0 {
                b.u(8, poc);
                b.flag(false);
                let n = poc.min(2);
                b.ue(n);
                b.ue(0);
                for _ in 0..n {
                    b.ue(0);
                    b.flag(true);
                }
                if self.tmvp {
                    // Every slice of a picture says the same.
                    tmvp = poc % 4 != 3;
                    b.flag(tmvp);
                }
            }
            let mut sao = false;
            if self.sao {
                let (luma, chroma) = (rng.chance(80), rng.chance(80));
                b.flag(luma);
                if self.chroma != 0 {
                    b.flag(chroma);
                }
                sao = luma || (chroma && self.chroma != 0);
            }
            if kind != 2 {
                b.flag(false);
                if kind == 0 {
                    b.flag(rng.chance(50)); // mvd_l1_zero
                }
                if self.cabac_init {
                    b.flag(rng.chance(50));
                }
                if tmvp {
                    if kind == 0 {
                        b.flag(rng.chance(50));
                    }
                    if self.refs > 1 {
                        b.ue(0);
                    }
                }
                if self.weighted[usize::from(kind == 0)] {
                    let lists = if kind == 0 { 2 } else { 1 };
                    let (dl, dc) = (rng.range(0, 7), rng.range(0, 7));
                    b.ue(dl as u32);
                    if self.chroma != 0 {
                        b.se(dc - dl);
                    }
                    let half = |c: usize| {
                        1 << if self.high_precision {
                            self.depth[c] - 1
                        } else {
                            7
                        }
                    };
                    let (hl, hc) = (half(0), half(1));
                    for _ in 0..lists {
                        let on: Vec<bool> = (0..2 * self.refs).map(|_| rng.chance(60)).collect();
                        let (luma, chroma) = on.split_at(self.refs as usize);
                        b.flags(luma);
                        if self.chroma != 0 {
                            b.flags(chroma);
                        }
                        for i in 0..self.refs as usize {
                            if luma[i] {
                                b.se(rng.range(-128, 127));
                                b.se(rng.range(-hl, hl - 1));
                            }
                            for _ in 0..if chroma[i] && self.chroma != 0 { 2 } else { 0 } {
                                b.se(rng.range(-128, 127));
                                b.se(rng.range(-4 * hc, 4 * hc - 1));
                            }
                        }
                    }
                }
                b.ue(rng.below(5));
            }
            b.se(rng.range(-6, 10));
            if self.chroma_qp_offsets {
                b.se(0);
                b.se(0);
            }
            if self.qp_offset_lists {
                b.flag(true);
            }
            let mut disabled = self.deblock_disabled;
            if self.deblock_override {
                let yes = rng.chance(50);
                b.flag(yes);
                if yes {
                    disabled = rng.chance(30);
                    b.flag(disabled);
                    if !disabled {
                        b.se(rng.range(-6, 6));
                        b.se(rng.range(-6, 6));
                    }
                }
            }
            if self.across_slices && (sao || !disabled) {
                b.flag(rng.chance(50));
            }
        }
        let mut parts = 1;
        if self.wpp {
            parts = if address.is_multiple_of(wc) {
                hc - address / wc
            } else {
                1
            };
        }
        if let Some((columns, rows)) = self.tiles {
            parts = if address == 0 { columns * rows } else { 1 };
        }
        // No zeros in the data, so nothing in it is escaped and the entry
        // points are plain offsets.
        let part = 9000;
        if self.wpp || self.tiles.is_some() {
            b.ue(parts - 1);
            if parts > 1 {
                b.ue(15);
                for _ in 1..parts {
                    b.u(16, part - 1);
                }
            }
        }
        b.end();
        for _ in 0..parts * part {
            b.u(8, 1 + rng.below(255));
        }
        b.nal(if poc == 0 { 19 } else { 1 })
    }
}

/// A stream of a few pictures, each complete: slices are added where the
/// last one happened to end. `None` when noise led into an error first.
fn noise(seed: u64) -> Result<Option<Vec<Vec<u8>>>> {
    let mut n = Noise::new(seed);
    let mut out = vec![n.sps(), n.pps()];
    let mut probe = HevcDecoder::with_threads(1);
    for s in &out {
        probe.push_nal(s)?;
    }
    for poc in 0..4 {
        let mut address = Some(0);
        while let Some(at) = address {
            // Substreams that start in the middle of a row or tile have no
            // simple place for the next slice.
            if at > 0 && (n.wpp || n.tiles.is_some()) {
                return Ok(None);
            }
            let kind = if poc == 0 { 2 } else { n.rng.below(12) / 5 };
            let dependent = at > 0 && n.dependent && n.rng.chance(50);
            let s = n.slice(poc, kind, at, dependent);
            let before = probe.warnings();
            probe.push_nal(&s)?;
            out.push(s);
            address = probe.first_missing_ctb().map(|a| a as u32);
            if address.is_some() && (probe.warnings() != before || address == Some(at)) {
                return Ok(None);
            }
            while probe.try_next_picture().is_some() {}
        }
    }
    Ok(Some(out))
}

#[test]
fn streams_of_noise_decode_alike() {
    let mut total = HevcDeviceStats::default();
    let mut streams = [0u32; 4];
    let (mut wpp, mut tiled, mut sliced) = (0, 0, 0);
    for seed in 0..noise_streams() {
        let Some(s) = noise(seed).expect("headers the parser takes") else {
            continue;
        };
        let n = Noise::new(seed);
        streams[n.chroma as usize] += 1;
        wpp += u32::from(n.wpp);
        tiled += u32::from(n.tiles.is_some());
        sliced += u32::from(s.len() > 6);
        let what = format!(
            "seed {seed}: format {} {:?} bits {}x{} CTB {} WPP {} tiles {:?}, {} NAL units",
            n.chroma,
            n.depth,
            n.width,
            n.height,
            1 << n.log2_ctb,
            n.wpp,
            n.tiles,
            s.len()
        );
        crate::gpu::keep(&format!("noise-{seed}.hevc"), &s);
        let stats = compare(&s, &what);
        // `noise` saw to it that every CTB of theirs was decoded whole. (The
        // device calls them damaged: the noise behind a picture's last CTB
        // is an error.)
        assert_eq!(stats.pictures, 4, "{what}");
        total.add(&stats);
    }
    eprintln!("{streams:?} {wpp} WPP, {tiled} tiled, {sliced} sliced: {total:?}");
    assert!(streams.iter().all(|&n| n > 10), "{streams:?}");
    assert!(wpp > 5 && tiled > 5 && sliced > 5, "{wpp} {tiled} {sliced}");
    assert!(total.residual_blocks.iter().all(|&n| n > 0), "{total:?}");
    assert!(total.intra_blocks.iter().all(|&n| n > 0), "{total:?}");
    for n in [
        total.bi_blocks,
        total.weighted_blocks,
        total.rotated_blocks,
        total.rdpcm_blocks,
        total.cross_component_blocks,
        total.edges[0],
        total.edges[1],
        total.sao_band,
        total.sao_edge,
    ] {
        assert!(n > 100, "{total:?}");
    }
}

/// `H26X_NOISE=n` for a longer run.
fn noise_streams() -> u64 {
    std::env::var("H26X_NOISE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150)
}

// ----------------------------------------------------------------------
// When things go wrong
// ----------------------------------------------------------------------

/// Slices missing, cut short and sent twice: the same warnings as in
/// software, the pictures before the damage untouched, and no hang.
#[test]
fn lost_data_is_flagged_and_does_not_hang() {
    let whole = nals(include_bytes!("../../../tests/data/tiny.265"));
    let (want, _) = decode(HevcDecoder::with_threads(1), &whole);
    let slices: Vec<usize> = (0..whole.len())
        .filter(|&i| whole[i][0] >> 1 < 32)
        .collect();
    for (k, &i) in slices.iter().enumerate().skip(1) {
        for damage in 0..3 {
            let mut s = whole.clone();
            match damage {
                0 => drop(s.remove(i)),
                1 => {
                    let n = s[i].len();
                    s[i].truncate(n / 2 + 4);
                }
                _ => {
                    let again = s[i].clone();
                    s.insert(i, again);
                }
            }
            let run = |mut d: HevcDecoder| {
                let mut out = Vec::new();
                let mut errors = 0;
                for n in &s {
                    errors += u32::from(d.push_nal(n).is_err());
                    while let Some(p) = d.try_next_picture() {
                        out.push((p.decode_index, p.into_packed()));
                    }
                }
                d.flush().expect("flush");
                while let Some(p) = d.next_picture() {
                    out.push((p.decode_index, p.into_packed()));
                }
                (out, errors, d.warnings())
            };
            let software = run(HevcDecoder::with_threads(1));
            for threads in [1, 4] {
                let device = run(on_device(threads, 2));
                let what = format!("slice {k}, damage {damage}, {threads} threads");
                assert_eq!(software.0.len(), device.0.len(), "{what}");
                assert_eq!((software.1, software.2), (device.1, device.2), "{what}");
                for (a, b) in software.0.iter().zip(&device.0) {
                    assert_eq!(a.0, b.0, "{what}");
                    if a.0 < k as u64 {
                        assert!(a.1 == b.1, "picture {}: {what}", a.0);
                        assert!(want.0.iter().any(|w| w.3 == b.1), "{what}");
                    }
                }
            }
        }
    }
}

/// A device whose `fail`-th call and all after it fail.
pub(super) struct Failing {
    pub device: HostDevice,
    pub calls: u64,
    pub fail: u64,
}

impl Failing {
    fn next(&mut self) -> DeviceResult<()> {
        self.calls += 1;
        if self.calls > self.fail {
            return Err(DeviceError("pulled the plug".into()));
        }
        Ok(())
    }
}

use crate::gpu::device::Read;
impl Device for Failing {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.next()?;
        self.device.alloc(len)
    }
    fn free(&mut self, buf: Buf) {
        self.device.free(buf);
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.next()?;
        self.device.upload(dst, offset, data)
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.next()?;
        self.device.fill(dst, offset, len, value)
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.next()?;
        self.device.download(src, offset, out)
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.next()?;
        self.device.read(src, offset, len)
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.next()?;
        self.device.take(read, out)
    }
    fn run(&mut self, k: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.next()?;
        self.device.run(k, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.next()?;
        self.device.finish()
    }
}

/// Wherever the device fails, the pictures that came out are right and an
/// error follows them.
#[test]
fn a_failing_device_is_an_error() {
    let stream = nals(include_bytes!("../../../tests/data/tiny.265"));
    let (want, _) = decode(HevcDecoder::with_threads(1), &stream);
    // Uploads, launches and downloads alone are more calls than these.
    for fail in (0..150).step_by(7) {
        for threads in [1, 3] {
            let device = Failing {
                device: HostDevice::new(1),
                calls: 0,
                fail,
            };
            let mut d = HevcDecoder::with_device(threads, Box::new(device));
            let mut out = 0;
            let mut error = None;
            for n in &stream {
                if let Err(e) = d.push_nal(n) {
                    error = Some(e);
                    break;
                }
                while let Some(p) = d.try_next_picture() {
                    assert!(p.into_packed() == want.0[out].3, "picture {out}");
                    out += 1;
                }
            }
            let error = error.or(d.flush().err());
            while let Some(p) = d.next_picture() {
                assert!(p.into_packed() == want.0[out].3, "picture {out}");
                out += 1;
            }
            // The failure may have come with a picture asked for after
            // the flush.
            let error = error.or(d.flush().err());
            assert!(matches!(error, Some(Error::Device(_))), "{fail}: {error:?}");
            assert!(out < 12);
        }
    }
}

/// What the device path does not do is refused by name, at the parameter
/// set.
#[test]
fn the_missing_tools_are_refused() {
    let sps = |format: u32, separate: bool, depth: u32, extension: u32| {
        let mut b = Bits::default();
        b.u(8, 1);
        b.u(8, 4);
        b.u(32, 0);
        b.u(32, 0);
        b.u(16, 0);
        b.u(8, 120);
        b.ue(0);
        b.ue(format);
        if format == 3 {
            b.flag(separate);
        }
        for v in [64, 64] {
            b.ue(v);
        }
        b.flag(false);
        b.ue(depth - 8);
        b.ue(depth - 8);
        b.ue(4);
        b.flag(true);
        for v in [4, 0, 0, 0, 3, 0, 3, 0, 0] {
            b.ue(v);
        }
        b.flags(&[false; 4]);
        b.ue(0);
        b.flags(&[false; 4]);
        b.flag(true);
        b.u(8, extension);
        if extension == 0x80 {
            // extended_precision_processing_flag
            b.u(9, 0b000010000);
        } else if extension == 0x10 {
            // Palette mode: sps_curr_pic_ref 0, palette 1, sizes, no
            // initialisers, mv resolution 0, boundary filter 0.
            b.flags(&[false, true]);
            b.ue(31);
            b.ue(32);
            b.flag(false);
            b.u(3, 0);
        }
        b.end();
        b.nal(33)
    };
    for (nal, name) in [
        (sps(3, true, 8, 0), "separate colour planes"),
        (sps(1, false, 13, 0), "more than 12 bits"),
        (sps(1, false, 16, 0), "more than 12 bits"),
        (sps(1, false, 10, 0x80), "extended precision"),
        (sps(3, false, 8, 0x10), "palette mode"),
    ] {
        HevcDecoder::with_threads(1).push_nal(&nal).expect(name);
        match on_device(1, 1).push_nal(&nal) {
            Err(Error::Unsupported(e)) => assert!(e.contains(name), "{e}"),
            other => panic!("{name}: {other:?}"),
        }
    }
    // PPS: pps_scc_extension with the current picture as a reference, and
    // with the adaptive colour transform.
    for (scc, name) in [
        (&[true, false, false][..], "the current picture"),
        (&[false, true][..], "adaptive colour transform"),
    ] {
        let mut b = Bits::default();
        b.ue(0);
        b.ue(0);
        b.u(7, 0);
        b.ue(0);
        b.ue(0);
        b.se(0);
        b.u(3, 0);
        b.se(0);
        b.se(0);
        b.u(6, 0);
        b.u(4, 0);
        b.ue(0);
        b.flag(false);
        b.flag(true);
        b.u(8, 0x10);
        b.flags(scc);
        if scc[1] {
            b.flag(false);
            for _ in 0..3 {
                b.se(0);
            }
            b.flag(false);
        }
        b.end();
        let nal = b.nal(34);
        let push = |mut d: HevcDecoder| {
            d.push_nal(&sps(3, false, 8, 0))?;
            d.push_nal(&nal)
        };
        push(HevcDecoder::with_threads(1)).expect(name);
        match push(on_device(1, 1)) {
            Err(Error::Unsupported(e)) => assert!(e.contains(name), "{e}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}
