//! Single kernels against the software's functions, with random samples and
//! every setting.

use super::super::kernels::*;
use super::super::record::{flags_of, nxn_reads};
use super::Rng;
use crate::dsp::h264::{H264Dsp, NO_DC, PRED_STRIDE, deblock_line};
use crate::h264::frame::PaddedPlane;
use crate::h264::intra::{
    IntraAvail, mode_nxn_available, predict_4x4, predict_8x8, predict_16x16, predict_chroma,
};
use crate::h264::sp;
use crate::h264::tables::{ALPHA, BETA, TC0};
use crate::sample::Sample;

/// The plane the tests work in.
const W: usize = 48;

/// Parameters over `cur`, a `W x W` plane which stands for all three.
fn pic(cur: &mut [u16], depth: u32) -> Pic {
    let max = (1 << depth) - 1;
    Pic {
        cur: cur.as_mut_ptr(),
        views: std::ptr::null(),
        mc: std::ptr::null(),
        weights: std::ptr::null(),
        residual: std::ptr::null(),
        intra: std::ptr::null(),
        coefs: std::ptr::null(),
        deblock: std::ptr::null(),
        ranges: std::ptr::null(),
        edges: std::ptr::null(),
        plane_off: [0; 3],
        stride: [W as u32; 3],
        width: [W as u32; 3],
        height: [W as u32; 3],
        max: [max; 3],
        mb_h: [16; 3],
        parity: 2,
        planes: 1,
        sub_x: 1,
        sub_y: 1,
        luma_style: 1,
        narrow: u32::from(depth == 8),
    }
}

/// Random samples: smooth, noisy or extreme.
fn samples(rng: &mut Rng, depth: u32) -> Vec<u16> {
    let max = (1i32 << depth) - 1;
    let kind = rng.below(4);
    let (mid, span) = (rng.range(0, max), 1 + (max >> rng.below(7)));
    (0..W * W)
        .map(|_| {
            let v = match kind {
                0 => rng.range(0, max),
                1 => max * rng.below(2) as i32,
                _ => mid + rng.range(-span, span) / 2,
            };
            v.clamp(0, max) as u16
        })
        .collect()
}

fn plane<S: Sample>(v: &[u16]) -> PaddedPlane<S> {
    let mut p = PaddedPlane::new(W, W, 0);
    for (d, &s) in p.data.iter_mut().zip(v) {
        *d = S::from_i32(s.into());
    }
    p
}

#[track_caller]
fn same<S: Sample>(cur: &[u16], want: &[S], what: impl Fn() -> String) {
    if let Some(i) = (0..cur.len()).find(|&i| i32::from(cur[i]) != want[i].to_i32()) {
        let (x, y) = (i % W, i / W);
        panic!(
            "{} at ({x}, {y}): {} for {}",
            what(),
            cur[i],
            want[i].to_i32()
        );
    }
}

fn avail(bits: u32) -> IntraAvail {
    IntraAvail {
        top: bits & 1 != 0,
        left: bits & 2 != 0,
        top_left: bits & 4 != 0,
        top_right: bits & 8 != 0,
    }
}

fn intra_modes<S: Sample>(depth: u32) {
    let mut rng = Rng(5 + u64::from(depth));
    // The block is at (16, 16).
    let off = 16 * W + 16;
    let run = |v: &[u16], blks: &[Blk]| {
        let mut cur = v.to_vec();
        let mut p = pic(&mut cur, depth);
        p.intra = blks.as_ptr();
        (0..blks.len() as u32).for_each(|i| unsafe { h264_intra(&p, i) });
        cur
    };
    let blk = |flags: u32| Blk {
        off: off as u32,
        stride: W as u32,
        coef: 0,
        flags,
    };
    let mut tried = 0;
    for round in 0..40 {
        let v = samples(&mut rng, depth);
        for bits in 0..16 {
            let av = avail(bits);
            for mode in 0..9u8 {
                if !mode_nxn_available(mode, av) {
                    continue;
                }
                for eight in [false, true] {
                    let mut want = plane::<S>(&v);
                    let f = if eight { predict_8x8 } else { predict_4x4 };
                    f(&mut want, off, W, mode, av, depth).unwrap();
                    let class = if eight { P_8X8 } else { P_4X4 };
                    let b = blk(class << S_PRED
                        | u32::from(mode) << S_MODE
                        | nxn_reads(mode, av, eight));
                    let what = || format!("{depth}: 8x8 {eight} mode {mode} avail {bits:04b}");
                    same(&run(&v, &[b]), &want.data, what);
                    tried += 1;
                }
            }
            // Whole macroblocks, a 4x4 block an item.
            for mode in 0..4u8 {
                let mut want = plane::<S>(&v);
                if predict_16x16(&mut want, off, W, mode, av, depth).is_ok() {
                    let blks: Vec<_> = (0..16)
                        .map(|i| {
                            blk(P_16X16 << S_PRED
                                | u32::from(mode) << S_MODE
                                | flags_of(av.top, av.left, av.top_left, false)
                                | (i % 4) << S_BX
                                | (i / 4) << S_BY)
                        })
                        .collect();
                    let what = || format!("{depth}: 16x16 mode {mode} avail {bits:04b}");
                    same(&run(&v, &blks), &want.data, what);
                    tried += 1;
                }
                for (class, h) in [(P_C8, 8), (P_C16, 16)] {
                    let rows = if av.left { 15 } else { round as u32 & 15 };
                    let left_rows = std::array::from_fn(|i| rows >> i & 1 != 0);
                    let mut want = plane::<S>(&v);
                    if predict_chroma(&mut want, off, W, mode, av, left_rows, depth, h).is_err() {
                        continue;
                    }
                    let left = av.left || (mode == 0 && rows != 0);
                    let blks: Vec<_> = (0..h as u32 / 2)
                        .map(|i| {
                            blk(class << S_PRED
                                | u32::from(mode) << S_MODE
                                | flags_of(av.top, left, av.top_left, false)
                                | rows << S_ROWS
                                | (i % 2) << S_BX
                                | (i / 2) << S_BY)
                        })
                        .collect();
                    let what = || format!("{depth}: chroma {h} mode {mode} avail {bits:04b}");
                    same(&run(&v, &blks), &want.data, what);
                    tried += 1;
                }
            }
        }
    }
    assert!(tried > 5000, "{tried}");
}

#[test]
fn intra_prediction() {
    intra_modes::<u8>(8);
    for depth in [9, 10, 12, 14] {
        intra_modes::<u16>(depth);
    }
}

/// One command over `v` as both references.
fn inter(v: &[u16], depth: u32, c: Mc, weight: &[Weight], chroma: bool) -> Vec<u16> {
    let mut cur = vec![0u16; W * W];
    let view = View {
        data: v.as_ptr(),
        parity: 2,
        pad: 0,
    };
    let views = [view; 2];
    let mut p = pic(&mut cur, depth);
    (p.views, p.mc, p.weights) = (views.as_ptr(), &c, weight.as_ptr());
    if chroma {
        (p.planes, p.luma_style) = (3, 0);
    }
    unsafe { h264_inter(&p, u32::from(chroma)) };
    cur
}

fn block<S: Sample>(
    cur: &[u16],
    at: usize,
    pred: &[S],
    stride: usize,
    w: usize,
    h: usize,
    what: &str,
) {
    for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
        let (a, b) = (
            i32::from(cur[at + y * W + x]),
            pred[y * stride + x].to_i32(),
        );
        assert_eq!(a, b, "{what} at ({x}, {y})");
    }
}

fn interpolation<S: Sample>(depth: u32, dsp: &H264Dsp<S>) {
    let mut rng = Rng(9 + u64::from(depth));
    let max = (1 << depth) - 1;
    let command = |mv: [i16; 2], w: usize, h: usize| Mc {
        x: 16,
        y: 16,
        mv: [mv; 2],
        refs: [0, NO_REF],
        size: (w | h << 4) as u8,
        flags: 2,
        weight: 0,
    };
    for _ in 0..30 {
        let v = samples(&mut rng, depth);
        let src: Vec<S> = plane(&v).data;
        for (w, h) in [(4, 4), (4, 8), (8, 4), (8, 8)] {
            let (dx, dy) = (rng.range(-8, 8), rng.range(-8, 8));
            let at = ((16 + dy) * W as i32 + 16 + dx) as usize;
            for f in 0..16i32 {
                let c = command([(dx * 4 + f % 4) as i16, (dy * 4 + f / 4) as i16], w, h);
                let mut want = vec![S::default(); 16 * PRED_STRIDE];
                // The table's functions take the filters' whole window.
                let window = &src[at - 2 * W - 2..];
                (dsp.qpel[f as usize])(&mut want, window, W, w, h, max);
                let got = inter(&v, depth, c, &[], false);
                let what = format!("{depth}: luma {w}x{h} position {f}");
                block(&got, 16 * W + 16, &want, PRED_STRIDE, w, h, &what);
            }
            let at = ((8 + dy) * W as i32 + 8 + dx) as usize;
            for f in 0..64i32 {
                let c = command([(dx * 8 + f % 8) as i16, (dy * 8 + f / 8) as i16], w, h);
                let mut want = vec![S::default(); 16 * PRED_STRIDE];
                (dsp.chroma)(&mut want, &src[at..], W, w / 2, h / 2, f % 8, f / 8);
                let got = inter(&v, depth, c, &[], true);
                let what = format!("{depth}: chroma {w}x{h} position {f}");
                block(&got, 8 * W + 8, &want, PRED_STRIDE, w / 2, h / 2, &what);
            }
        }
        // Weights, of two whole-sample predictions.
        for _ in 0..200 {
            let log_wd = rng.below(8) as i32;
            let mut w = || rng.range(-128, 127);
            let scale = 1 << (depth - 8);
            let t = Weight {
                log_wd: [log_wd; 3],
                w: [[w(), w()]; 3],
                o: [[w() * scale, w() * scale]; 3],
            };
            let (a, b) = (&src[16 * W + 16..], &src[18 * W + 19..]);
            let tight = |s: &[S]| -> Vec<S> {
                (0..16 * PRED_STRIDE)
                    .map(|i| s[i / PRED_STRIDE * W + i % PRED_STRIDE])
                    .collect()
            };
            let (a, b) = (tight(a), tight(b));
            for lists in 1..=3u32 {
                let mut c = command([0, 0], 8, 8);
                c.mv[1] = [12, 8];
                c.refs = [0, 1].map(|l| if lists >> l & 1 != 0 { l } else { NO_REF });
                let mut want = vec![S::default(); 8 * W];
                if lists == 3 {
                    (dsp.avg)(&mut want, W, &a, &b, 8, 8);
                    let got = inter(&v, depth, c, &[], false);
                    block(&got, 16 * W + 16, &want, W, 8, 8, "average");
                }
                c.weight = 1;
                let ([w0, w1], [o0, o1]) = (t.w[0], t.o[0]);
                match lists {
                    1 => (dsp.weighted_uni)(&mut want, W, &a, 8, 8, log_wd, w0, o0, max),
                    2 => (dsp.weighted_uni)(&mut want, W, &b, 8, 8, log_wd, w1, o1, max),
                    _ => (dsp.weighted_bi)(&mut want, W, &a, &b, 8, 8, log_wd, w0, w1, o0, o1, max),
                }
                let got = inter(&v, depth, c, &[t], false);
                let what = format!(
                    "{depth}: lists {lists} weights {:?}",
                    (log_wd, w0, w1, o0, o1)
                );
                block(&got, 16 * W + 16, &want, W, 8, 8, &what);
            }
        }
    }
}

#[test]
fn inter_prediction() {
    interpolation::<u8>(8, &H264Dsp::<u8>::scalar());
    for depth in [9, 10, 12, 14] {
        interpolation::<u16>(depth, &H264Dsp::<u16>::scalar());
    }
}

fn transforms<S: Sample>(depth: u32, dsp: &H264Dsp<S>) {
    let mut rng = Rng(3 + u64::from(depth));
    let max = (1 << depth) - 1;
    let off = 16 * W + 16;
    for round in 0..4000 {
        let v = samples(&mut rng, depth);
        let eight = round % 2 == 1;
        let n = if eight { 64 } else { 16 };
        // Within the software's range: 16 bits, and what depth adds.
        let span = [50, 2000, 30_000][rng.below(3) as usize] << (depth - 8);
        let few = 1 + rng.below(6);
        let c: Vec<i32> = (0..n)
            .map(|_| {
                if rng.one_in(few) {
                    rng.range(-span, span)
                } else {
                    0
                }
            })
            .collect();
        let mut want = plane::<S>(&v);
        if eight {
            let c: &[i32; 64] = c[..].try_into().unwrap();
            (dsp.residual8)(&mut want.data[off..], W, c, max);
        } else {
            let c: &[i32; 16] = c[..].try_into().unwrap();
            (dsp.residual4)(&mut want.data[off..], W, c, NO_DC, max);
        }
        // The full transform, whether or not there is only a DC, in the
        // width it needs or in 32 bits.
        for wide in [false, true] {
            let fits = c.iter().all(|&v| v == i32::from(v as i16));
            if !wide && !fits && depth > 8 || wide && depth == 8 {
                continue;
            }
            let coefs: Vec<i16> = if wide {
                c.iter()
                    .flat_map(|&v| [v as i16, (v >> 16) as i16])
                    .collect()
            } else {
                c.iter().map(|&v| v.clamp(-32768, 32767) as i16).collect()
            };
            let kind = if eight { T_IDCT8 } else { T_IDCT4 };
            let got = residual(&v, depth, kind | if wide { WIDE } else { 0 }, &coefs);
            let what = || format!("{depth}: 8x8 {eight} wide {wide} {c:?}");
            same(&got, &want.data, what);
        }
        // One value over the block, and a value for each sample.
        let d = rng.range(-max, max);
        let kind = [[T_DC4, T_DC8], [T_ADD4, T_ADD8]];
        let side = if eight { 8 } else { 4 };
        let r: Vec<i16> = (0..n).map(|_| rng.range(-max, max) as i16).collect();
        for each in [false, true] {
            let mut want = plane::<S>(&v);
            for i in 0..n {
                let at = off + i / side * W + i % side;
                let d = if each { i32::from(r[i]) } else { d };
                want.data[at] = S::from_i32((want.data[at].to_i32() + d).clamp(0, max));
            }
            let kind = kind[usize::from(each)][usize::from(eight)];
            let got = if each {
                residual(&v, depth, kind, &r)
            } else {
                residual_at(&v, depth, kind, &[], d as u32)
            };
            same(&got, &want.data, || format!("{depth}: kind {kind}"));
        }
    }
}

fn residual(v: &[u16], depth: u32, flags: u32, coefs: &[i16]) -> Vec<u16> {
    residual_at(v, depth, flags, coefs, 0)
}

fn residual_at(v: &[u16], depth: u32, flags: u32, coefs: &[i16], coef: u32) -> Vec<u16> {
    let mut cur = v.to_vec();
    let mut p = pic(&mut cur, depth);
    let b = Blk {
        off: 16 * W as u32 + 16,
        stride: W as u32,
        coef,
        flags,
    };
    (p.residual, p.coefs) = (&b, coefs.as_ptr());
    unsafe { h264_residual(&p, 0) };
    cur
}

#[test]
fn residuals() {
    transforms::<u8>(8, &H264Dsp::<u8>::scalar());
    for depth in [9, 10, 12, 14] {
        transforms::<u16>(depth, &H264Dsp::<u16>::scalar());
    }
}

#[test]
fn switching_blocks() {
    let mut rng = Rng(21);
    let off = 16 * W + 16;
    for _ in 0..6000 {
        let v = samples(&mut rng, 8);
        let (qp, qs) = (rng.range(0, 51), rng.range(0, 51));
        let switching = rng.one_in(2);
        let mut level = || if rng.one_in(3) { rng.range(-40, 40) } else { 0 };
        let dc: Vec<i32> = (0..4).map(|_| level()).collect();
        let ac: Vec<[i32; 16]> = (0..4).map(|_| std::array::from_fn(|_| level())).collect();
        let pack = |parts: &[&[i32]]| -> Vec<i16> {
            [qp, qs, i32::from(switching)]
                .iter()
                .chain(parts.iter().copied().flatten())
                .map(|&v| v as i16)
                .collect()
        };
        let what = || format!("qp {qp} qs {qs} switching {switching}");
        let mut want = plane::<u8>(&v);
        sp::luma_block(&mut want.data[off..], W, &ac[0], qp, qs, switching, 255);
        same(&residual(&v, 8, T_SP4, &pack(&[&ac[0]])), &want.data, what);
        let mut want = plane::<u8>(&v);
        sp::chroma_420(&mut want.data[off..], W, &dc, &ac, qp, qs, switching, 255);
        let all = pack(&[&dc, &ac[0], &ac[1], &ac[2], &ac[3]]);
        same(&residual(&v, 8, T_SPC, &all), &want.data, what);
    }
}

/// Every strength at every QP and offset, luma and chroma, along and across.
#[test]
fn deblocking() {
    let mut rng = Rng(33);
    for depth in [8, 9, 10, 12, 14] {
        let (max, scale) = ((1i32 << depth) - 1, 1 << (depth - 8));
        let mut changed = [[0u32; 2]; 5];
        for qp in -6 * (depth as i32 - 8)..=51 {
            for bs in 0..=4u16 {
                for chroma in [false, true] {
                    for vertical in [false, true] {
                        // Steps across the edge about as large as alpha.
                        let base = rng.range(max / 4, max / 2);
                        let step = 1 + (scale << rng.below(6));
                        let v: Vec<u16> = (0..W * W)
                            .map(|i| {
                                let d = if vertical { i % W } else { i / W };
                                let side = if d < 16 { 0 } else { step };
                                (base + side + rng.range(0, 4 * scale)) as u16
                            })
                            .collect();
                        let (a, b) = (2 * rng.range(-6, 6), 2 * rng.range(-6, 6));
                        let (along, across) = if vertical { (W, 1) } else { (1, W) };
                        let e = Edge {
                            off: 16 * W as u32 + 16,
                            along: along as u32,
                            across: across as u32,
                            bs: bs * 0x1111,
                            lines: 4,
                            plane: 0,
                            qp: qp as i8,
                            offset_a: a as i8,
                            offset_b: b as i8,
                            chroma: u8::from(chroma),
                        };
                        let r = Range { first: 0, count: 1 };
                        let mut cur = v.clone();
                        let mut p = pic(&mut cur, depth);
                        (p.ranges, p.edges) = (&r, &e);
                        unsafe { h264_deblock_mbaff(&p, 0) };

                        let ia = (qp + a).clamp(0, 51) as usize;
                        let ib = (qp + b).clamp(0, 51) as usize;
                        let mut want: Vec<u16> = v.clone();
                        for l in 0..if bs == 0 { 0 } else { 16 } {
                            let q0 = 16 * W + 16 + l * along;
                            let mut ps = [0; 4].map(|_: i32| 0);
                            let mut qs = ps;
                            for k in 0..4 {
                                ps[k] = i32::from(v[q0 - (k + 1) * across]);
                                qs[k] = i32::from(v[q0 + k * across]);
                            }
                            let tc0 = (bs < 4).then(|| i32::from(TC0[ia][bs as usize - 1]) * scale);
                            let alpha = i32::from(ALPHA[ia]) * scale;
                            let beta = i32::from(BETA[ib]) * scale;
                            deblock_line(&mut ps, &mut qs, tc0, alpha, beta, chroma, max);
                            for k in 0..if chroma { 1 } else { 3 } {
                                want[q0 - (k + 1) * across] = ps[k] as u16;
                                want[q0 + k * across] = qs[k] as u16;
                            }
                        }
                        changed[bs as usize][usize::from(chroma)] += u32::from(want != v);
                        same(&cur, &want, || format!("{depth}: {e:?}"));
                    }
                }
            }
        }
        assert!(
            changed[1..].iter().flatten().all(|&n| n > 10),
            "{changed:?}"
        );
    }
}
