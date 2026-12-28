//! Every stream is decoded by the crate's own software decoder, which knows
//! nothing of the device, and must come out as the device's reconstruction.

use crate::encode::h264::H264Encoder;
use crate::encode::{Config, Entropy, RateControl};
use crate::gpu::device::HostDevice;
use crate::h264::H264Decoder;
use crate::picture::{ChromaFormat, Picture};

mod altered;
mod faults;
mod measure;

/// xorshift64*.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 33) % n
    }
}

/// What a test clip shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Show {
    /// One value, another in every eighth picture.
    Flat,
    /// No picture like another.
    Noise,
    /// Texture panning by a fraction of a sample, and things moving over it.
    Moving,
    /// [`Show::Moving`], another scene every five pictures.
    Cuts,
    /// Texture turning and growing, under a camera's noise.
    Camera,
    /// Fine, contrasty texture sliding under something smooth.
    Grass,
    /// Sharp glyphs on flat ground, scrolling by whole samples.
    Screen,
}

pub(crate) const SHOWS: [Show; 7] = [
    Show::Flat,
    Show::Noise,
    Show::Moving,
    Show::Cuts,
    Show::Camera,
    Show::Grass,
    Show::Screen,
];

fn hash(x: i64, y: i64, seed: u64) -> f32 {
    let mut r = Rng((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ (seed + 1).wrapping_mul(0x1656_67B1_9E37_79F9)
        | 1);
    r.next();
    (r.next() >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth noise: random values on a grid of `size`, interpolated.
fn smooth(x: f32, y: f32, size: f32, seed: u64) -> f32 {
    let (u, v) = (x / size, y / size);
    let (i, j) = (u.floor(), v.floor());
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (a, b) = (ease(u - i), ease(v - j));
    let at = |di: i64, dj: i64| hash(i as i64 + di, j as i64 + dj, seed);
    let top = at(0, 0) * (1.0 - a) + at(1, 0) * a;
    let bottom = at(0, 1) * (1.0 - a) + at(1, 1) * a;
    top * (1.0 - b) + bottom * b
}

/// Plane `c`'s value at a point of picture `t`, 0..1.
fn scene(show: Show, x: f32, y: f32, t: usize, c: u64, seed: u64) -> f32 {
    let (scene, t) = match show {
        Show::Cuts => (seed + (t / 5) as u64 * 97, t),
        _ => (seed, t),
    };
    let s = t as f32;
    match show {
        Show::Flat => 0.3 + 0.1 * c as f32 + if t % 8 == 7 { 0.2 } else { 0.0 },
        Show::Noise => hash(x as i64, y as i64, seed + c + 3 * t as u64),
        Show::Moving | Show::Cuts => {
            // Two blobs over a panning ground.
            for (k, (r, vx, vy)) in [(18.0f32, 2.3f32, -1.1f32), (11.0, -3.4, 0.7)]
                .into_iter()
                .enumerate()
            {
                let cx = 40.0 + 30.0 * k as f32 + vx * s;
                let cy = 40.0 + 10.0 * k as f32 + vy * s;
                let d = (x - cx).hypot(y - cy);
                if d < r {
                    let v = smooth(x - cx + 500.0, y - cy + 500.0, 4.0, scene + 7 + c);
                    return 0.25 + 0.6 * v;
                }
            }
            let (x, y) = (x + 1.37 * s, y + 0.62 * s);
            0.15 + 0.4 * smooth(x, y, 29.0, scene + c)
                + 0.25 * smooth(x, y, 7.0, scene + 11 + c)
                + 0.12 * smooth(x, y, 2.5, scene + 23 + c)
        }
        Show::Camera => {
            let grain = hash(x as i64, y as i64, seed + c + 3 * t as u64) - 0.5;
            let (sin, cos) = (0.006 * s).sin_cos();
            let zoom = 1.0 + 0.004 * s;
            let (x, y) = ((x * cos - y * sin) * zoom, (x * sin + y * cos) * zoom);
            0.2 + 0.4 * smooth(x, y, 37.0, seed + c)
                + 0.2 * smooth(x, y, 9.0, seed + 11 + c)
                + 0.12 * smooth(x, y, 3.0, seed + 23 + c)
                + 0.02 * grain
        }
        Show::Grass => {
            if y < 30.0 + 0.1 * x {
                return 0.6 + 0.2 * smooth(x + 0.3 * s, y, 60.0, seed + c);
            }
            let (x, y) = (x + 2.6 * s, y + 0.3 * (0.4 * s).sin());
            0.25 + (0.4 * smooth(x, y, 1.6, seed + 3) + 0.2 * smooth(x, y, 14.0, seed + 5))
                * if c == 0 { 1.0 } else { 0.3 }
        }
        Show::Screen => {
            let y = y + 4.0 * (t / 2) as f32;
            let (gx, gy) = ((x / 6.0).floor(), (y / 10.0).floor());
            let (px, py) = ((x % 6.0) as i64, (y % 10.0) as i64);
            let ink = px < 5
                && py < 8
                && hash(gx as i64, gy as i64, seed) > 0.4
                && hash(gx as i64 * 8 + px, gy as i64 * 16 + py, seed + 5) > 0.5;
            if ink {
                0.1 + 0.1 * c as f32
            } else {
                0.9 - 0.3 * c as f32
            }
        }
    }
}

/// `n` packed pictures.
pub(crate) fn clip(cfg: &Config, show: Show, n: usize, seed: u64) -> Vec<Vec<u8>> {
    let (sw, sh) = cfg.chroma.subsampling();
    let max = ((1u32 << cfg.bit_depth) - 1) as f32;
    let planes = if cfg.chroma == ChromaFormat::Monochrome {
        1
    } else {
        3
    };
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for c in 0..planes {
                let (sw, sh) = if c == 0 { (1, 1) } else { (sw, sh) };
                for y in 0..cfg.height.div_ceil(sh) {
                    for x in 0..cfg.width.div_ceil(sw) {
                        let v = scene(show, (x * sw) as f32, (y * sh) as f32, t, c, seed);
                        let v = (v * max).round().clamp(0.0, max) as u16;
                        if cfg.bit_depth > 8 {
                            out.extend_from_slice(&v.to_le_bytes());
                        } else {
                            out.push(v as u8);
                        }
                    }
                }
            }
            out
        })
        .collect()
}

pub(crate) struct Coded {
    /// Access units, in coding order.
    pub units: Vec<Vec<u8>>,
    /// Their display indices.
    pub display: Vec<u64>,
    /// Reconstructions in coding order.
    pub recon: Vec<Vec<u8>>,
}

pub(crate) fn encode(cfg: &Config, clip: &[Vec<u8>], host_threads: usize) -> Coded {
    let enc = H264Encoder::with_device(cfg.clone(), Box::new(HostDevice::new(host_threads)))
        .expect("a supported configuration");
    encode_with(enc, clip).0
}

/// The same with an encoder, and the launches it took.
fn encode_with(mut enc: H264Encoder, clip: &[Vec<u8>]) -> (Coded, u64) {
    enc.keep_reconstructions(true).unwrap();
    let mut units = Vec::new();
    for p in clip {
        units.extend(enc.push(p).unwrap());
    }
    units.extend(enc.flush().unwrap());
    let coded = Coded {
        display: units.iter().map(|u| u.display).collect(),
        units: units.into_iter().map(|u| u.data).collect(),
        recon: enc.reconstructions().to_vec(),
    };
    (coded, enc.device_stats().unwrap().launches)
}

/// Decodes in software, in display order.
pub(crate) fn decode(cfg: &Config, units: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut dec = H264Decoder::with_threads(1);
    for u in units {
        dec.push_annexb(u).unwrap();
    }
    dec.flush().unwrap();
    assert_eq!(dec.warnings(), 0, "the decoder concealed something");
    std::iter::from_fn(|| dec.next_picture())
        .map(|p| crop(cfg, &p))
        .collect()
}

/// A decoded picture at the size asked for: 4:2:0 crops by two samples, so
/// an odd size is decoded as the even one above it.
fn crop(cfg: &Config, p: &Picture) -> Vec<u8> {
    let (sw, sh) = cfg.chroma.subsampling();
    let bytes = p.bytes_per_sample();
    let mut out = Vec::new();
    for (c, plane) in p.planes.iter().enumerate() {
        let (sw, sh) = if c == 0 { (1, 1) } else { (sw, sh) };
        let w = cfg.width.div_ceil(sw) as usize * bytes;
        let rows = p.plane(c).chunks_exact(plane.width as usize * bytes);
        for row in rows.take(cfg.height.div_ceil(sh) as usize) {
            out.extend_from_slice(&row[..w]);
        }
    }
    out
}

/// Encodes, and holds the reconstruction to the decoder's.
pub(crate) fn check(name: &str, cfg: &Config, clip: &[Vec<u8>], host_threads: usize) -> Coded {
    let coded = encode(cfg, clip, host_threads);
    assert_eq!(coded.units.len(), clip.len(), "{name}: units");
    let shown = decode(cfg, &coded.units);
    assert_eq!(shown.len(), clip.len(), "{name}: pictures decoded");
    for (i, (&d, r)) in coded.display.iter().zip(&coded.recon).enumerate() {
        let s = &shown[d as usize];
        if s != r {
            let at = s.iter().zip(r).position(|(a, b)| a != b);
            let step = if cfg.bit_depth > 8 { 2 } else { 1 };
            let at = at.unwrap_or(0) / step;
            let luma = (cfg.width * cfg.height) as usize;
            let (x, y) = (at % cfg.width as usize, at / cfg.width as usize);
            let n = s.iter().zip(r).filter(|(a, b)| a != b).count();
            panic!(
                "{name}: picture {i} (shown {d}) differs in {n} bytes, first at {at} \
                 (luma {luma}; {x},{y}, macroblock {},{})",
                x / 16,
                y / 16
            );
        }
    }
    coded
}

pub(crate) fn config(w: u32, h: u32, qp: u8) -> Config {
    Config {
        width: w,
        height: h,
        rate: RateControl::ConstantQp(qp),
        threads: 1,
        ..Config::default()
    }
}

#[test]
fn intra_pictures_decode_to_the_reconstruction() {
    for show in SHOWS {
        for qp in [4, 20, 34, 48] {
            for (entropy, transform_8x8) in [
                (Entropy::Cavlc, false),
                (Entropy::Cabac, false),
                (Entropy::Cavlc, true),
                (Entropy::Cabac, true),
            ] {
                let cfg = Config {
                    gop: 0,
                    entropy,
                    transform_8x8,
                    ..config(80, 64, qp)
                };
                let clip = clip(&cfg, show, 2, 3);
                check(
                    &format!("{show:?} {qp} {entropy:?} {transform_8x8}"),
                    &cfg,
                    &clip,
                    1,
                );
            }
        }
    }
}

#[test]
fn p_pictures_decode_to_the_reconstruction() {
    for show in SHOWS {
        for qp in [4, 20, 34, 48] {
            for (entropy, transform_8x8) in [(Entropy::Cavlc, false), (Entropy::Cabac, true)] {
                let cfg = Config {
                    entropy,
                    transform_8x8,
                    ..config(112, 80, qp)
                };
                let clip = clip(&cfg, show, 7, 5);
                check(
                    &format!("{show:?} {qp} {entropy:?} {transform_8x8}"),
                    &cfg,
                    &clip,
                    1,
                );
            }
        }
    }
}

#[test]
fn b_pictures_decode_to_the_reconstruction() {
    for show in SHOWS {
        for qp in [4, 20, 34, 48] {
            for (entropy, transform_8x8, bframes, pyramid) in [
                (Entropy::Cavlc, true, 1, false),
                (Entropy::Cabac, true, 3, true),
                (Entropy::Cabac, false, 2, false),
            ] {
                let cfg = Config {
                    entropy,
                    transform_8x8,
                    bframes,
                    pyramid,
                    ..config(112, 80, qp)
                };
                let clip = clip(&cfg, show, 11, 5);
                check(
                    &format!("{show:?} {qp} {entropy:?} {transform_8x8} {bframes}"),
                    &cfg,
                    &clip,
                    1,
                );
            }
        }
    }
}

/// Seeded configurations, sizes and content; `H264_ENC_SEEDS=n` runs that
/// many.
#[test]
fn random_configurations_decode_to_the_reconstruction() {
    let seeds = std::env::var("H264_ENC_SEEDS").ok();
    let seeds = seeds.and_then(|s| s.parse().ok()).unwrap_or(60);
    let first = std::env::var("H264_ENC_FIRST").ok();
    let first = first.and_then(|s| s.parse().ok()).unwrap_or(1u64);
    for seed in first..first + seeds {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        r.next();
        let bframes = [0, 0, 1, 2, 3][r.below(5) as usize];
        let cfg = Config {
            bit_depth: [8, 8, 10, 10, 12, 14][r.below(6) as usize],
            chroma: CHROMAS[r.below(CHROMAS.len() as u64) as usize],
            gop: [0, 1, 4, 250][r.below(4) as usize],
            bframes,
            pyramid: r.below(2) == 0,
            max_refs: 1 + r.below(4) as u32,
            entropy: [Entropy::Cavlc, Entropy::Cabac][r.below(2) as usize],
            transform_8x8: r.below(2) == 0,
            aq_strength: [0.0, 0.0, 1.0, 3.0][r.below(4) as usize],
            threads: 1 + r.below(3) as usize,
            ..config(
                16 + r.below(110) as u32,
                16 + r.below(110) as u32,
                r.below(52) as u8,
            )
        };
        let show = SHOWS[r.below(7) as usize];
        let clip = clip(&cfg, show, 1 + r.below(12) as usize, seed);
        let threads = 1 + r.below(4) as usize;
        check(
            &format!("seed {seed} {show:?} {cfg:?}"),
            &cfg,
            &clip,
            threads,
        );
    }
}

/// Half of them 4:2:0.
const CHROMAS: [ChromaFormat; 6] = [
    ChromaFormat::Yuv420,
    ChromaFormat::Yuv420,
    ChromaFormat::Yuv420,
    ChromaFormat::Yuv422,
    ChromaFormat::Yuv444,
    ChromaFormat::Monochrome,
];

/// The stream and the reconstruction do not depend on how many threads
/// write it, nor on how many run the kernels, whose items the host device
/// takes in a scrambled order.
#[test]
fn threads_change_nothing() {
    for (rate, bframes) in [
        (RateControl::ConstantQp(28), 3),
        (RateControl::Bitrate { bps: 300_000 }, 1),
    ] {
        let cfg = |threads| Config {
            rate,
            bframes,
            pyramid: true,
            transform_8x8: true,
            aq_strength: 1.0,
            gop: 9,
            threads,
            ..config(176, 144, 28)
        };
        let clip = clip(&cfg(1), Show::Cuts, 24, 2);
        let one = check("one thread", &cfg(1), &clip, 1);
        for (threads, host) in [(1, 4), (2, 1), (3, 3), (0, 2), (16, 8)] {
            let more = encode(&cfg(threads), &clip, host);
            assert!(one.units == more.units, "{threads} and {host} threads");
            assert!(one.recon == more.recon, "{threads} and {host} threads");
        }
    }
}

/// Coding several pictures in the same launches gives what coding them one
/// after the other does, in fewer launches where there are independent ones.
#[test]
fn rounds_change_nothing() {
    for (i, (bframes, pyramid, gop, chroma)) in [
        (3, true, 250, ChromaFormat::Yuv420),
        (3, true, 5, ChromaFormat::Yuv444),
        (2, false, 7, ChromaFormat::Yuv422),
        (0, false, 1, ChromaFormat::Yuv420),
        (0, false, 4, ChromaFormat::Monochrome),
    ]
    .into_iter()
    .enumerate()
    {
        for show in [Show::Cuts, Show::Grass] {
            let cfg = Config {
                bframes,
                pyramid,
                gop,
                chroma,
                transform_8x8: i % 2 == 0,
                aq_strength: (i % 3) as f32,
                threads: 3,
                ..config(130, 98, 26)
            };
            let clip = clip(&cfg, show, 19, 11);
            let new = || H264Encoder::with_device(cfg.clone(), Box::new(HostDevice::new(3)));
            let (rounds, fewer) = encode_with(new().unwrap(), &clip);
            let mut alone = new().unwrap();
            alone.one_at_a_time();
            let (alone, launches) = encode_with(alone, &clip);
            assert!(rounds.units == alone.units, "{show:?} {cfg:?}");
            assert!(rounds.recon == alone.recon, "{show:?} {cfg:?}");
            if bframes > 1 || gop == 1 {
                assert!(fewer * 4 < launches * 3, "{fewer} and {launches} launches");
            }
        }
    }
}

/// The controller is told of a picture four pictures late, and still
/// arrives.
#[test]
fn an_average_bitrate_is_met() {
    for show in [Show::Moving, Show::Cuts, Show::Camera] {
        for (bps, bframes) in [(150_000, 0), (600_000, 0), (300_000, 3)] {
            let cfg = Config {
                rate: RateControl::Bitrate { bps },
                bframes,
                pyramid: true,
                transform_8x8: true,
                gop: 60,
                ..config(176, 144, 0)
            };
            let clip = clip(&cfg, show, 120, 4);
            let coded = check(&format!("{show:?} {bps}"), &cfg, &clip, 2);
            let bytes: usize = coded.units.iter().map(Vec::len).sum();
            let got = bytes as f64 * 8.0 / 4.0 / f64::from(bps);
            // The software encoder's controller, which hears at once, is the
            // measure of what the clip allows.
            let mut soft = H264Encoder::new(cfg.clone()).unwrap();
            for p in &clip {
                soft.push(p).unwrap();
            }
            soft.flush().unwrap();
            let (achieved, _) = soft.rate_report().unwrap();
            let soft = achieved / f64::from(bps);
            println!("{show:?} {bps} b{bframes}: {got:.3}, software {soft:.3}");
            assert!((0.93..1.07).contains(&got), "{show:?} {bps}: {got}");
        }
    }
}

/// An IDR where it is asked for, among B pictures held back.
#[test]
fn a_forced_idr_is_one() {
    let cfg = Config {
        bframes: 2,
        ..config(64, 48, 30)
    };
    let clip = clip(&cfg, Show::Moving, 12, 4);
    let mut enc = H264Encoder::with_device(cfg.clone(), Box::new(HostDevice::new(1))).unwrap();
    let mut out = Vec::new();
    for (i, p) in clip.iter().enumerate() {
        if i == 5 {
            enc.force_idr();
        }
        out.extend(enc.push(p).unwrap());
    }
    out.extend(enc.flush().unwrap());
    let keys: Vec<u64> = out
        .iter()
        .filter(|a| a.keyframe)
        .map(|a| a.display)
        .collect();
    assert_eq!(keys, [0, 5]);
    let units: Vec<_> = out.into_iter().map(|a| a.data).collect();
    assert_eq!(decode(&cfg, &units).len(), 12);
}

/// Quantising undoes scaling: a multiplier times the decoder's scale for the
/// same position is the same number at all six quantisers of a period.
#[test]
fn multipliers_and_scales_belong_together() {
    use super::kernels::quantiser_tables;
    for tables in quantiser_tables() {
        for class in 0..tables[0].len() {
            let product = |m: usize| f64::from(tables[m][class].0) * f64::from(tables[m][class].1);
            for m in 1..6 {
                let ratio = product(m) / product(0);
                assert!((0.98..1.02).contains(&ratio), "{m} {class}: {ratio}");
            }
        }
    }
}

/// The device's adaptive quantisation is the software's (`encode::aq`), give
/// or take the step a rounding may fall to either side of.
#[test]
fn adaptive_quantisers_are_the_softwares() {
    use super::kernels::K_I16;
    use super::{Engine, Picture, Setup};
    let (width, height, strength) = (150, 94, 2.0);
    let cfg = config(width, height, 30);
    for show in [Show::Cuts, Show::Grass, Show::Screen] {
        let picture = &clip(&cfg, show, 1, 6)[0];
        let setup = Setup {
            width,
            height,
            chroma: cfg.chroma,
            bit_depth: 8,
            transform_8x8: true,
            max_vmv_r: 128,
            adapt: 0.5 * strength,
            inter: false,
        };
        let mut engine = Engine::new(Box::new(HostDevice::new(2)), setup)
            .unwrap()
            .unwrap();
        let input = engine.source(picture).unwrap();
        let frame = engine.frame().unwrap();
        let pic = Picture {
            input,
            qp: 30,
            refs: Vec::new(),
            frame,
            reference: false,
        };
        let flying = engine.encode(vec![pic]).unwrap().pop().unwrap();
        let (heads, _) = engine.records(flying).unwrap();
        let (w, h) = (width as usize, height as usize);
        let want = crate::encode::aq::ctb_offsets(&picture[..w * h], w, w, h, 4, 8, strength);
        let mut moved = 0;
        for (i, (head, want)) in heads.iter().zip(&want).enumerate() {
            // The others have the quantiser before theirs.
            if head.bits & 7 == u32::from(K_I16) || head.bits >> 4 & 63 != 0 {
                let got = i32::from(head.qp) - 30;
                assert!((got - want).abs() <= 1, "{show:?} {i}: {got} for {want}");
                moved += i32::from(got != 0);
            }
        }
        assert!(moved > 5, "{show:?}: only {moved} moved");
    }
}
