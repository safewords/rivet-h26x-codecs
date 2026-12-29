use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::kernels::{
    CBF_CELL, HevcEncTask, HevcEncUnit, TASK_FORWARD, TASK_LINE, TASK_QUANTISE, TASK_REBUILD,
    TASK_TRY, TASKS,
};
use super::*;
use crate::encode::Preset;
use crate::encode::h265::H265Encoder;
use crate::encode::h265_tune::apply_preset;
use crate::gpu::device::{Buf, HostDevice, Read};
use crate::gpu::hevc::tests::Failing;
use crate::hevc::HevcDecoder;
use kernels::cost;

/// A repeatable source of numbers.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Content {
    /// One value.
    Flat,
    /// Every sample of every picture on its own.
    Noise,
    /// Texture that slides, with an object of another speed over it.
    Moving,
    /// The same, another scene every five pictures.
    Cuts,
    /// Hard-edged small shapes, most of which stay.
    Screen,
}
const CONTENTS: [Content; 5] = [
    Content::Flat,
    Content::Noise,
    Content::Moving,
    Content::Cuts,
    Content::Screen,
];

/// Smooth noise at a point in 1/16 samples, 0 to 255.
fn texture(seed: u64, x: i64, y: i64) -> i64 {
    let at = |x: i64, y: i64| {
        let mut d = Dice(seed ^ (x as u64).wrapping_mul(0x9E37_79B9) ^ ((y as u64) << 32) | 1);
        d.next();
        d.next();
        d.below(256) as i64
    };
    let mut sum = 0;
    for (cell, weight) in [(256i64, 3), (64, 1)] {
        let (cx, cy) = (x.div_euclid(cell), y.div_euclid(cell));
        let (fx, fy) = (x.rem_euclid(cell), y.rem_euclid(cell));
        let top = at(cx, cy) * (cell - fx) + at(cx + 1, cy) * fx;
        let low = at(cx, cy + 1) * (cell - fx) + at(cx + 1, cy + 1) * fx;
        sum += weight * ((top * (cell - fy) + low * fy) / (cell * cell));
    }
    sum / 4
}

/// `count` pictures of `content`, packed as the encoder takes them.
fn pictures(content: Content, w: u32, h: u32, depth: u32, count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut dice = Dice(seed | 1);
    (0..count as i64)
        .map(|t| {
            let mut out = Vec::new();
            for c in 0..3i64 {
                let s = i64::from(c != 0);
                let (pw, ph) = ((i64::from(w) + s) >> s, (i64::from(h) + s) >> s);
                for y in 0..ph {
                    for x in 0..pw {
                        let (lx, ly) = (x << s, y << s);
                        let scene = if content == Content::Cuts { t / 5 } else { 0 };
                        let seed = (seed + 10 * scene as u64 + c as u64) << 8;
                        let v = match content {
                            Content::Flat => 90 + 20 * c,
                            Content::Noise => dice.below(256) as i64,
                            Content::Moving | Content::Cuts => {
                                let (ox, oy) = (i64::from(w) / 4 + 3 * t, i64::from(h) / 4 + t);
                                let inside = (lx - ox).abs() < i64::from(w) / 8
                                    && (ly - oy).abs() < i64::from(h) / 8;
                                if inside {
                                    texture(seed + 7, 16 * lx - 48 * t, 16 * ly - 16 * t)
                                } else {
                                    texture(seed, 16 * lx + 21 * t, 16 * ly - 9 * t)
                                }
                            }
                            Content::Screen => {
                                let moved = if ly % 96 < 24 { 4 * t } else { 0 };
                                let (gx, gy) = ((lx + moved) / 5, ly / 7);
                                if (gx * 7 + gy * 13 + gx * gy) % 5 < 2 {
                                    20 + 60 * c
                                } else {
                                    235 - 40 * c
                                }
                            }
                        };
                        if depth > 8 {
                            let v = ((v as u16) << (depth - 8)) | (v as u16 & 3);
                            out.extend(v.to_le_bytes());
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

fn encode_on(
    cfg: &Config,
    pictures: &[Vec<u8>],
    device: Box<dyn Device>,
) -> Result<(Vec<Access>, Vec<Vec<u8>>, HevcEncoderDeviceStats)> {
    let mut e = H265Encoder::with_device(cfg.clone(), device)?;
    e.keep_reconstructions(true);
    let mut out = Vec::new();
    for p in pictures {
        out.extend(e.push(p)?);
    }
    out.extend(e.flush()?);
    let stats = e.device_stats().expect("there is a device");
    Ok((out, e.reconstructions().to_vec(), stats))
}

fn decode(accesses: &[Access]) -> Vec<Vec<u8>> {
    let mut d = HevcDecoder::with_threads(1);
    let mut out = Vec::new();
    for a in accesses {
        d.push_annexb(&a.data).expect("the stream decodes");
        while let Some(p) = d.next_picture() {
            out.push(p.into_packed());
        }
    }
    d.flush().expect("and ends");
    while let Some(p) = d.next_picture() {
        out.push(p.into_packed());
    }
    assert_eq!(d.warnings(), 0, "the decoder has complaints");
    out
}

/// A decoder's picture, whose sides are even (the conformance window counts
/// in twos), as large as the encoder was asked for.
fn cropped(cfg: &Config, picture: &[u8]) -> Vec<u8> {
    let bytes = if cfg.bit_depth > 8 { 2 } else { 1 };
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let mut out = Vec::new();
    let mut plane = picture;
    for down in [1, 2, 2] {
        let row = w.next_multiple_of(2) / down * bytes;
        let (this, rest) = plane.split_at(row * (h.next_multiple_of(2) / down));
        for line in this.chunks_exact(row).take(h.div_ceil(down)) {
            out.extend(&line[..w.div_ceil(down) * bytes]);
        }
        plane = rest;
    }
    out
}

/// Encodes, decodes, and holds the decoder's pictures to the device's.
fn round_trip(cfg: &Config, pictures: &[Vec<u8>], what: &str) -> HevcEncoderDeviceStats {
    let (accesses, shown, stats) =
        encode_on(cfg, pictures, Box::new(HostDevice::new(4))).expect("it encodes");
    assert_eq!(accesses.len(), pictures.len(), "{what}");
    let decoded = decode(&accesses);
    assert_eq!(decoded.len(), pictures.len(), "{what}: pictures decoded");
    for (a, shown) in accesses.iter().zip(&shown) {
        let got = &cropped(cfg, &decoded[a.display as usize]);
        assert_eq!(got.len(), shown.len(), "{what}");
        if let Some(i) = got.iter().zip(shown).position(|(a, b)| a != b) {
            panic!(
                "{what}: picture {} (coded {}) differs from byte {i} of {}: decoded {}, device {}",
                a.display,
                a.encode_index,
                got.len(),
                got[i],
                shown[i]
            );
        }
    }
    stats
}

fn config(w: u32, h: u32) -> Config {
    Config {
        width: w,
        height: h,
        threads: 1,
        ..Config::default()
    }
}

#[test]
fn intra_pictures_decode_to_what_the_device_has() {
    for (w, h) in [
        (16, 16),
        (17, 19),
        (40, 24),
        (64, 64),
        (65, 63),
        (98, 34),
        (176, 144),
    ] {
        for content in CONTENTS {
            let p = pictures(content, w, h, 8, 2, 5);
            let cfg = Config {
                gop: 0,
                ..config(w, h)
            };
            round_trip(&cfg, &p, &format!("{w}x{h} {content:?}"));
        }
    }
}

/// Every GOP shape the scheduler has.
fn shapes() -> Vec<(&'static str, Config)> {
    let c = |gop, bframes, max_refs, pyramid| Config {
        gop,
        bframes,
        max_refs,
        pyramid,
        ..config(0, 0)
    };
    vec![
        ("I", c(0, 0, 1, false)),
        ("P", c(8, 0, 1, false)),
        ("P, 4 references", c(250, 0, 4, false)),
        ("B", c(250, 2, 1, false)),
        ("B pyramid", c(250, 3, 2, true)),
    ]
}

#[test]
fn every_gop_decodes_to_what_the_device_has() {
    for (name, shape) in shapes() {
        for content in CONTENTS {
            for (depth, sao) in [(8, false), (8, true), (10, true)] {
                let (w, h) = (152, 104);
                let p = pictures(content, w, h, depth, 9, 11);
                let cfg = Config {
                    width: w,
                    height: h,
                    bit_depth: depth,
                    sao,
                    ..shape.clone()
                };
                let what = format!("{name} {content:?} {depth} bits sao {sao}");
                round_trip(&cfg, &p, &what);
            }
        }
    }
}

/// The quantiser's whole range, at both depths' ends.
#[test]
fn every_qp_decodes_to_what_the_device_has() {
    for content in [Content::Noise, Content::Moving, Content::Screen] {
        for qp in (0..=51).step_by(3) {
            let depth = [8, 10, 9][qp as usize / 3 % 3];
            let p = pictures(content, 90, 74, depth, 4, 3);
            let cfg = Config {
                rate: RateControl::ConstantQp(qp),
                bit_depth: depth,
                gop: 250,
                bframes: 1,
                sao: true,
                ..config(90, 74)
            };
            round_trip(&cfg, &p, &format!("{content:?} {depth} bits QP {qp}"));
        }
    }
}

/// Configurations nobody chose. `H26X_ENC_SEEDS=n` runs more of them.
#[test]
fn random_configurations_decode_to_what_the_device_has() {
    let seeds = std::env::var("H26X_ENC_SEEDS").ok();
    let seeds = seeds.and_then(|v| v.parse().ok()).unwrap_or(40);
    for seed in 1..=seeds {
        let mut d = Dice(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(seed));
        d.next();
        let (w, h) = (16 + d.below(180) as u32, 16 + d.below(120) as u32);
        let content = CONTENTS[d.below(5) as usize];
        let count = 1 + d.below(12) as usize;
        let mut cfg = Config {
            bit_depth: 8 + d.below(3) as u32,
            rate: RateControl::ConstantQp(d.below(52) as u8),
            gop: [0, 1, 2, 5, 250][d.below(5) as usize],
            bframes: d.below(5) as u32,
            max_refs: 1 + d.below(5) as u32,
            pyramid: d.below(2) == 1,
            sao: d.below(4) != 0,
            ..config(w, h)
        };
        if d.below(4) == 0 {
            let preset = [Preset::Veryfast, Preset::Medium, Preset::Slow];
            apply_preset(&mut cfg, preset[d.below(3) as usize]);
        }
        if d.below(4) == 0 {
            cfg.rate = RateControl::Bitrate {
                bps: 20_000 + d.below(3_000_000) as u32,
            };
        }
        let p = pictures(content, w, h, cfg.bit_depth, count, seed);
        round_trip(&cfg, &p, &format!("seed {seed}: {content:?} {cfg:?}"));
    }
}

/// Threads, of the caller's or the device's, change nothing.
#[test]
fn the_bytes_do_not_depend_on_threads() {
    let p = pictures(Content::Cuts, 200, 136, 8, 14, 21);
    for rate in [
        RateControl::ConstantQp(27),
        RateControl::Bitrate { bps: 400_000 },
    ] {
        let mut want = None;
        for (threads, device) in [(1, 1), (1, 3), (2, 1), (4, 4), (9, 2)] {
            let cfg = Config {
                gop: 250,
                bframes: 3,
                pyramid: true,
                sao: true,
                rate,
                threads,
                ..config(200, 136)
            };
            let device = Box::new(HostDevice::new(device));
            let got = encode_on(&cfg, &p, device).expect("it encodes").0;
            let got: Vec<Vec<u8>> = got.into_iter().map(|a| a.data).collect();
            let want = want.get_or_insert_with(|| got.clone());
            assert!(*want == got, "{rate:?}, {threads} threads");
        }
    }
}

/// Wherever the device fails there is an error, and nothing but errors
/// afterwards.
#[test]
fn a_failing_device_is_an_error() {
    let p = pictures(Content::Moving, 64, 64, 8, 5, 2);
    let encode = |fail: u64, threads| -> Result<usize> {
        let device = Failing {
            device: HostDevice::new(1),
            calls: 0,
            fail,
        };
        let cfg = Config {
            gop: 3,
            bframes: 1,
            sao: true,
            threads,
            ..config(64, 64)
        };
        let mut e = H265Encoder::with_device(cfg, Box::new(device))?;
        let mut n = 0;
        let mut failed = None;
        for p in &p {
            match e.push(p) {
                Ok(a) => {
                    assert!(failed.is_none(), "it works again after {failed:?}");
                    n += a.len();
                }
                Err(e) => failed = Some(e),
            }
        }
        match e.flush() {
            Ok(a) => {
                assert!(failed.is_none(), "it works again after {failed:?}");
                n += a.len();
            }
            Err(e) => failed = Some(e),
        }
        failed.map_or(Ok(n), Err)
    };
    let mut fail = 0;
    loop {
        match encode(fail, 1 + fail as usize % 3) {
            Err(Error::Device(e)) => assert!(e.to_string().contains("plug"), "{e}"),
            Err(e) => panic!("call {fail}: {e}"),
            Ok(n) => {
                assert_eq!(n, p.len());
                break;
            }
        }
        fail += 1;
    }
    assert!(fail > 200, "only {fail} calls");
}

#[test]
fn a_forced_idr_is_one() {
    let p = pictures(Content::Moving, 80, 48, 8, 10, 4);
    let cfg = Config {
        gop: 250,
        bframes: 2,
        ..config(80, 48)
    };
    let mut e = H265Encoder::with_device(cfg, Box::new(HostDevice::new(2))).unwrap();
    let mut out = Vec::new();
    for (i, p) in p.iter().enumerate() {
        if i == 5 {
            e.force_idr();
        }
        out.extend(e.push(p).unwrap());
    }
    out.extend(e.flush().unwrap());
    let idr: Vec<_> = out
        .iter()
        .filter(|a| a.keyframe)
        .map(|a| a.display)
        .collect();
    assert_eq!(idr, [0, 5]);
    assert_eq!(decode(&out).len(), 10);
    // Nobody asked for the pictures themselves.
    #[allow(
        clippy::assert_is_empty,
        reason = "an empty array does not say what it would hold"
    )]
    {
        assert!(e.reconstructions().is_empty());
    }
}

/// A bitrate is met, whatever the pictures.
#[test]
fn a_bitrate_is_met() {
    for (content, bps) in [
        (Content::Moving, 300_000),
        (Content::Cuts, 600_000),
        (Content::Noise, 4_000_000),
    ] {
        let p = pictures(content, 176, 144, 8, 60, 9);
        let cfg = Config {
            gop: 30,
            bframes: 2,
            rate: RateControl::Bitrate { bps },
            threads: 4,
            ..config(176, 144)
        };
        let device = Box::new(HostDevice::new(4));
        let (out, ..) = encode_on(&cfg, &p, device).expect("it encodes");
        let size: usize = out.iter().map(|a| a.data.len()).sum();
        let got = size as f64 * 8.0 * 30.0 / 60.0;
        let ratio = got / f64::from(bps);
        assert!((0.85..1.15).contains(&ratio), "{content:?}: {ratio:.3}");
    }
}

/// However many of a picture's levels the first copy guesses there are, one
/// word short included, the picture is the same.
#[test]
fn levels_past_the_first_copy_are_fetched() {
    let mut one_short = 0;
    for qp in 10..22 {
        let cfg = Config {
            rate: RateControl::ConstantQp(qp),
            ..config(64, 64)
        };
        let picture = &pictures(Content::Noise, 64, 64, 8, 1, 4)[0];
        // The bytes when the largest picture so far had `most` words, and
        // how many this one has.
        let code = |most: usize| {
            let device = Box::new(HostDevice::new(1));
            let mut e = DeviceEncoder::new(cfg.clone(), device).expect("it can");
            e.gpu.most_words[0] = most;
            let mut out = e.push(picture).expect("it encodes");
            out.extend(e.flush().expect("it encodes"));
            (out.remove(0).data, e.gpu.most_words[0])
        };
        let (want, words) = code(0);
        assert!(words > 2048 + 100, "too few to be cut: {words}");
        let copied = |most: usize| most + most / 4 + 2048;
        for most in (0..words).filter(|m| copied(*m).abs_diff(words) <= 3) {
            one_short += u32::from(copied(most) + 1 == words && words % 2 == 0);
            assert!(code(most).0 == want, "qp {qp}, {words} words, {most}");
        }
    }
    assert!(one_short > 0);
}

/// What cannot be honoured is refused by name, before any picture.
#[test]
fn what_it_cannot_do_it_says() {
    let bitrate = RateControl::Bitrate { bps: 1_000_000 };
    let base = config(64, 64);
    let refused = [
        (
            "chroma",
            Config {
                chroma: ChromaFormat::Yuv444,
                ..base.clone()
            },
        ),
        (
            "chroma",
            Config {
                chroma: ChromaFormat::Yuv422,
                ..base.clone()
            },
        ),
        (
            "chroma",
            Config {
                chroma: ChromaFormat::Monochrome,
                ..base.clone()
            },
        ),
        (
            "bit_depth",
            Config {
                bit_depth: 12,
                ..base.clone()
            },
        ),
        (
            "lossless",
            Config {
                rate: RateControl::Lossless,
                ..base.clone()
            },
        ),
        (
            "cpb_ms",
            Config {
                rate: bitrate,
                cpb_ms: 1000,
                ..base.clone()
            },
        ),
        (
            "lookahead",
            Config {
                rate: bitrate,
                lookahead: 10,
                ..base.clone()
            },
        ),
        (
            "aq_strength",
            Config {
                aq_strength: 1.0,
                ..base.clone()
            },
        ),
        (
            "weighted_pred",
            Config {
                weighted_pred: true,
                ..base.clone()
            },
        ),
        (
            "width",
            Config {
                width: 8,
                ..base.clone()
            },
        ),
    ];
    for (name, cfg) in refused {
        match H265Encoder::with_device(cfg, Box::new(HostDevice::new(1))) {
            Err(Error::Unsupported(e)) => assert!(e.contains(name), "{name}: {e}"),
            Err(e) => panic!("{name}: {e}"),
            Ok(_) => panic!("{name} is taken"),
        }
    }
}

/// What goes to the device as bytes has none that mean nothing.
#[test]
fn the_parameters_have_no_padding() {
    use std::mem::size_of;
    // Pointers, then what is not one.
    let search = 1 + 3 + 1 + 3 + 1 + 2 + 3 + 3 + 4 * 3;
    let decided = 5 * 4 + 3 * 3 + 3;
    let coded = 4 * 3 + 1 + 6 + 4;
    let pointers = search + decided + coded;
    let words = 2 + 1 + 3 + 3 + 3 + 1 + 3 + 4 + 2;
    assert_eq!(
        size_of::<HevcEncPicture>(),
        size_of::<crate::gpu::hevc::kernels::HevcPicture>() + 8 * pointers + 4 * words
    );
    assert_eq!(size_of::<HevcEncTask>(), 36);
    assert_eq!(size_of::<HevcEncUnit>(), 20);
}

/// Mean squared error of all samples, 8 bits.
fn error(a: &[Vec<u8>], b: &[Vec<u8>]) -> f64 {
    let pairs = || a.iter().flatten().zip(b.iter().flatten());
    let sum: f64 = pairs()
        .map(|(a, b)| f64::from(a.abs_diff(*b)).powi(2))
        .sum();
    sum / pairs().count() as f64
}

/// A search or a decision gone wrong still decodes: it is seen by what it
/// costs. Bits and error against the software encoder's, whose choices these
/// are not, so with some room.
#[test]
fn it_codes_about_as_well_as_the_software() {
    for (name, shape) in shapes() {
        for content in [Content::Moving, Content::Cuts, Content::Screen] {
            // Not a multiple of anything: the borders count too.
            let (w, h) = (202, 154);
            let p = pictures(content, w, h, 8, 10, 17);
            let cfg = Config {
                width: w,
                height: h,
                sao: true,
                rate: RateControl::ConstantQp(30),
                ..shape.clone()
            };
            let (out, _, stats) =
                encode_on(&cfg, &p, Box::new(HostDevice::new(4))).expect("it encodes");
            let mut e = H265Encoder::new(cfg.clone()).unwrap();
            let mut software = Vec::new();
            for p in &p {
                software.extend(e.push(p).unwrap());
            }
            software.extend(e.flush().unwrap());
            let measure = |a: &[Access]| {
                let size: usize = a.iter().map(|a| a.data.len()).sum();
                (size as f64, error(&decode(a), &p))
            };
            let (a, b) = (measure(&out), measure(&software));
            let (size, wrong) = (a.0 / b.0, a.1 / b.1);
            println!(
                "{name} {content:?}: size {size:.3} error {wrong:.3} units {:?}",
                stats.units
            );
            assert!(size < 1.15, "{name} {content:?}: {size:.3} times the size");
            assert!(
                wrong < 1.15,
                "{name} {content:?}: {wrong:.3} times the error"
            );
        }
    }
}

/// A device some of whose copies come back with other bytes, and which looks
/// at what it is asked to launch before it does.
struct Altering {
    device: HostDevice,
    dice: Dice,
    /// One copy in this many is altered; 0 for none.
    every: u64,
    /// Copies of this length are left alone: the units', whose check would
    /// hide what comes after it.
    spared: usize,
    altered: Arc<AtomicU64>,
    /// Per kernel, the end of its largest launch. Fixed once `every` is not 0.
    ends: Arc<Mutex<HashMap<&'static str, u32>>>,
}

impl Altering {
    /// Changes `out` a little, as numbers of some size or in bulk.
    fn alter(&mut self, out: &mut [u8]) {
        if self.every == 0
            || out.is_empty()
            || out.len() == self.spared
            || self.dice.below(self.every) != 0
        {
            return;
        }
        self.altered.fetch_add(1, Ordering::Relaxed);
        for _ in 0..=self.dice.below(3) {
            let len = out.len() as u64;
            // The beginning has the first units, and SAO and places.
            let within = [len, len.min(64), len.min(2048)][self.dice.below(3) as usize];
            let at = self.dice.below(within) as usize;
            let value = self.dice.next().to_le_bytes();
            match self.dice.below(6) {
                0 => out[at] ^= 1 << (value[0] & 7),
                1 => out[at] = value[0],
                2 => out[at] = [0, 1, 2, 3, 4, 5, 127, 255][value[0] as usize & 7],
                3 => {
                    let n = 4.min(out.len() - at);
                    out[at..at + n].copy_from_slice(&value[..n]);
                }
                4 => {
                    let n = (1 + value[0] as usize).min(out.len() - at);
                    out[at..at + n].fill([0, 255, value[1]][value[2] as usize % 3]);
                }
                _ => {
                    // Right values in the wrong places.
                    let n = 18 * (1 + value[0] as usize % 8);
                    let from = self.dice.below(len) as usize;
                    let n = n.min(out.len() - at).min(out.len() - from);
                    out.copy_within(from..from + n, at);
                }
            }
        }
    }

    /// Whether the blocks of a launch, `per` items each, are inside
    /// everything that they index.
    fn look_at_tasks(p: &HevcEncPicture, first: u32, count: u32, per: u32) {
        assert!(first.is_multiple_of(per) && count.is_multiple_of(per));
        let (first, count) = (first / per, count / per);
        assert!(count <= TASKS, "more blocks than there is room for");
        let cells = (p.pic.width[0] / 8 * (p.pic.height[0] / 8)) as usize;
        let log2 = 2 * p.pic.log2_ctb;
        let luma = (p.pic.ctbs_wide * p.pic.height[0].div_ceil(1 << p.pic.log2_ctb)) << log2;
        assert!((first + count) as usize <= 6 * cells, "too many blocks");
        for i in first..first + count {
            // SAFETY: the assertion above: there is room for so many.
            let t = unsafe { *p.tasks.add(i as usize) };
            let c = t.comp as usize;
            let largest = p.pic.log2_ctb - t.comp;
            assert!(c < 2 && (2..=largest).contains(&t.log2), "{t:?}");
            assert!(t.mode <= 34, "{t:?}");
            let n = 1u32 << t.log2;
            let (w, h) = (p.pic.width[c], p.pic.height[c]);
            assert!(t.x + n <= w && t.y + n <= h, "{t:?}");
            assert!(t.left == 0 || t.x > 0 && t.y + t.left <= h, "{t:?}");
            assert!(t.top == 0 || t.y > 0 && t.x + t.top <= w, "{t:?}");
            assert!(t.left <= 2 * n && t.top <= 2 * n, "{t:?}");
            assert!(t.place + n * n <= luma >> (2 * c), "{t:?}");
            assert!((t.cbf as usize) < cells * CBF_CELL, "{t:?}");
        }
    }
}

impl Device for Altering {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.device.alloc(len)
    }
    fn free(&mut self, buf: Buf) {
        self.device.free(buf);
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.device.upload(dst, offset, data)
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.device.fill(dst, offset, len, value)
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.device.download(src, offset, out)?;
        self.alter(out);
        Ok(())
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        assert!(offset + len <= src.len, "a copy from outside");
        self.device.read(src, offset, len)
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.device.take(read, out)?;
        self.alter(out);
        Ok(())
    }
    fn run(&mut self, k: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        let per = match k.name {
            "hevc_enc_task_lines" => TASK_LINE,
            "hevc_enc_task_try" => TASK_TRY,
            "hevc_enc_task_forward" => TASK_FORWARD,
            "hevc_enc_task_quantise" => TASK_QUANTISE,
            "hevc_enc_task_rebuild" => TASK_REBUILD,
            _ => 0,
        };
        if per > 0 {
            // SAFETY: those kernels' parameters, in this process's memory.
            Self::look_at_tasks(unsafe { &*(params.ptr as *const _) }, first, count, per);
        } else {
            let mut ends = self.ends.lock().unwrap();
            let end = ends.entry(k.name).or_default();
            if self.every == 0 {
                *end = (first + count).max(*end);
            }
            assert!(
                first + count <= *end,
                "{} runs to {}",
                k.name,
                first + count
            );
        }
        self.device.run(k, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.device.finish()
    }
}

/// Whatever a device gives back, there is a stream or an error of the
/// device's: no panic, not one caught either, and no launch that a sound
/// device would not see. `H26X_ENC_ALTERED=n` runs more seeds.
#[test]
fn altered_copies_are_a_stream_or_an_error() {
    let seeds = std::env::var("H26X_ENC_ALTERED").ok();
    let few = if cfg!(debug_assertions) { 60 } else { 300 };
    let seeds = seeds.and_then(|v| v.parse().ok()).unwrap_or(few);
    let (w, h) = (98, 74);
    let clips =
        [Content::Moving, Content::Screen, Content::Noise].map(|c| pictures(c, w, h, 8, 6, 5));
    let units = (w.next_multiple_of(8) * h.next_multiple_of(8)) as usize / 64;
    let units = units * size_of::<HevcEncUnit>();
    let ends = Arc::default();
    let altered = Arc::new(AtomicU64::new(0));
    let encode = |clip: usize, shape: usize, every: u64, seed: u64| {
        let mut dice = Dice(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(seed + 1) | 1);
        dice.next();
        let device = Altering {
            device: HostDevice::new(1),
            dice,
            every,
            spared: if seed.is_multiple_of(4) { 0 } else { units },
            altered: altered.clone(),
            ends: Arc::clone(&ends),
        };
        let cfg = Config {
            sao: shape != 1,
            threads: 1 + seed as usize % 3,
            ..shapes()[shape].1.clone()
        };
        let cfg = Config {
            width: w,
            height: h,
            rate: match seed % 5 {
                0 if every != 0 => RateControl::Bitrate { bps: 200_000 },
                _ => RateControl::ConstantQp([24, 34, 10][clip]),
            },
            ..cfg
        };
        encode_on(&cfg, &clips[clip], Box::new(device))
    };
    let shapes = shapes().len();
    for clip in 0..3 {
        for shape in 0..shapes {
            encode(clip, shape, 0, 0).expect("nothing is altered");
        }
    }
    let (mut streams, mut errors) = (0, HashMap::<String, u32>::new());
    for seed in 0..seeds {
        let (clip, shape) = (seed as usize % 3, seed as usize / 3 % shapes);
        match encode(clip, shape, 1 + seed % 7, seed) {
            Ok((a, ..)) => {
                assert_eq!(a.len(), 6);
                streams += 1;
            }
            Err(Error::Device(e)) => {
                assert!(!e.0.contains("gave up"), "seed {seed}: a panic was caught");
                *errors.entry(e.0).or_default() += 1;
            }
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    println!("{streams} streams, {errors:?}, {altered:?} copies altered");
    assert!(streams > 0 && errors.len() > 3, "{streams} {errors:?}");
}

/// Two scenes by turns, each moving further between its pictures than any
/// search goes that starts from nothing: only the second reference has the
/// picture's content, and only its own pyramid says where.
#[test]
fn a_second_reference_is_searched_in_its_own_pyramid() {
    let (w, h) = (384, 256);
    let clip: Vec<Vec<u8>> = (0..10i64)
        .map(|t| {
            let mut out = Vec::new();
            for c in 0..3i64 {
                let s = i64::from(c != 0);
                for y in 0..i64::from(h) >> s {
                    for x in 0..i64::from(w) >> s {
                        // By 48 and 32 samples each time the scene is back.
                        let (x, y) = ((x << s) + 24 * (t & !1), (y << s) + 16 * (t & !1));
                        let seed = [0x51_A7E5, 0x9D_3C0B][t as usize & 1] + ((c as u64) << 40);
                        out.push(texture(seed, 16 * x, 16 * y) as u8);
                    }
                }
            }
            out
        })
        .collect();
    let cfg = Config {
        gop: 250,
        max_refs: 2,
        rate: RateControl::ConstantQp(28),
        ..config(w, h)
    };
    let (out, _, stats) = encode_on(&cfg, &clip, Box::new(HostDevice::new(4))).unwrap();
    let sizes: Vec<_> = out.iter().map(|a| a.data.len()).collect();
    println!("{sizes:?} {stats:?}");
    for (i, size) in sizes.iter().enumerate().skip(2) {
        // What the scene took when it was new.
        let new = sizes[i & 1];
        assert!(2 * size < new, "picture {i}: {size} bytes, the scene {new}");
    }
}

/// The sum of the magnitudes of a Hadamard transform of `n` x `n` values.
fn hadamard(d: &[i32], n: usize) -> i32 {
    let sign = |a: usize, b: usize| 1 - 2 * ((a & b).count_ones() as i32 & 1);
    let mut sum = 0;
    for (u, v) in (0..n * n).map(|k| (k % n, k / n)) {
        let of = |i: usize| d[i] * sign(u, i % n) * sign(v, i / n);
        sum += (0..n * n).map(of).sum::<i32>().abs();
    }
    sum
}

/// The kernels do these two or eight samples at a time.
#[test]
fn packed_arithmetic_is_the_plain_kind() {
    let mut dice = Dice(5);
    for round in 0..2000 {
        // Noise, and the largest differences of 10 bits there are.
        let most = if round % 3 == 0 { 1023 } else { 40 };
        let d: Vec<i32> = (0..64)
            .map(|_| match dice.below(4) {
                0 => most,
                1 => -most,
                _ => dice.below(2 * most as u64 + 1) as i32 - most,
            })
            .collect();
        let pair = |a: i32, b: i32| a + (b << 16);
        let rows = |y: i32| -> [i32; 4] {
            let r = &d[8 * y as usize..][..8];
            std::array::from_fn(|i| pair(r[i], r[i + 4]))
        };
        assert_eq!(cost::satd8(rows), (hadamard(&d, 8) + 2) >> 2);
        let rows = |y: i32| -> [i32; 2] {
            let r = &d[4 * y as usize..][..4];
            std::array::from_fn(|i| pair(r[i], r[i + 2]))
        };
        assert_eq!(cost::satd4(rows), (hadamard(&d[..16], 4) + 1) >> 1);
        assert_eq!(cost::sizes(pair(d[0], d[1])), d[0].abs() + d[1].abs());

        let bytes: Vec<u64> = (0..4).map(|_| dice.next()).collect();
        let row = bytes.as_ptr().cast::<u8>();
        let plain: Vec<u8> = bytes.iter().flat_map(|v| v.to_le_bytes()).collect();
        for x in 0..=24 {
            // SAFETY: 32 bytes from an address that is a multiple of 8.
            let a = unsafe { kernels::Eight::load(row, x) };
            assert_eq!(a.0.to_le_bytes(), plain[x..x + 8]);
            let b = kernels::Eight(bytes[0]);
            let of = |i: usize| (i32::from(plain[x + i]), i32::from(plain[i]));
            let mean = a.mean(b).0.to_le_bytes();
            let less = a.less(b);
            let four = [a.four(false), a.four(true)].concat();
            for i in 0..8 {
                let (p, q) = of(i);
                assert_eq!(i32::from(mean[i]), (p + q + 1) >> 1);
                assert_eq!(four[i], p);
                if i < 4 {
                    let (r, s) = of(i + 4);
                    assert_eq!(less[i], pair(p - q, r - s));
                }
            }
        }
    }
}

/// What a mode costs is worked out by columns for half of the modes, and what
/// it predicts by tiles: both as if sample by sample.
#[test]
fn intra_modes_cost_what_their_predictions_do() {
    const WIDE: usize = 128;
    let mut dice = Dice(9);
    for (round, log2) in (0..24).flat_map(|r| (2..=5).map(move |l| (r, l))) {
        let depth = 8 + 2 * (round & 1);
        let of = |d: &mut Dice| d.below(1 << depth) as u16;
        let picture: Vec<u16> = (0..WIDE * WIDE).map(|_| of(&mut dice)).collect();
        let n = 1usize << log2;
        let at = 40 * WIDE + 40;
        let edge = kernels::Edge {
            // SAFETY: the block and all around it are inside.
            at: unsafe { picture.as_ptr().add(at) },
            stride: WIDE,
            n,
            left: dice.below(3) as usize * n,
            top: dice.below(3) as usize * n,
            depth,
        };
        let mut line = vec![0u16; 8 * n + 8];
        for part in 0..kernels::parts_of_line(n) {
            // SAFETY: a line's length.
            unsafe { kernels::write_line(&edge, part, line.as_mut_ptr()) };
        }
        for (mode, luma) in (0..35).flat_map(|m| [(m, true), (m, false)]) {
            // SAFETY: the line is whole, and the samples asked for the block's.
            unsafe {
                let i = kernels::Intra::new(line.as_ptr(), log2, luma, mode, depth);
                let one = |x: usize, y: usize| i.row::<1>(x as i32, y as i32)[0];
                for (x, y) in (0..n * n / 16).map(|k| (k * 4 % n, k * 4 / n * 4)) {
                    let tile = i.tile(x as i32, y as i32).concat();
                    let plain: Vec<i32> = (0..16).map(|k| one(x + k % 4, y + k / 4)).collect();
                    assert_eq!(tile, plain, "mode {mode}, {n}: {x}, {y}");
                }
                let side = n.min(8);
                for (x, y) in (0..n * n / side / side).map(|k| (k * side % n, k * side / n * side))
                {
                    let src = picture.as_ptr().add(at + y * WIDE + x);
                    let d: Vec<i32> = (0..side * side)
                        .map(|k| (k % side, k / side))
                        .map(|(u, v)| i32::from(*src.add(v * WIDE + u)) - one(x + u, y + v))
                        .collect();
                    let (cost, plain) = if n == 4 {
                        let of = kernels::Tile4::load(src, WIDE);
                        (i.satd4(&of), (hadamard(&d, 4) + 1) >> 1)
                    } else {
                        let of = kernels::Tile8::load(src, WIDE);
                        (i.satd8(&of, x as i32, y as i32), (hadamard(&d, 8) + 2) >> 2)
                    };
                    assert_eq!(cost, plain, "mode {mode}, {n}: {x}, {y}");
                }
            }
        }
    }
}
