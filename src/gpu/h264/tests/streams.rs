//! Real streams: the repository's, and the encoder's.

use super::{Rng, check};
use crate::ChromaFormat::{self, Monochrome, Yuv420, Yuv422, Yuv444};
use crate::encode::h264::H264Encoder;
use crate::encode::{BWeighting, Config, Entropy, FieldCoding, FieldOrder, RateControl};
use crate::gpu::device::HostDevice;
use crate::h264::H264Decoder;

fn nals(annexb: &[u8]) -> Vec<Vec<u8>> {
    crate::nal::annexb_nals(annexb)
        .map(<[u8]>::to_vec)
        .collect()
}

#[test]
fn the_repositorys_streams() {
    for (name, data) in [
        (
            "cabac",
            &include_bytes!("../../../../tests/data/tiny_cabac.264")[..],
        ),
        (
            "cavlc",
            &include_bytes!("../../../../tests/data/tiny_cavlc.264")[..],
        ),
    ] {
        assert!(check(name, &nals(data)) > 1);
    }
}

/// `n` pictures of a moving, fading pattern with noise and flat parts; the
/// two fields of an interlaced one move apart.
fn source(c: &Config, n: u32) -> Vec<Vec<u8>> {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let max = (1i32 << c.bit_depth) - 1;
    let (sw, sh) = c.chroma.subsampling();
    let planes = if c.chroma == Monochrome { 1 } else { 3 };
    (0..n)
        .map(|t| {
            let mut out = Vec::new();
            for p in 0..planes {
                let (sx, sy) = if p == 0 { (1, 1) } else { (sw, sh) };
                for y in 0..c.height.div_ceil(sy) {
                    for x in 0..c.width.div_ceil(sx) {
                        let t2 = match c.interlace {
                            Some(_) => 2 * t + (y & 1),
                            None => 2 * t,
                        } as i32;
                        let (px, py) = ((x * sx) as i32 - 3 * t2, (y * sy) as i32 + t2);
                        let v = match (px.div_euclid(24) + py.div_euclid(20)).rem_euclid(4) {
                            0 => 120 + ((px * 5 + py * 3) & 63),
                            1 => 90 + ((px ^ py) & 31) * 3,
                            2 => 60 + 20 * p,
                            _ => 40 + (py & 15) * 8 + (rng.next() & 7) as i32,
                        };
                        let v = v * (24 - t as i32) / 24 * max / 255;
                        let v = v.clamp(0, max) as u16;
                        if c.bit_depth > 8 {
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

fn encoded(name: &str, c: &Config, n: u32) {
    let mut e = H264Encoder::new(c.clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut stream = Vec::new();
    for p in source(c, n) {
        for a in e.push(&p).unwrap() {
            stream.extend(a.data);
        }
    }
    for a in e.flush().unwrap() {
        stream.extend(a.data);
    }
    assert_eq!(check(name, &nals(&stream)), n as usize, "{name}");
}

fn config(chroma: ChromaFormat, bit_depth: u32) -> Config {
    Config {
        width: 90,
        height: 70,
        bit_depth,
        chroma,
        gop: 9,
        bframes: 2,
        max_refs: 3,
        transform_8x8: true,
        subparts: true,
        ..Default::default()
    }
}

#[test]
fn every_format_and_depth() {
    for chroma in [Monochrome, Yuv420, Yuv422, Yuv444] {
        for depth in [8, 9, 10, 12, 14] {
            for (qp, entropy) in [(12, Entropy::Cavlc), (30, Entropy::Cabac)] {
                let c = Config {
                    rate: RateControl::ConstantQp(qp),
                    entropy,
                    ..config(chroma, depth)
                };
                encoded(&format!("{chroma:?} {depth} qp {qp}"), &c, 5);
            }
        }
    }
}

#[test]
fn interlaced() {
    for chroma in [Monochrome, Yuv420, Yuv422, Yuv444] {
        for depth in [8, 10] {
            for field_coding in [FieldCoding::Field, FieldCoding::Paff, FieldCoding::Mbaff] {
                if chroma == Yuv444 && field_coding == FieldCoding::Mbaff {
                    continue;
                }
                let c = Config {
                    height: 76,
                    interlace: Some(if depth == 8 {
                        FieldOrder::TopFirst
                    } else {
                        FieldOrder::BottomFirst
                    }),
                    field_coding,
                    ..config(chroma, depth)
                };
                encoded(&format!("{chroma:?} {depth} {field_coding:?}"), &c, 6);
            }
        }
    }
}

#[test]
fn tools() {
    let base = config(Yuv420, 8);
    let all = [
        (
            "lossless",
            Config {
                rate: RateControl::Lossless,
                bframes: 0,
                ..base.clone()
            },
        ),
        (
            "explicit weights",
            Config {
                weighted_pred: true,
                ..base.clone()
            },
        ),
        (
            "implicit weights",
            Config {
                b_weighting: Some(BWeighting::Implicit),
                ..base.clone()
            },
        ),
        (
            "legacy",
            Config {
                legacy_decisions: true,
                ..base.clone()
            },
        ),
        (
            "pyramid",
            Config {
                pyramid: true,
                bframes: 3,
                ..base.clone()
            },
        ),
        (
            "aq",
            Config {
                aq_strength: 1.0,
                ..base.clone()
            },
        ),
        (
            "one macroblock",
            Config {
                width: 2,
                height: 2,
                ..base.clone()
            },
        ),
        (
            "narrow",
            Config {
                width: 18,
                height: 130,
                ..base.clone()
            },
        ),
        (
            "intra",
            Config {
                gop: 1,
                bframes: 0,
                ..base.clone()
            },
        ),
        (
            "larger",
            Config {
                width: 354,
                height: 290,
                ..base.clone()
            },
        ),
        (
            "weights, 10-bit 4:2:2",
            Config {
                weighted_pred: true,
                ..config(Yuv422, 10)
            },
        ),
        (
            "lossless 4:4:4",
            Config {
                rate: RateControl::Lossless,
                bframes: 0,
                ..config(Yuv444, 10)
            },
        ),
    ];
    for (name, c) in all {
        encoded(name, &c, 7);
    }
}

/// A monochrome CAVLC stream as one of three separate colour planes, all
/// the same: `colour_plane_id` goes before `frame_num`, and nothing else of
/// a slice changes.
fn in_three_planes(mono: &[Vec<u8>]) -> Vec<Vec<u8>> {
    use crate::bitreader::BitReader;
    use crate::bitwriter::BitWriter;
    // What is left of `r`, up to the stop bit.
    fn rest(r: &mut BitReader, w: &mut BitWriter) {
        while r.more_rbsp_data() {
            w.bit(r.bit());
        }
        w.rbsp_trailing_bits();
    }
    let mut out = Vec::new();
    for n in mono {
        let kind = n[0] & 31;
        let rbsp = crate::nal::unescape_rbsp(&n[1..]);
        let mut r = BitReader::new(&rbsp);
        let mut emit = |w: BitWriter| {
            let mut v = vec![n[0]];
            v.extend(w.into_nal());
            out.push(v);
        };
        let mut w = BitWriter::new();
        match kind {
            7 => {
                r.bits(8);
                w.bits(8, 244);
                w.bits(16, r.bits(16));
                w.ue(r.ue());
                assert_eq!(r.ue(), 0, "monochrome");
                w.ue(3);
                w.flag(true);
                rest(&mut r, &mut w);
                emit(w);
            }
            1 | 5 => {
                for plane in 0..3 {
                    let mut r = BitReader::new(&rbsp);
                    let mut w = BitWriter::new();
                    (0..3).for_each(|_| w.ue(r.ue()));
                    w.bits(2, plane);
                    rest(&mut r, &mut w);
                    emit(w);
                }
            }
            _ => out.push(n.clone()),
        }
    }
    out
}

/// The planes of each picture, which are the monochrome stream's.
fn planes_match(name: &str, mono: &[Vec<u8>], got: &[crate::Picture]) {
    let (want, _) = super::decode(crate::h264::H264Decoder::with_threads(1), mono);
    assert_eq!(want.len(), got.len());
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        for (p, pl) in b.planes.iter().enumerate() {
            let len = a.data.len();
            let at = a
                .data
                .iter()
                .zip(&b.data[pl.offset..][..len])
                .position(|(a, b)| a != b);
            assert_eq!(at, None, "{name}: picture {i} plane {p}");
        }
    }
}

#[test]
fn separate_planes() {
    for coding in [
        None,
        Some(FieldCoding::Field),
        Some(FieldCoding::Paff),
        Some(FieldCoding::Mbaff),
    ] {
        for depth in [8, 10] {
            let c = Config {
                height: 76,
                entropy: Entropy::Cavlc,
                interlace: coding.map(|_| FieldOrder::TopFirst),
                field_coding: coding.unwrap_or(FieldCoding::Paff),
                ..config(Monochrome, depth)
            };
            let name = format!("separate planes {depth} {coding:?}");
            let mut e = H264Encoder::new(c.clone()).unwrap();
            let mut stream = Vec::new();
            for p in source(&c, 7) {
                e.push(&p)
                    .unwrap()
                    .into_iter()
                    .for_each(|a| stream.extend(a.data));
            }
            e.flush()
                .unwrap()
                .into_iter()
                .for_each(|a| stream.extend(a.data));
            let mono = nals(&stream);
            let three = in_three_planes(&mono);
            // The software decoder gets the second and third plane of an
            // interlaced picture wrong; the device's is held to the right
            // ones.
            for threads in [1, 4] {
                let d = H264Decoder::with_device(threads, Box::new(HostDevice::new(2)));
                let (got, errors) = super::decode(d, &three);
                assert_eq!(errors, 0, "{name}");
                planes_match(&name, &mono, &got);
            }
        }
    }
}

/// Launches per picture, by picture type.
#[test]
#[ignore = "a report: --ignored --nocapture"]
fn launches_per_picture() {
    for (name, (width, height), coding, bframes, gop) in [
        ("intra", (1920, 1080), None, 0, 1),
        ("IPBB", (1920, 1080), None, 2, 30),
        ("fields", (1280, 720), Some(FieldCoding::Field), 2, 30),
        ("MBAFF", (720, 576), Some(FieldCoding::Mbaff), 2, 30),
    ] {
        let c = Config {
            width,
            height,
            gop,
            bframes,
            interlace: coding.map(|_| FieldOrder::TopFirst),
            field_coding: coding.unwrap_or(FieldCoding::Paff),
            ..config(Yuv420, 10)
        };
        super::LAUNCHES.lock().unwrap().clear();
        encoded(name, &c, 7);
        let mut l = super::LAUNCHES.lock().unwrap().clone();
        l.truncate(l.len() / 2);
        println!("{name}: (launches, of them intra) {l:?}");
    }
}
