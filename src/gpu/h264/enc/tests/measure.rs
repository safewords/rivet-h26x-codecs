//! Compression, bounded in a test, and the measurements for
//! `docs/gpu-h264-encode.md`, which do not run by default.

use std::fmt::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Show, clip, config, encode};
use crate::encode::h264::H264Encoder;
use crate::encode::{Config, Preset};
use crate::gpu::device::{Buf, Device, DeviceResult, HostDevice, Kernel, Read};

/// Bits and luma PSNR of a coded clip.
fn quality(
    cfg: &Config,
    clip: &[Vec<u8>],
    units: &[(u64, usize)],
    recon: &[Vec<u8>],
) -> (f64, f64) {
    let luma = (cfg.width * cfg.height) as usize;
    let mut sum = 0f64;
    for ((d, _), r) in units.iter().zip(recon) {
        let src = &clip[*d as usize];
        let e: u64 = if cfg.bit_depth > 8 {
            let v = |b: &[u8], i: usize| i64::from(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
            (0..luma).map(|i| (v(src, i) - v(r, i)).pow(2) as u64).sum()
        } else {
            (0..luma)
                .map(|i| u64::from(src[i].abs_diff(r[i])).pow(2))
                .sum()
        };
        let mse = (e as f64 / luma as f64).max(1e-3);
        let max = f64::from((1u32 << cfg.bit_depth) - 1);
        sum += 10.0 * (max * max / mse).log10();
    }
    let bytes: usize = units.iter().map(|u| u.1).sum();
    (bytes as f64 * 8.0, sum / units.len() as f64)
}

/// Bjontegaard's rate difference of `b` against `a`, in percent: cubics of
/// the log rate over the PSNR, integrated over what both cover.
fn bd_rate(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let fit = |p: &[(f64, f64)]| {
        let mut m = [[0f64; 5]; 4];
        for &(rate, psnr) in p {
            for r in 0..4 {
                for c in 0..4 {
                    m[r][c] += (psnr - 35.0).powi((r + c) as i32);
                }
                m[r][4] += (psnr - 35.0).powi(r as i32) * rate.log10();
            }
        }
        for c in 0..4 {
            let top = (c..4).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()));
            m.swap(c, top.unwrap());
            let pivot = m[c];
            for (r, row) in m.iter_mut().enumerate() {
                if r != c {
                    let f = row[c] / pivot[c];
                    for k in 0..5 {
                        row[k] -= f * pivot[k];
                    }
                }
            }
        }
        [0, 1, 2, 3].map(|i| m[i][4] / m[i][i])
    };
    let ends = |p: &[(f64, f64)]| {
        p.iter().fold((f64::MAX, f64::MIN), |(l, h), q| {
            (l.min(q.1 - 35.0), h.max(q.1 - 35.0))
        })
    };
    let (ea, eb) = (ends(a), ends(b));
    let (lo, hi) = (ea.0.max(eb.0), ea.1.min(eb.1));
    let area = |c: [f64; 4]| -> f64 {
        (0..4)
            .map(|k| c[k] / (k + 1) as f64 * (hi.powi(k as i32 + 1) - lo.powi(k as i32 + 1)))
            .sum()
    };
    (10f64.powf((area(fit(b)) - area(fit(a))) / (hi - lo)) - 1.0) * 100.0
}

/// A search or a decision gone wrong still decodes to the reconstruction;
/// what it does is cost bits. Each clip may take little more, in percent of
/// what the software's fastest preset does at its quality, than it did when
/// this was written; both are the same in every run.
#[test]
fn compression_holds() {
    for (show, bounds) in [
        (Show::Moving, [-14.5, -14.0]),
        (Show::Camera, [-14.0, -11.5]),
        (Show::Grass, [0.0, -30.0]),
        (Show::Screen, [-10.5, -38.0]),
    ] {
        for (bframes, bound) in [0, 3].into_iter().zip(bounds) {
            let at = |qp| Config {
                bframes,
                pyramid: bframes > 1,
                transform_8x8: true,
                preset: Preset::Veryfast,
                ..config(190, 142, qp)
            };
            let clip = clip(&at(30), show, 9, 9);
            let qps = [22, 27, 32, 37];
            let device = qps.map(|qp| {
                let c = encode(&at(qp), &clip, 1);
                let sizes = c.units.iter().map(Vec::len);
                let units: Vec<_> = c.display.iter().copied().zip(sizes).collect();
                quality(&at(qp), &clip, &units, &c.recon)
            });
            let software = qps.map(|qp| {
                let mut e = H264Encoder::new(at(qp)).unwrap();
                let mut units = Vec::new();
                for p in &clip {
                    units.extend(e.push(p).unwrap());
                }
                units.extend(e.flush().unwrap());
                let units: Vec<_> = units.iter().map(|u| (u.display, u.data.len())).collect();
                quality(&at(qp), &clip, &units, e.reconstructions())
            });
            let more = bd_rate(&software, &device);
            println!("{show:?} b{bframes}: {more:+.1}%");
            assert!(more < bound, "{show:?} b{bframes}: {more:+.1}%");
        }
    }
}

/// Compression against the software encoder; `docs/gpu-h264-encode.md` has
/// the numbers. `H264_ENC_BD=full` also compares with the quantiser
/// propagation of the software's own tiers; `H264_ENC_BD_SIZE=720p` takes
/// larger pictures, and `H264_ENC_BD_SEED` another drawing of the clips.
#[test]
#[ignore = "a measurement"]
fn bd_rate_against_the_software_encoder() {
    let full = std::env::var("H264_ENC_BD").is_ok_and(|v| v == "full");
    let shows = [
        Show::Moving,
        Show::Cuts,
        Show::Camera,
        Show::Grass,
        Show::Screen,
    ];
    let seed = std::env::var("H264_ENC_BD_SEED").map_or(9, |s| s.parse().unwrap());
    let (w, h, frames) = match std::env::var("H264_ENC_BD_SIZE").as_deref() {
        Ok("720p") => (1280, 720, 9),
        _ => (352, 288, 25),
    };
    let mut jobs = Vec::new();
    for bframes in [0, 3] {
        for &show in &shows {
            jobs.push((bframes, show));
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(bframes, show)) = jobs.get(i) else {
                        return;
                    };
                    let at = |qp| Config {
                        bframes,
                        pyramid: bframes > 1,
                        transform_8x8: true,
                        ..config(w, h, qp)
                    };
                    let clip = clip(&at(30), show, frames, seed);
                    let qps = [22, 27, 32, 37];
                    let device = qps.map(|qp| {
                        let c = encode(&at(qp), &clip, 1);
                        let u: Vec<_> = c
                            .display
                            .iter()
                            .copied()
                            .zip(c.units.iter().map(Vec::len))
                            .collect();
                        quality(&at(qp), &clip, &u, &c.recon)
                    });
                    let mut line = format!("{show:?} b{bframes}:");
                    let mut points = String::new();
                    for (name, preset, tree) in [
                        ("veryfast", Preset::Veryfast, 0),
                        ("medium", Preset::Medium, 0),
                        ("veryfast+tree", Preset::Veryfast, 15),
                        ("medium+tree", Preset::Medium, 40),
                    ] {
                        if tree > 0 && !full {
                            continue;
                        }
                        let software = qps.map(|qp| {
                            let cfg = Config {
                                preset,
                                subparts: preset != Preset::Veryfast,
                                tree_lookahead: tree,
                                ..at(qp)
                            };
                            let mut e = H264Encoder::new(cfg.clone()).unwrap();
                            let mut u = Vec::new();
                            for p in &clip {
                                u.extend(e.push(p).unwrap());
                            }
                            u.extend(e.flush().unwrap());
                            let u: Vec<_> = u.iter().map(|u| (u.display, u.data.len())).collect();
                            quality(&cfg, &clip, &u, e.reconstructions())
                        });
                        write!(line, " {name} {:+.1}%", bd_rate(&software, &device)).unwrap();
                        for (s, d) in software.iter().zip(&device) {
                            writeln!(
                                points,
                                "    {name} {:.0} kbit {:.2} dB, device {:.0} kbit {:.2} dB",
                                s.0 / 1e3,
                                s.1,
                                d.0 / 1e3,
                                d.1
                            )
                            .unwrap();
                        }
                    }
                    lines.lock().unwrap().push((i, line, points));
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort_by_key(|l| l.0);
    for (_, l, p) in lines {
        println!("{l}\n{p}");
    }
}

/// Counts the time spent in a device.
struct Timed {
    host: HostDevice,
    spent: Arc<Mutex<Duration>>,
}

impl Timed {
    fn on<T>(&mut self, f: impl FnOnce(&mut HostDevice) -> T) -> T {
        let start = Instant::now();
        let r = f(&mut self.host);
        *self.spent.lock().unwrap() += start.elapsed();
        r
    }
}

impl Device for Timed {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.on(|d| d.alloc(len))
    }
    fn free(&mut self, buf: Buf) {
        self.on(|d| d.free(buf));
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.on(|d| d.upload(dst, offset, data))
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.on(|d| d.fill(dst, offset, len, value))
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.on(|d| d.download(src, offset, out))
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.on(|d| d.read(src, offset, len))
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.on(|d| d.take(read, out))
    }
    fn run(&mut self, k: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.on(|d| d.run(k, params, first, count))
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.on(HostDevice::finish)
    }
}

/// What a 1080p picture takes: launches, items, bytes each way, and the
/// CPU's time next to the software encoder's.
#[test]
#[ignore = "a measurement"]
fn work_per_1080p_picture() {
    for (bframes, qp) in [(0, 22), (0, 32), (3, 22), (3, 32)] {
        let cfg = Config {
            bframes,
            pyramid: bframes > 1,
            transform_8x8: true,
            preset: Preset::Veryfast,
            ..config(1920, 1080, qp)
        };
        let clip = clip(&cfg, Show::Moving, 9, 9);
        let spent = Arc::new(Mutex::new(Duration::ZERO));
        let device = Timed {
            host: HostDevice::new(4),
            spent: spent.clone(),
        };
        let mut enc = H264Encoder::with_device(cfg.clone(), Box::new(device)).unwrap();
        // The intra picture's share is told apart by coding it alone.
        let mut alone =
            H264Encoder::with_device(cfg.clone(), Box::new(HostDevice::new(4))).unwrap();
        alone.push(&clip[0]).unwrap();
        alone.flush().unwrap();
        let i = alone.device_stats().unwrap();
        let mut bytes = 0;
        let start = Instant::now();
        for p in &clip {
            bytes += enc
                .push(p)
                .unwrap()
                .iter()
                .map(|a| a.data.len())
                .sum::<usize>();
        }
        bytes += enc
            .flush()
            .unwrap()
            .iter()
            .map(|a| a.data.len())
            .sum::<usize>();
        let cpu = start.elapsed().checked_sub(*spent.lock().unwrap()).unwrap();
        let all = enc.device_stats().unwrap();
        let n = all.pictures - 1;
        println!(
            "b{bframes} qp{qp}: {} kbit a picture",
            bytes * 8 / clip.len() / 1000
        );
        println!(
            "  I: {} launches, {} items, {} up, {} down",
            i.launches, i.items, i.uploaded, i.downloaded
        );
        println!(
            "  P/B: {} launches ({} intra, {} filter levels), {} items, {} up, {} down",
            (all.launches - i.launches) / n,
            (all.intra_levels - i.intra_levels) / n,
            (all.filter_levels - i.filter_levels) / n,
            (all.items - i.items) / n,
            (all.uploaded - i.uploaded) / n,
            (all.downloaded - i.downloaded) / n
        );
        let mut soft = H264Encoder::new(cfg).unwrap();
        let start = Instant::now();
        for p in &clip {
            soft.push(p).unwrap();
        }
        soft.flush().unwrap();
        println!(
            "  CPU {:.1} ms a picture, the software encoder {:.1} ms (one thread each)",
            cpu.as_secs_f64() * 1e3 / clip.len() as f64,
            start.elapsed().as_secs_f64() * 1e3 / clip.len() as f64
        );
    }
}
