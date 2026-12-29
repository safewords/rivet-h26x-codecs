//! A device that fails, and configurations that are refused.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{Show, clip, config};
use crate::encode::h264::H264Encoder;
use crate::encode::{BWeighting, Config, Entropy, FieldOrder, RateControl};
use crate::gpu::device::{Buf, Device, DeviceError, DeviceResult, HostDevice, Kernel, Read};
use crate::{Error, Result};

/// The host, for `left` more calls.
struct Failing {
    host: HostDevice,
    left: Arc<AtomicU32>,
}

impl Failing {
    fn call(&self) -> DeviceResult<()> {
        let n = self.left.load(Ordering::Relaxed);
        if n == 0 {
            return Err(DeviceError("out of calls".into()));
        }
        self.left.store(n - 1, Ordering::Relaxed);
        Ok(())
    }
}

impl Device for Failing {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        self.call()?;
        self.host.alloc(len)
    }
    fn free(&mut self, buf: Buf) {
        self.host.free(buf);
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.call()?;
        self.host.upload(dst, offset, data)
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.call()?;
        self.host.fill(dst, offset, len, value)
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.call()?;
        self.host.download(src, offset, out)
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.call()?;
        self.host.read(src, offset, len)
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        self.call()?;
        self.host.take(read, out)
    }
    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.call()?;
        self.host.run(kernel, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.call()?;
        self.host.finish()
    }
}

/// Every call that can fail does, once: an error then and from then on, and
/// what came out before is the stream's beginning.
#[test]
fn a_failing_device_is_an_error() {
    let cfg = |threads| Config {
        bframes: 1,
        entropy: Entropy::Cavlc,
        transform_8x8: true,
        threads,
        ..config(32, 32, 30)
    };
    let clip = clip(&cfg(1), Show::Moving, 8, 1);
    let run = |calls: u32, threads: usize| -> (Vec<Vec<u8>>, Result<()>, u32) {
        let left = Arc::new(AtomicU32::new(calls));
        let device = Failing {
            host: HostDevice::new(1),
            left: left.clone(),
        };
        let mut out = Vec::new();
        let mut enc = match H264Encoder::with_device(cfg(threads), Box::new(device)) {
            Ok(e) => e,
            Err(e) => return (out, Err(e), 0),
        };
        let mut all = || -> Result<()> {
            enc.keep_reconstructions(true)?;
            for p in &clip {
                out.extend(enc.push(p)?.into_iter().map(|a| a.data));
            }
            out.extend(enc.flush()?.into_iter().map(|a| a.data));
            Ok(())
        };
        let r = all();
        if r.is_err() {
            assert!(matches!(enc.push(&clip[0]), Err(Error::Device(_))));
            assert!(matches!(enc.flush(), Err(Error::Device(_))));
            assert!(matches!(enc.push(&clip[0]), Err(Error::Device(_))));
        }
        (out, r, calls - left.load(Ordering::Relaxed))
    };
    let (whole, ok, calls) = run(u32::MAX, 1);
    ok.unwrap();
    assert_eq!(whole.len(), clip.len());
    for fail in 0..calls {
        let (out, r, _) = run(fail, 1 + (fail as usize & 1));
        assert!(matches!(r, Err(Error::Device(_))), "call {fail}: {r:?}");
        assert!(whole.starts_with(&out), "call {fail}");
    }
    println!("{calls} calls");
}

#[test]
fn what_is_not_supported_is_named() {
    let base = || config(64, 48, 30);
    let refused: Vec<(&str, Config)> = vec![
        (
            "interlaced",
            Config {
                interlace: Some(FieldOrder::TopFirst),
                ..base()
            },
        ),
        (
            "lossless",
            Config {
                rate: RateControl::Lossless,
                ..base()
            },
        ),
        (
            "weighted_pred",
            Config {
                weighted_pred: true,
                ..base()
            },
        ),
        (
            "b_weighting",
            Config {
                bframes: 1,
                b_weighting: Some(BWeighting::Implicit),
                ..base()
            },
        ),
        (
            "cpb_ms",
            Config {
                rate: RateControl::Bitrate { bps: 500_000 },
                cpb_ms: 1000,
                ..base()
            },
        ),
        (
            "tree_lookahead",
            Config {
                tree_lookahead: 10,
                ..base()
            },
        ),
        // The encoder's own refusals come through as they are.
        (
            "sample adaptive",
            Config {
                sao: true,
                ..base()
            },
        ),
        (
            "bit depth",
            Config {
                bit_depth: 7,
                ..base()
            },
        ),
    ];
    for (name, cfg) in refused {
        match H264Encoder::with_device(cfg, Box::new(HostDevice::new(1))) {
            Err(Error::Unsupported(m)) => assert!(m.contains(name), "{name}: {m}"),
            Err(e) => panic!("{name}: {e}"),
            Ok(_) => panic!("{name} is not refused"),
        }
    }
}

/// Pictures of the wrong size or with samples the depth does not have are
/// the caller's mistake, and the encoder goes on.
#[test]
fn a_bad_picture_is_refused_and_forgotten() {
    let cfg = Config {
        bit_depth: 10,
        ..config(32, 32, 30)
    };
    let clip = clip(&cfg, Show::Moving, 3, 1);
    let mut enc = H264Encoder::with_device(cfg, Box::new(HostDevice::new(1))).unwrap();
    let mut out = enc.push(&clip[0]).unwrap();
    assert!(enc.push(&clip[1][1..]).is_err());
    let mut high = clip[1].clone();
    high[7] = 0x80;
    assert!(matches!(enc.push(&high), Err(Error::Bitstream(_))));
    out.extend(enc.push(&clip[1]).unwrap());
    out.extend(enc.push(&clip[2]).unwrap());
    out.extend(enc.flush().unwrap());
    let shown: Vec<_> = out.iter().map(|a| a.display).collect();
    assert_eq!(shown, [0, 1, 2]);
}
