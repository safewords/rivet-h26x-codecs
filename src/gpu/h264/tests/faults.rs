//! Devices that fail and streams that are damaged: nothing hangs or panics.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::Rng;
use crate::Error;
use crate::gpu::device::{Buf, Device, DeviceError, DeviceResult, HostDevice, Kernel, Read};
use crate::h264::H264Decoder;

static STREAM: &[u8] = include_bytes!("../../../../tests/data/tiny_cabac.264");

/// The host, until call `left` runs out; then an error or a panic.
struct Failing {
    host: HostDevice,
    left: Arc<AtomicU32>,
    panics: bool,
}

impl Failing {
    fn call(&self) -> DeviceResult<()> {
        let n = self.left.load(Ordering::Relaxed);
        if n == 0 {
            assert!(!self.panics, "the device panics, as it should here");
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
    fn run(&mut self, k: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.call()?;
        self.host.run(k, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.call()?;
        self.host.finish()
    }
}

/// The pictures that came out, and the first error.
fn run(mut d: H264Decoder, stream: &[u8]) -> (Vec<Vec<u8>>, Option<Error>) {
    let (mut out, mut error) = (Vec::new(), None);
    for n in crate::nal::annexb_nals(stream) {
        if let Err(e) = d.push_nal(n) {
            error.get_or_insert(e);
        }
        while let Some(p) = d.try_next_picture() {
            out.push(p.data.to_vec());
        }
    }
    if let Err(e) = d.flush() {
        error.get_or_insert(e);
    }
    while let Some(p) = d.next_picture() {
        out.push(p.data.to_vec());
    }
    if let Err(e) = d.flush() {
        error.get_or_insert(e);
    }
    (out, error)
}

#[test]
fn a_device_that_fails_is_reported() {
    let (want, _) = run(H264Decoder::with_threads(1), STREAM);
    for panics in [false, true] {
        for threads in [1, 4] {
            for calls in (0..60).chain([100, 200, 400]) {
                let device = Failing {
                    host: HostDevice::new(1),
                    left: Arc::new(AtomicU32::new(calls)),
                    panics,
                };
                let (got, error) = run(H264Decoder::with_device(threads, Box::new(device)), STREAM);
                // What did come out is right, and the rest is accounted for.
                assert!(got.iter().zip(&want).all(|(a, b)| a == b), "{calls}");
                match error {
                    Some(Error::Device(_)) => assert!(got.len() <= want.len()),
                    None => assert_eq!(got.len(), want.len(), "{calls}"),
                    Some(e) => panic!("{calls}: {e}"),
                }
            }
        }
    }
}

#[test]
fn a_decoder_dropped_half_way() {
    for threads in [1, 4] {
        for take in [1, 3, 7] {
            let device = Box::new(HostDevice::new(2));
            let mut d = H264Decoder::with_device(threads, device);
            for n in crate::nal::annexb_nals(STREAM).take(take) {
                d.push_nal(n).unwrap();
            }
        }
    }
}

/// Bits flipped and NALs lost: as many pictures come out as from the
/// software decoder.
#[test]
fn damaged_streams() {
    let mut rng = Rng(99);
    for stream in [
        STREAM,
        &include_bytes!("../../../../tests/data/tiny_cavlc.264")[..],
    ] {
        for _ in 0..150 {
            let mut s = Vec::new();
            for (i, n) in crate::nal::annexb_nals(stream).enumerate() {
                if i > 2 && rng.one_in(12) {
                    continue;
                }
                s.extend([0, 0, 1]);
                let at = s.len();
                s.extend(n);
                for _ in 0..if i > 2 && rng.one_in(3) {
                    1 + rng.below(4)
                } else {
                    0
                } {
                    let i = at + rng.below(n.len() as u32) as usize;
                    s[i] ^= 1 << rng.below(8);
                }
            }
            for threads in [1, 3] {
                let (want, _) = run(H264Decoder::with_threads(threads), &s);
                let d = H264Decoder::with_device(threads, Box::new(HostDevice::new(1)));
                let (got, e) = run(d, &s);
                assert!(!matches!(e, Some(Error::Device(_))), "{e:?}");
                assert_eq!(got.len(), want.len());
            }
        }
    }
}
