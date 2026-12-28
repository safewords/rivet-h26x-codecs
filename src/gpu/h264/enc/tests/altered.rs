//! A device whose answers are not what its kernels left: marks, heads and
//! payloads altered on their way back. Whatever comes, the encoder gives a
//! stream or an error, and launches nothing outside its buffers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::{CHROMAS, Rng, SHOWS, clip, config};
use crate::encode::h264::H264Encoder;
use crate::encode::{Config, Entropy, RateControl};
use crate::gpu::device::{Buf, Device, DeviceResult, HostDevice, Kernel, Read};
use crate::gpu::h264::enc::kernels::{Launch, PICTURES};
use crate::gpu::h264::kernels::DEBLOCK_LINES;
use crate::{Error, Result};

/// What a copy out of the device holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Holds {
    Marks,
    Heads,
    Payload,
}

/// Behind every buffer, for whatever writes past its end.
const GUARD: usize = 1024;
const PATTERN: u8 = 0xa5;

#[derive(Default)]
struct Seen {
    /// Answers altered.
    altered: u32,
    /// The first thing that must not happen.
    wrong: Option<String>,
}

/// The host, altering what `target` says about one time in `odds`.
struct Altering {
    host: HostDevice,
    macroblocks: usize,
    picture: usize,
    target: Holds,
    odds: u64,
    rng: Rng,
    lens: HashMap<u64, usize>,
    /// Where the copies under way started in their buffers.
    offsets: HashMap<u64, usize>,
    seen: Arc<Mutex<Seen>>,
}

impl Altering {
    fn wrong(&self, what: String) {
        self.seen.lock().unwrap().wrong.get_or_insert(what);
    }

    fn check_guard(&mut self, ptr: u64, len: usize) {
        let mut guard = [0; GUARD];
        let whole = Buf {
            ptr,
            len: len + GUARD,
        };
        self.host.download(whole, len, &mut guard).unwrap();
        if guard != [PATTERN; GUARD] {
            self.wrong(format!("a write past a buffer of {len} bytes"));
        }
    }

    /// Changes something of a copy from `offset` on, if it has what is to be
    /// altered.
    fn alter_copy(&mut self, offset: usize, out: &mut [u8]) {
        let heads = (self.macroblocks * 8).next_multiple_of(256);
        let part = match out.len() {
            l if l == self.picture => return,
            // One for every picture of a round.
            l if offset == 0 && l < heads => (self.target == Holds::Marks).then_some(0..l),
            // A picture's heads, and its payload behind them.
            l if offset == 0 => match self.target {
                Holds::Marks => None,
                Holds::Heads => Some(0..self.macroblocks * 8),
                Holds::Payload => Some(heads..l),
            },
            l => (self.target == Holds::Payload).then_some(0..l),
        };
        if let Some(part) = part {
            self.alter(&mut out[part]);
        }
    }

    /// Changes something of `out`, as likely as not something plausible.
    fn alter(&mut self, out: &mut [u8]) {
        let holds = self.target;
        if out.is_empty() || self.rng.below(self.odds) != 0 {
            return;
        }
        let r = &mut self.rng;
        let unit = if holds == Holds::Marks { 1 } else { 2 };
        let units = (out.len() / unit) as u64;
        let before = out.to_vec();
        let put = |out: &mut [u8], at: u64, v: u16| {
            let at = at as usize * unit;
            out[at..at + unit].copy_from_slice(&v.to_le_bytes()[..unit]);
        };
        match r.below(8) {
            0 => out.iter_mut().for_each(|b| *b = r.next() as u8),
            1 => out.fill([0, 0xff, 1, 15][r.below(4) as usize]),
            2 => {
                for _ in 0..1 + r.below(8) {
                    let v = r.next() as u16 & [0xffff, 15][r.below(2) as usize];
                    let at = r.below(units);
                    put(out, at, v);
                }
            }
            3 => {
                let at = r.below(units);
                let v = [0, 1, 2, 0x7fff, 0x8000, 0x8001, 0xffff][r.below(7) as usize];
                put(out, at, v);
            }
            4 => {
                // As if from elsewhere.
                let by = r.below(units) as usize * unit;
                out.rotate_left(by);
            }
            5 => {
                let from = r.below(units) as usize * unit;
                out[from..].fill(0);
            }
            _ => {
                let at = r.below(out.len() as u64) as usize;
                out[at] ^= 1 << r.below(8);
            }
        }
        self.seen.lock().unwrap().altered += u32::from(before != out);
    }
}

impl Device for Altering {
    fn alloc(&mut self, len: usize) -> DeviceResult<Buf> {
        let b = self.host.alloc(len + GUARD)?;
        self.host.fill(b, len, GUARD, PATTERN)?;
        self.lens.insert(b.ptr, len);
        Ok(Buf { ptr: b.ptr, len })
    }
    fn free(&mut self, buf: Buf) {
        let len = self.lens.remove(&buf.ptr).unwrap();
        self.check_guard(buf.ptr, len);
        self.host.free(Buf {
            ptr: buf.ptr,
            len: len + GUARD,
        });
    }
    fn upload(&mut self, dst: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.host.upload(dst, offset, data)
    }
    fn fill(&mut self, dst: Buf, offset: usize, len: usize, value: u8) -> DeviceResult<()> {
        self.host.fill(dst, offset, len, value)
    }
    fn download(&mut self, src: Buf, offset: usize, out: &mut [u8]) -> DeviceResult<()> {
        self.host.download(src, offset, out)?;
        self.alter_copy(offset, out);
        Ok(())
    }
    fn read(&mut self, src: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        if offset + len > src.len {
            self.wrong(format!("a read of {len} bytes at {offset} of {}", src.len));
        }
        let read = self.host.read(src, offset, len)?;
        self.offsets.insert(read.id, offset);
        Ok(read)
    }
    fn take(&mut self, read: Read, out: &mut [u8]) -> DeviceResult<()> {
        let offset = self.offsets.remove(&read.id).unwrap();
        self.host.take(read, out)?;
        self.alter_copy(offset, out);
        Ok(())
    }
    fn run(&mut self, kernel: &Kernel, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        // The launches whose sizes come from the marks.
        let each = match kernel.name {
            "h264_enc_sort" | "h264_enc_pick" => 1,
            "h264_enc_deblock_across" | "h264_enc_deblock_down" => 3 * u64::from(DEBLOCK_LINES),
            _ => 0,
        };
        // SAFETY: every launch of the encoder's has such a block, which the
        // host device has at its address.
        let l = unsafe { *(params.ptr as *const Launch) };
        for k in 0..PICTURES {
            let end = l.starts.get(k + 1).map_or(count, |&e| e.min(count));
            let end = u64::from(l.firsts[k]) + u64::from(end.saturating_sub(l.starts[k]));
            if each > 0 && end > each * self.macroblocks as u64 {
                self.wrong(format!("{} runs to item {end}", kernel.name));
                return Ok(());
            }
        }
        self.host.run(kernel, params, first, count)
    }
    fn finish(&mut self) -> DeviceResult<()> {
        self.host.finish()
    }
}

impl Drop for Altering {
    fn drop(&mut self) {
        for (ptr, len) in std::mem::take(&mut self.lens) {
            self.check_guard(ptr, len);
        }
    }
}

/// `H264_ENC_SEEDS` and `H264_ENC_FIRST` as for the random configurations.
#[test]
fn altered_answers_are_a_stream_or_an_error() {
    let number = |name: &str| std::env::var(name).ok().and_then(|s| s.parse().ok());
    let first: u64 = number("H264_ENC_FIRST").unwrap_or(1);
    let seeds: u64 = number("H264_ENC_SEEDS").unwrap_or(300);
    // Streams and errors, by what was altered.
    let mut outcomes = [[0u32; 2]; 3];
    for seed in first..first + seeds {
        let mut r = Rng(seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) | 1);
        r.next();
        let bframes = [0, 1, 3][r.below(3) as usize];
        let cfg = Config {
            bit_depth: [8, 8, 10, 14][r.below(4) as usize],
            chroma: CHROMAS[r.below(CHROMAS.len() as u64) as usize],
            gop: [0, 4, 250, 250][r.below(4) as usize],
            bframes,
            pyramid: r.below(2) == 0,
            entropy: [Entropy::Cavlc, Entropy::Cabac][r.below(2) as usize],
            transform_8x8: r.below(2) == 0,
            aq_strength: [0.0, 0.0, 2.0][r.below(3) as usize],
            threads: 1 + r.below(2) as usize,
            ..config(
                16 + r.below(80) as u32,
                16 + r.below(80) as u32,
                r.below(52) as u8,
            )
        };
        let cfg = if r.below(4) == 0 {
            Config {
                rate: RateControl::Bitrate { bps: 100_000 },
                ..cfg
            }
        } else {
            cfg
        };
        let what = r.below(3) as usize;
        let target = [Holds::Marks, Holds::Heads, Holds::Payload][what];
        let clip = clip(
            &cfg,
            SHOWS[r.below(7) as usize],
            1 + r.below(8) as usize,
            seed,
        );
        let seen = Arc::new(Mutex::new(Seen::default()));
        let device = Altering {
            // Two items of a level are on one thread, in case altered marks
            // put neighbours in it.
            host: HostDevice::new(1),
            macroblocks: (cfg.width.div_ceil(16) * cfg.height.div_ceil(16)) as usize,
            picture: clip[0].len(),
            target,
            odds: 1 + r.below(4),
            rng: Rng(r.next() | 1),
            lens: HashMap::new(),
            offsets: HashMap::new(),
            seen: seen.clone(),
        };
        let tag = format!("seed {seed} {target:?} {cfg:?}");
        let run = || -> Result<()> {
            let mut enc = H264Encoder::with_device(cfg, Box::new(device))?;
            enc.keep_reconstructions(seed & 1 == 0)?;
            let mut all = || -> Result<()> {
                for p in &clip {
                    enc.push(p)?;
                }
                enc.flush()?;
                Ok(())
            };
            let r = all();
            if r.is_err() {
                assert!(matches!(enc.flush(), Err(Error::Device(_))));
            }
            r
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .unwrap_or_else(|_| panic!("{tag}: panicked"));
        let seen = seen.lock().unwrap();
        assert!(seen.wrong.is_none(), "{tag}: {:?}", seen.wrong);
        match &result {
            Ok(()) => {}
            // What a writer that panicked leaves.
            Err(Error::Device(e)) if !e.0.contains("writer") => {
                assert!(seen.altered > 0, "{tag}: {e:?} of what was not altered");
            }
            Err(e) => panic!("{tag}: {e:?}"),
        }
        if seen.altered > 0 {
            outcomes[what][usize::from(result.is_err())] += 1;
        }
    }
    println!("streams and errors: marks, heads, payloads {outcomes:?}");
    if seeds >= 300 {
        assert!(outcomes.iter().flatten().all(|&n| n > 0), "{outcomes:?}");
    }
}
