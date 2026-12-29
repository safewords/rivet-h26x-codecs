//! The device decoder against the software one, picture by picture: on the
//! streams in `tests/data`, on this crate's encoder's, and on streams of
//! random slice data ([`babble`]), which reach what neither does. Then
//! single kernels against the software's functions.

mod babble;
mod faults;
mod kernels;
mod streams;

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::kernels::*;
use super::record::Recorder;
use crate::gpu::device::HostDevice;
use crate::h264::H264Decoder;
use crate::picture::Picture;

/// What the pictures recorded so far used, by name.
static CENSUS: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// Per picture, at most how many launches it took, and how many of them were
/// intra levels.
static LAUNCHES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Counts `r`'s commands.
pub(super) fn census(r: &Recorder) {
    let mut c = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let mut add = |k: String| *c.entry(k).or_default() += 1;
    add("picture".into());
    let some = |n: usize| usize::from(n > 0);
    let (intra, deblock) = (r.intra.launches().count(), 2 * r.deblock.launches().count());
    let launches = some(r.mc.len()) * r.parts.len()
        + some(r.residual.len()) * r.parts.len()
        + intra
        + deblock
        + r.ranges.launches().count();
    LAUNCHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((launches, intra));
    if r.parts.len() > 1 {
        add("picture in parts".into());
    }
    let depth = if r.narrow { "narrow" } else { "wide" };
    for b in r.residual.iter().chain(&r.intra.sorted) {
        let pred = b.flags >> S_PRED & 7;
        let mode = b.flags >> S_MODE & 15;
        let kind = b.flags & 15;
        if pred != 0 {
            add(format!("intra {pred} mode {mode}"));
            if mode == 2 || (pred > P_16X16 && mode == 0) {
                add(format!("intra {pred} dc avail {}", b.flags >> 15 & 3));
            }
        }
        add(format!("residual {kind} {depth}"));
        if b.flags & WIDE != 0 {
            add(format!("residual {kind} 32 bits"));
        }
    }
    for m in &r.mc {
        for l in 0..2 {
            if m.refs[l] != NO_REF {
                let [x, y] = m.mv[l];
                add(format!("inter {},{}", x & 3, y & 3));
            }
        }
        let lists = m.refs.iter().filter(|&&v| v != NO_REF).count();
        let how = if m.weight == 0 { "default" } else { "weighted" };
        add(format!("inter {lists} lists {how}"));
        add(format!("inter size {:#x}", m.size));
        if r.mbaff {
            add(format!("inter mbaff parity {}", m.flags & 3));
        }
    }
    for d in &r.deblock.sorted {
        for (dir, e) in [("v", &d.v), ("h", &d.h)] {
            for bs in e
                .iter()
                .flat_map(|e| (0..4).map(move |i| e >> (4 * i) & 15))
            {
                add(format!("edge {dir} {bs}"));
            }
        }
    }
    for e in &r.edges {
        for i in 0..4 {
            let bs = e.bs >> (4 * i) & 15;
            add(format!(
                "mbaff edge {} {bs}",
                ["luma", "chroma"][e.chroma as usize]
            ));
        }
    }
}

/// A generator of numbers for tests (xorshift).
pub(super) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// Below `n`.
    pub fn below(&mut self, n: u32) -> u32 {
        ((u64::from(self.next()) * u64::from(n)) >> 32) as u32
    }

    pub fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo + 1) as u32) as i32
    }

    pub fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }
}

/// Every picture of `nals`, and how many of them failed.
fn decode(mut d: H264Decoder, nals: &[Vec<u8>]) -> (Vec<Picture>, u32) {
    let (mut out, mut errors) = (Vec::new(), 0);
    for n in nals {
        match d.push_nal(n) {
            Ok(()) => {}
            Err(crate::Error::Device(e)) => panic!("{e}"),
            Err(_) => errors += 1,
        }
        while let Some(p) = d.try_next_picture() {
            out.push(p);
        }
    }
    d.flush().expect("flush");
    while let Some(p) = d.next_picture() {
        out.push(p);
    }
    (out, errors)
}

/// Decodes `nals` both ways, with several numbers of threads, and compares.
fn check(name: &str, nals: &[Vec<u8>]) -> usize {
    check_planes(name, nals, 3)
}

/// [`check`], of the first `planes` planes.
fn check_planes(name: &str, nals: &[Vec<u8>], planes: usize) -> usize {
    let (want, errors) = decode(H264Decoder::with_threads(1), nals);
    for (threads, items) in [(1, 1), (4, 3)] {
        let d = H264Decoder::with_device(threads, Box::new(HostDevice::new(items)));
        let (got, e) = decode(d, nals);
        if threads == 1 {
            assert_eq!(e, errors, "{name}: errors");
        }
        compare(&format!("{name}, {threads} threads"), &want, &got, planes);
    }
    want.len()
}

fn compare(name: &str, want: &[Picture], got: &[Picture], planes: usize) {
    assert_eq!(want.len(), got.len(), "{name}: pictures");
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        let about = |p: &Picture| {
            (
                (p.width, p.height, p.bit_depth, p.bit_depth_chroma),
                (p.chroma, p.poc, p.decode_index, p.planes.len()),
            )
        };
        assert_eq!(about(a), about(b), "{name}: picture {i}");
        if a.data == b.data {
            continue;
        }
        let bytes = if a.bit_depth > 8 || a.bit_depth_chroma > 8 {
            2
        } else {
            1
        };
        for (p, pl) in a.planes.iter().enumerate().take(planes) {
            let w = pl.width as usize * bytes;
            for y in 0..pl.height as usize {
                let r = pl.offset + y * w..pl.offset + (y + 1) * w;
                if let Some(x) = (0..w).find(|x| a.data[r.start + x] != b.data[r.start + x]) {
                    panic!(
                        "{name}: picture {i} of {} (poc {}, decoded {}) plane {p} at ({}, {y}): {:?} for {:?}",
                        want.len(),
                        a.poc,
                        a.decode_index,
                        x / bytes,
                        &b.data[r.clone()][x..(x + 16).min(w)],
                        &a.data[r][x..(x + 16).min(w)],
                    );
                }
            }
        }
    }
}

/// How often the pictures so far used `k`.
fn used(k: &str) -> u64 {
    CENSUS.lock().unwrap().get(k).copied().unwrap_or(0)
}

/// The commands' bytes are uploaded as they lie: no padding.
#[test]
fn the_commands_have_no_padding() {
    assert_eq!(size_of::<Pic>(), 10 * 8 + 18 * 4 + 6 * 4);
    assert_eq!(size_of::<View>(), 16);
    assert_eq!(size_of::<Mc>(), 20);
    assert_eq!(size_of::<Weight>(), 60);
    assert_eq!(size_of::<Blk>(), 16);
    assert_eq!(size_of::<DbMb>(), 4 + 16 + 9 + 3);
    assert_eq!(size_of::<Range>(), 8);
    assert_eq!(size_of::<Edge>(), 20);
    assert_eq!(size_of::<Copy2>(), 16 + 15 * 4 + 12);
}

/// Prints what the other tests used, run after them on one thread.
#[test]
#[ignore = "a report: --include-ignored --test-threads 1 --nocapture"]
fn zz_census() {
    for (k, n) in CENSUS.lock().unwrap().iter() {
        println!("{n:>9} {k}");
    }
}
