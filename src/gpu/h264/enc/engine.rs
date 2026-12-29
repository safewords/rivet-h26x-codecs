//! The launches of a few pictures at a time, and the memory they work in.

use std::ptr::{null, null_mut};

use super::h264_dec::{Copy2, DEBLOCK_LINES, DbMb, Mc, Pic, View};
use super::kernels::{
    Best, CODE, Coded, Enc, HAS_EDGE, HAS_LEFT, HAS_TOP, Head, IS_INTRA, Lambda, Launch, Motion,
    Mv, PARTS_ALL, PICTURES, ROUGH, SIDE, SUB_PAD, TILES, TRIALS, TRIED_ALL, Weighed,
};
#[allow(clippy::wildcard_imports, reason = "every kernel is here by its name")]
use super::table::*;
use crate::gpu::device::{Buf, Device, DeviceError, DeviceResult, Kernel, Read, bytes_of};
use crate::gpu::h264::Geometry;
use crate::h264::mb::chroma_qp;
use crate::picture::ChromaFormat;

/// Rounds of [`h264_enc_choose`], four launches each. What a macroblock's
/// free motion is follows from its neighbours' choices, so one round only
/// carries a good vector one macroblock on; sixteen gain 0.3% over eight,
/// and two lose 1%.
const SWEEPS: usize = 8;

/// The size of an encoder's parameter block, with the views behind it that
/// the decoder's kernels go by.
const ENC_BLOCK: usize = size_of::<Enc>() + 2 * size_of::<View>();

/// Where the decoder's parameter blocks start behind those, where the
/// packing's do, and where they end.
const PARAMS: (usize, usize, usize) = {
    let pic = PICTURES * ENC_BLOCK;
    let copy = pic + PICTURES * size_of::<Pic>();
    (pic, copy, copy + PICTURES * size_of::<Copy2>())
};
const _: () = assert!(
    ENC_BLOCK.is_multiple_of(8)
        && size_of::<Pic>().is_multiple_of(8)
        && size_of::<Copy2>().is_multiple_of(8)
);

/// Samples an item of the packing copies.
const PACKED: u32 = 64;

/// Rounds of the intra decision, each by what the last one's coding left.
const ROUNDS: u32 = 1;

/// What the device has done so far for an encoder
/// ([`H264Encoder::device_stats`](crate::encode::h264::H264Encoder::device_stats)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceStats {
    /// Pictures coded.
    pub pictures: u64,
    /// Kernel launches.
    pub launches: u64,
    /// Their work items.
    pub items: u64,
    /// Bytes copied to the device.
    pub uploaded: u64,
    /// Bytes copied back.
    pub downloaded: u64,
    /// Launches that were levels of intra macroblocks.
    pub intra_levels: u64,
    /// Launches that were levels of the loop filter.
    pub filter_levels: u64,
}

/// What does not change from picture to picture.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Setup {
    /// The picture's size.
    pub width: u32,
    /// See `width`.
    pub height: u32,
    /// Chroma sampling.
    pub chroma: ChromaFormat,
    /// Bits per sample.
    pub bit_depth: u32,
    /// The 8x8 transform may be used.
    pub transform_8x8: bool,
    /// The level's bound on vertical vectors, in samples.
    pub max_vmv_r: i32,
    /// Adaptive quantisation: steps per doubling of a macroblock's variance.
    pub adapt: f32,
    /// Some pictures are predicted from others.
    pub inter: bool,
}

/// A source picture on the device, its samples as the caller packed them.
#[derive(Debug)]
pub(crate) struct Source(Buf);

/// A coded picture's memory, for others to predict from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Frame(usize);

/// Its buffers.
#[derive(Debug)]
struct Planes {
    cur: Buf,
    low: Buf,
    half: Buf,
    motion: Buf,
    /// How many still want it.
    users: u32,
    /// The launches that make it have been made.
    made: bool,
}

/// One picture to code.
#[derive(Debug)]
pub(crate) struct Picture {
    /// Its samples.
    pub input: Source,
    /// Its quantiser.
    pub qp: u8,
    /// The references, list 0's then list 1's: none for an I picture. The
    /// picture has a hold on each ([`Engine::hold`]).
    pub refs: Vec<Frame>,
    /// Where it goes, on which it has a hold as well.
    pub frame: Frame,
    /// Later pictures predict from it.
    pub reference: bool,
}

/// The records of a picture on their way back.
#[derive(Debug)]
pub(crate) struct Flying {
    /// The heads, and as much of the payload as there probably is.
    first: Read,
    words: Buf,
    /// Whether it is an I picture.
    intra: bool,
    /// The reconstruction.
    pub recon: Option<Read>,
}

/// Which parameter block a kernel takes.
#[derive(Clone, Copy)]
enum Block {
    Encoder,
    Decoder,
    Copy,
}

/// Macroblock addresses by level, and where each level starts.
#[derive(Debug, Default)]
struct Order {
    list: Vec<u32>,
    starts: Vec<u32>,
}

impl Order {
    /// `level` is 0 for a macroblock that is in none.
    fn new(level: &[u32]) -> Order {
        let top = level.iter().copied().max().unwrap_or(0) as usize;
        let mut starts = vec![0u32; top + 2];
        for &l in level {
            starts[l as usize + 1] += u32::from(l > 0);
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut next = starts.clone();
        let mut list = vec![0; starts[top + 1] as usize];
        for (mb, &l) in level.iter().enumerate() {
            if l > 0 {
                list[next[l as usize] as usize] = mb as u32;
                next[l as usize] += 1;
            }
        }
        starts.remove(0);
        Order { list, starts }
    }

    /// What [`Enc::intra_runs`] has.
    fn runs(&self) -> Vec<u32> {
        let mut runs = vec![self.list.len() as u32];
        runs.extend(&self.starts);
        runs
    }

    /// Every level's first position and length.
    fn levels(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.starts.windows(2).map(|w| (w[0], w[1] - w[0]))
    }
}

/// The device, and the memory of one encoder on it.
pub(crate) struct Engine {
    dev: Box<dyn Device>,
    pub stats: DeviceStats,
    setup: Setup,
    geo: Geometry,
    /// What every picture's parameters start from, but for the memory it
    /// works in.
    base: Enc,
    /// That memory, for as many pictures at a time as there have been.
    lanes: Vec<Enc>,
    /// How many there may be.
    most: usize,
    mbw: u32,
    mbh: u32,
    /// The parameter blocks of the pictures of a round, one kind after the
    /// other, and behind them the round's [`Launch`]es.
    params: Buf,
    /// The launches not made yet.
    planned: Vec<(&'static Kernel, Launch, u32)>,
    /// The bytes of a source picture.
    input_len: usize,
    marks: Buf,
    order: Buf,
    /// Every macroblock on its `x + 2y` diagonal, and where that lies.
    diagonals: Order,
    diagonals_buf: Buf,
    diagonal_runs: Buf,
    /// Where reconstructions are packed, when they are wanted.
    out: Option<Vec<Buf>>,
    frames: Vec<Planes>,
    free: Vec<Frame>,
    free_inputs: Vec<Buf>,
    free_words: Vec<Buf>,
    /// Where the heads end and the words start in a words buffer.
    heads: usize,
    words: usize,
    /// How much payload to expect of a picture with references, and of one
    /// without.
    expected: [usize; 2],
}

/// A buffer's address as a pointer of the kernels'.
fn ptr<T>(b: Buf) -> *mut T {
    b.ptr as *mut T
}

/// The address `n` values into a buffer.
fn at<T>(b: Buf, n: usize) -> *mut T {
    (b.ptr + (n * size_of::<T>()) as u64) as *mut T
}

// SAFETY: the pointers in `base` are addresses in the device's memory, which
// only launches follow; the device itself is `Send`.
unsafe impl Send for Engine {}

impl Engine {
    /// Allocates everything but the pictures. `None` for a size the
    /// commands' fields cannot hold.
    pub fn new(dev: Box<dyn Device>, setup: Setup) -> Option<DeviceResult<Engine>> {
        let (mbw, mbh) = (setup.width.div_ceil(16), setup.height.div_ceil(16));
        let geo = Geometry::new(mbw as usize, mbh as usize, setup.chroma, false)?;
        Some(Self::with_geometry(dev, setup, geo, mbw, mbh))
    }

    fn with_geometry(
        mut dev: Box<dyn Device>,
        setup: Setup,
        geo: Geometry,
        mbw: u32,
        mbh: u32,
    ) -> DeviceResult<Engine> {
        let n = (mbw * mbh) as usize;
        let c444 = setup.chroma == ChromaFormat::Yuv444;
        let mono = setup.chroma == ChromaFormat::Monochrome;
        let (sw, sh) = setup.chroma.subsampling();
        let bytes = if setup.bit_depth > 8 { 2 } else { 1 };
        let seen_w = [
            setup.width,
            setup.width.div_ceil(sw),
            setup.width.div_ceil(sw),
        ];
        let seen_h = [
            setup.height,
            setup.height.div_ceil(sh),
            setup.height.div_ceil(sh),
        ];
        let luma_bytes = setup.width * setup.height * bytes;
        let chroma_bytes = seen_w[1] * seen_h[1] * bytes;
        let input_len = luma_bytes + if mono { 0 } else { 2 * chroma_bytes };
        let (chroma_w, chroma_h) = if mono || c444 { (0, 0) } else { (2, 4 / sh) };
        let luma_planes = if c444 { 3 } else { 1 };
        let mb_coefs = 256 * luma_planes + 2 * 16 * chroma_w * chroma_h;
        let bd = 6 * (setup.bit_depth as i32 - 8);
        let depth = f64::from(1u32 << (setup.bit_depth - 8));
        let mut lambda = [Lambda { satd: 0, ssd: 0.0 }; 52];
        let mut qpc = [0i8; 52];
        for (qp, (l, c)) in lambda.iter_mut().zip(&mut qpc).enumerate() {
            let step = ((qp as f64 - 12.0) / 3.0).exp2();
            l.satd = ((0.85 * step).sqrt() * 16.0 * depth).round() as u32;
            l.ssd = (0.68 * step * depth * depth) as f32;
            *c = chroma_qp(qp as i32, 0, bd) as i8;
        }
        // A macroblock's most words: vectors or modes, then every level
        // with the masks.
        let blocks = (chroma_w * chroma_h) as usize;
        let most = 16 + luma_planes as usize * 17 * 17 + 2 * (blocks + 1 + 17 * blocks);
        let heads = (n * size_of::<Head>()).next_multiple_of(256);
        let words = heads + n * most * 2;

        let mut alloc = |len: usize| dev.alloc(len.max(4));
        let marks = alloc(n * PICTURES)?;
        let order = alloc(order_len(n, mbw, mbh) * PICTURES * 4)?;
        // No level is past the longest chain, from corner to corner.
        let levels = (mbw + 2 * mbh + 4) as usize;
        let params = alloc(PARAMS.2 + (5 * levels + 200) * size_of::<Launch>())?;
        let diagonals_buf = alloc(n * 4)?;
        let diagonal_runs = alloc(levels * 4)?;
        let diagonals = Order::new(
            &(0..mbw * mbh)
                .map(|mb| mb % mbw + 2 * (mb / mbw) + 1)
                .collect::<Vec<_>>(),
        );
        // SAFETY: plain numbers.
        unsafe {
            dev.upload(diagonals_buf, 0, bytes_of(&diagonals.list))?;
            dev.upload(diagonal_runs, 0, bytes_of(&diagonals.runs()))?;
        }

        let base = Enc {
            input: null(),
            src: null_mut(),
            low: null_mut(),
            cur: null_mut(),
            half: null_mut(),
            low_ref: [null(); 2],
            cur_ref: [null(); 2],
            half_ref: [null(); 2],
            hints: null_mut(),
            rows_best: null_mut(),
            around: null_mut(),
            best: null_mut(),
            both: null_mut(),
            guess: null_mut(),
            motion: [null_mut(); 3],
            col: null(),
            coded: null_mut(),
            gain: null_mut(),
            weighed: null_mut(),
            coef: null_mut(),
            mc: null_mut(),
            edges: null_mut(),
            sorted: null_mut(),
            marks: null_mut(),
            intra_order: null_mut(),
            intra_runs: null_mut(),
            tried: null_mut(),
            tiles: null_mut(),
            edge_order: null_mut(),
            heads: null_mut(),
            place: null_mut(),
            rows: null_mut(),
            words: null_mut(),
            mbw,
            mbh,
            planes: if mono { 1 } else { 3 },
            off: geo.off,
            stride: geo.width,
            height: geo.height,
            seen_w,
            seen_h,
            input_off: [0, luma_bytes, luma_bytes + chroma_bytes],
            bytes,
            max: (1 << setup.bit_depth) - 1,
            qp_bd: bd,
            chroma_w,
            chroma_h,
            luma_planes,
            mb_coefs,
            lists: 0,
            narrow: u32::from(setup.bit_depth == 8),
            t8x8: u32::from(setup.transform_8x8),
            // Beyond a picture's own height there is nothing to find.
            mv_y: 4 * setup.max_vmv_r.min(512),
            qp: 0,
            adapt: setup.adapt,
            lambda,
            qpc,
        };
        Ok(Engine {
            dev,
            stats: DeviceStats::default(),
            setup,
            geo,
            base,
            lanes: Vec::new(),
            // Above that they would take more memory than they are worth.
            most: match n {
                0..=9000 => PICTURES,
                9001..=40_000 => 2,
                _ => 1,
            },
            mbw,
            mbh,
            params,
            planned: Vec::new(),
            input_len: input_len as usize,
            marks,
            order,
            diagonals,
            diagonals_buf,
            diagonal_runs,
            out: None,
            frames: Vec::new(),
            free: Vec::new(),
            free_inputs: Vec::new(),
            free_words: Vec::new(),
            heads,
            words,
            expected: [1 << 15, 1 << 17].map(|n| (words - heads).min(n)),
        })
    }

    /// How many pictures [`Engine::encode`] takes at once.
    pub fn at_once(&self) -> usize {
        self.most
    }

    /// Allocates the memory another picture works in.
    fn add_lane(&mut self) -> DeviceResult<()> {
        let k = self.lanes.len();
        let n = (self.mbw * self.mbh) as usize;
        let order = order_len(n, self.mbw, self.mbh);
        let blocks = (self.mbw.div_ceil(2) * self.mbh.div_ceil(2)) as usize;
        let samples = self.geo.samples as usize;
        let mut alloc = |len: usize| self.dev.alloc(len.max(4));
        let e = Enc {
            src: ptr(alloc(samples * 2)?),
            hints: ptr(alloc(n * 6 * size_of::<Mv>())?),
            rows_best: ptr(alloc(blocks * 2 * SIDE as usize * size_of::<Best>())?),
            around: ptr(alloc(n * 2 * PARTS_ALL as usize * 9 * 4)?),
            best: ptr(alloc(n * 18 * size_of::<Best>())?),
            both: ptr(alloc(n * 9 * 4)?),
            guess: ptr(alloc(n * 4)?),
            motion: [
                ptr(alloc(n * size_of::<Motion>())?),
                ptr(alloc(n * size_of::<Motion>())?),
                null_mut(),
            ],
            coded: ptr(alloc(n * size_of::<Coded>())?),
            gain: ptr(alloc(n * 8)?),
            weighed: ptr(alloc(n * size_of::<Weighed>())?),
            coef: ptr(alloc(n * self.base.mb_coefs as usize * 2)?),
            mc: ptr(alloc(n * 4 * size_of::<Mc>())?),
            edges: ptr(alloc(n * size_of::<DbMb>())?),
            sorted: ptr(alloc(n * size_of::<DbMb>())?),
            marks: at(self.marks, k * n),
            tried: ptr(alloc(n * TRIED_ALL as usize * 4)?),
            tiles: ptr(alloc(n * TILES as usize * 512 * 2)?),
            place: ptr(alloc(n * 4)?),
            rows: ptr(alloc((self.mbh as usize + 1) * 4)?),
            // The intra macroblocks and the ones with edges, each by level,
            // and the runs of the first.
            intra_order: at(self.order, k * order),
            edge_order: at(self.order, k * order + n),
            intra_runs: at(self.order, k * order + 2 * n),
            ..self.base
        };
        self.lanes.push(e);
        Ok(())
    }

    /// Plans a launch of `kernel` for `count` pictures: `items` says where
    /// the items of each start and how many there are.
    fn run(
        &mut self,
        kernel: &'static Kernel,
        block: Block,
        count: usize,
        items: impl Fn(usize) -> (u32, u32),
    ) {
        let (at, size) = match block {
            Block::Encoder => (0, ENC_BLOCK),
            Block::Decoder => (PARAMS.0, size_of::<Pic>()),
            Block::Copy => (PARAMS.1, size_of::<Copy2>()),
        };
        let mut l = Launch {
            params: [null(); PICTURES],
            starts: [u32::MAX; PICTURES],
            firsts: [0; PICTURES],
        };
        let mut total = 0;
        for k in 0..count {
            let (first, n) = items(k);
            l.params[k] = ptr::<u8>(self.params).wrapping_add(at + k * size);
            l.starts[k] = total;
            l.firsts[k] = first;
            total += n;
        }
        // (The first picture there is has the items from 0 on.)
        for k in count..PICTURES {
            l.starts[k] = total.max(1);
            l.params[k] = l.params[0];
        }
        if total > 0 {
            self.planned.push((kernel, l, total));
        }
    }

    /// Makes the launches planned.
    fn go(&mut self) -> DeviceResult<()> {
        let planned = std::mem::take(&mut self.planned);
        let blocks: Vec<Launch> = planned.iter().map(|p| p.1).collect();
        // SAFETY: four addresses and eight words, without gaps.
        self.upload(self.params, PARAMS.2, unsafe { bytes_of(&blocks) })?;
        for (i, (kernel, _, count)) in planned.iter().enumerate() {
            self.stats.launches += 1;
            self.stats.items += u64::from(*count);
            let block = Buf {
                ptr: self.params.ptr + (PARAMS.2 + i * size_of::<Launch>()) as u64,
                len: size_of::<Launch>(),
            };
            self.dev.run(kernel, block, 0, *count)?;
        }
        Ok(())
    }

    /// Codes intra macroblocks, or those among them of a colour: as many of
    /// each picture as `items` says, from `first` on.
    fn intra(&mut self, count: usize, first: u32, items: impl Fn(usize) -> u32) {
        let groups = |k: usize| items(k).div_ceil(32) * 32;
        self.run(&h264_enc_trial, Block::Encoder, count, |k| {
            (first, groups(k) * TRIALS)
        });
        self.run(&h264_enc_commit, Block::Encoder, count, |k| {
            (first, groups(k) * 4)
        });
    }

    fn upload(&mut self, to: Buf, offset: usize, data: &[u8]) -> DeviceResult<()> {
        self.stats.uploaded += data.len() as u64;
        self.dev.upload(to, offset, data)
    }

    fn read(&mut self, from: Buf, offset: usize, len: usize) -> DeviceResult<Read> {
        self.stats.downloaded += len as u64;
        let read = self.dev.read(from, offset, len)?;
        // Memory is taken by it.
        if read.len != len {
            return Err(DeviceError(format!(
                "a copy of {} bytes instead of {len}",
                read.len
            )));
        }
        Ok(read)
    }

    /// The largest vertical vector component, in quarter samples.
    pub fn reach(&self) -> i32 {
        self.base.mv_y
    }

    /// Whether to send reconstructions back.
    pub fn keep(&mut self, keep: bool) -> DeviceResult<()> {
        match (keep, &self.out) {
            (true, None) => {
                let out = (0..self.most).map(|_| self.dev.alloc(self.input_len));
                self.out = Some(out.collect::<DeviceResult<_>>()?);
            }
            (false, Some(_)) => {
                for b in self.out.take().into_iter().flatten() {
                    self.dev.free(b);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Sends a source picture ahead of its turn.
    pub fn source(&mut self, picture: &[u8]) -> DeviceResult<Source> {
        let to = match self.free_inputs.pop() {
            Some(b) => b,
            None => self.dev.alloc(self.input_len.max(4))?,
        };
        self.upload(to, 0, picture)?;
        Ok(Source(to))
    }

    /// Waits for a copy.
    pub fn take(&mut self, read: Read) -> DeviceResult<Vec<u8>> {
        let mut out = vec![0; read.len];
        self.dev.take(read, &mut out)?;
        Ok(out)
    }

    /// Memory for a picture, with a hold on it.
    pub fn frame(&mut self) -> DeviceResult<Frame> {
        if let Some(f) = self.free.pop() {
            self.frames[f.0].users = 1;
            self.frames[f.0].made = false;
            return Ok(f);
        }
        let luma = (self.geo.width[0] * self.geo.height[0]) as usize;
        let half = ((self.geo.width[0] + 2 * SUB_PAD as u32)
            * (self.geo.height[0] + 2 * SUB_PAD as u32)) as usize;
        self.frames.push(Planes {
            cur: self.dev.alloc(self.geo.samples as usize * 2)?,
            low: self
                .dev
                .alloc(luma / 4 * 2 + luma / 16 * 2 + luma / 64 * 2)?,
            half: self.dev.alloc(4 * half * 2)?,
            motion: self
                .dev
                .alloc((self.mbw * self.mbh) as usize * size_of::<Motion>())?,
            users: 1,
            made: false,
        });
        Ok(Frame(self.frames.len() - 1))
    }

    /// Keeps a picture's memory from being used again until as many
    /// [`Engine::release`]s.
    pub fn hold(&mut self, f: Frame) {
        self.frames[f.0].users += 1;
    }

    /// Gives up a hold. (The launches of those that had one were made before
    /// any that will write to the memory next.)
    pub fn release(&mut self, f: Frame) {
        self.frames[f.0].users -= 1;
        if self.frames[f.0].users == 0 {
            self.free.push(f);
        }
    }

    /// Whether everything a picture is predicted from has been launched.
    pub fn can(&self, pic: &Picture) -> bool {
        pic.refs.iter().all(|r| self.frames[r.0].made)
    }

    /// Codes up to [`Engine::at_once`] pictures that [`Engine::can`] be:
    /// their records are on their way back when this returns, and others can
    /// predict from them.
    pub fn encode(&mut self, pics: &[Picture]) -> DeviceResult<Vec<Flying>> {
        const E: Block = Block::Encoder;

        let count = pics.len();
        while self.lanes.len() < count {
            self.add_lane()?;
        }
        let n = self.mbw * self.mbh;
        let mut words = Vec::new();
        for _ in 0..count {
            words.push(match self.free_words.pop() {
                Some(b) => b,
                None => self.dev.alloc(self.words)?,
            });
        }
        let block = self.parameters(pics, &words);
        self.upload(self.params, 0, &block)?;

        // Every picture has the same planes.
        let (planes, luma_planes) = (self.base.planes, self.base.luma_planes);
        let chroma = self.base.chroma_w != 0;
        let lists = |k: usize| pics[k].refs.len() as u32;
        // `count` items for each picture predicted from others.
        let inter = |k: usize, count: u32| (0, if lists(k) > 0 { count } else { 0 });

        self.run(&h264_enc_load, E, count, |_| (0, n * planes));
        let adaptive = self.base.adapt > 0.0;
        let mbh = self.mbh;
        if adaptive {
            self.run(&h264_enc_adapt, E, count, |_| (0, n));
            self.run(&h264_enc_adapt, E, count, |_| (n, mbh));
            self.run(&h264_enc_adapt, E, count, |_| (n + mbh, 1));
            self.run(&h264_enc_adapt, E, count, |_| (n + mbh + 1, n));
        }
        if self.setup.inter {
            for l in 0..3 {
                self.run(&h264_enc_halve, E, count, |k| {
                    let used = pics[k].reference || lists(k) > 0;
                    (l * n, if used { n } else { 0 })
                });
            }
        }
        // What has edges to filter, and in which order; what is intra.
        let mut own: Vec<Option<(Order, Order)>> = (0..count).map(|_| None).collect();
        if pics.iter().any(|p| !p.refs.is_empty()) {
            let blocks = self.mbw.div_ceil(2) * self.mbh.div_ceil(2);
            self.run(&h264_enc_coarse, E, count, |k| {
                (0, blocks * lists(k) * SIDE)
            });
            self.run(&h264_enc_coarsest, E, count, |k| (0, blocks * lists(k)));
            // Stages of the two lists alternate in the item numbers. They do
            // not look at each other's.
            for stage in 0..2 {
                for l in 0..2 {
                    self.run(&h264_enc_refine, E, count, |k| {
                        ((2 * l + stage) * n, if l < lists(k) { n } else { 0 })
                    });
                }
            }
            self.run(&h264_enc_full, E, count, |k| (0, n * lists(k)));
            for step in 0..2 {
                self.run(&h264_enc_sub, E, count, |k| {
                    (2 * step * n * PARTS_ALL, n * lists(k) * PARTS_ALL)
                });
                self.run(&h264_enc_sub_best, E, count, |k| {
                    (2 * step * n * 9, n * lists(k) * 9)
                });
            }
            self.run(&h264_enc_bi, E, count, |k| {
                (0, if lists(k) == 2 { n * 9 } else { 0 })
            });
            self.run(&h264_enc_guess, E, count, |k| inter(k, n));
            for pass in 0..2 {
                self.run(&h264_enc_decide, E, count, |k| (pass * n, inter(k, n).1));
            }
            self.run(&h264_enc_price, E, count, |k| inter(k, n));
            let colour = self.mbw.div_ceil(4) * self.mbh;
            for _ in 0..SWEEPS {
                for c in 0..4 {
                    self.run(&h264_enc_choose, E, count, |k| {
                        (c * colour, inter(k, colour).1)
                    });
                }
            }
            self.run(&h264_enc_commands, E, count, |k| inter(k, n));
            self.run(&h264_enc_inter, Block::Decoder, count, |k| {
                inter(k, 4 * n * planes)
            });
            self.run(&h264_enc_luma, E, count, |k| inter(k, n));
            if chroma {
                self.run(&h264_enc_chroma, E, count, |k| inter(k, n));
            }
            self.run(&h264_enc_settle, E, count, |k| inter(k, n));
            let more = if chroma { 2 * n } else { 0 };
            self.run(&h264_enc_add, E, count, |k| {
                inter(k, 4 * n * luma_planes + more)
            });
        }
        self.run(&h264_enc_strengths, E, count, |_| (0, n));
        if pics.iter().any(|p| !p.refs.is_empty()) {
            self.go()?;
            let marks = self.read(self.marks, 0, n as usize * count)?;
            let marks = self.take(marks)?;
            let mut lists = Vec::new();
            for (k, marks) in marks.chunks_exact(n as usize).enumerate() {
                if pics[k].refs.is_empty() {
                    lists.resize((k + 1) * order_len(n as usize, self.mbw, self.mbh), 0);
                    continue;
                }
                check_marks(marks, self.mbw as usize)?;
                let intra = Order::new(&intra_levels(marks, self.mbw as usize));
                let edges = Order::new(&filter_levels(marks, self.mbw as usize));
                let start = lists.len();
                lists.extend(&intra.list);
                lists.resize(start + n as usize, 0);
                lists.extend(&edges.list);
                lists.resize(start + 2 * n as usize, 0);
                lists.extend(intra.runs());
                lists.resize(start + order_len(n as usize, self.mbw, self.mbh), 0);
                own[k] = Some((intra, edges));
            }
            // SAFETY: plain numbers.
            self.upload(self.order, 0, unsafe { bytes_of(&lists) })?;
        }
        let ranges = |o: &Order| o.levels().collect::<Vec<_>>();
        let (intra, edges): (Vec<_>, Vec<_>) = own
            .iter()
            .map(|own| match own {
                Some((i, d)) => (ranges(i), ranges(d)),
                None => (ranges(&self.diagonals), ranges(&self.diagonals)),
            })
            .unzip();
        // How many macroblocks of a picture are intra, and at a level of it.
        let some = |k: usize| intra[k].iter().map(|l| l.1).sum::<u32>();
        let at = |k: usize, level: usize| intra[k].get(level).map_or(0, |l| l.1);
        self.run(&h264_enc_draft, E, count, |k| (0, 20 * some(k)));
        for round in 0..=ROUNDS {
            if round > 0 {
                for colour in 0..4 {
                    self.intra(count, ROUGH + (colour << 28), some);
                }
            }
            self.run(&h264_enc_try4, E, count, |k| (0, 9 * 16 * some(k)));
            if self.base.t8x8 != 0 {
                self.run(&h264_enc_try8, E, count, |k| (0, 9 * 4 * some(k)));
            }
            if chroma {
                self.run(&h264_enc_try_chroma, E, count, |k| (0, 4 * some(k)));
            }
            self.run(&h264_enc_pick, E, count, |k| (0, some(k)));
        }
        let levels = intra.iter().map(Vec::len).max().unwrap_or(0);
        for level in 0..levels {
            self.stats.intra_levels += 1;
            let first = (level as u32) << 16;
            self.intra(count, first, |k| at(k, level));
            if luma_planes == 3 {
                // The other two planes, the way the first was decided to be.
                self.run(&h264_enc_trial, E, count, |k| {
                    (CODE | first, at(k, level).div_ceil(32) * 32 * 6)
                });
            }
        }
        if luma_planes == 3 {
            self.run(&h264_enc_join, E, count, |k| (0, some(k)));
        }
        if adaptive {
            self.run(&h264_enc_carry, E, count, |_| (0, mbh));
            self.run(&h264_enc_carry, E, count, |_| (mbh, 1));
            self.run(&h264_enc_carry, E, count, |_| (mbh + 1, mbh));
        }
        self.run(&h264_enc_measure, E, count, |_| (0, n));
        self.run(&h264_enc_place, E, count, |_| (0, mbh));
        self.run(&h264_enc_place, E, count, |_| (mbh, 1));
        self.run(&h264_enc_write, E, count, |_| (0, n));
        self.go()?;
        // Whatever is copied there next comes after the launch that read it.
        let mut flying = Vec::new();
        for (pic, words) in pics.iter().zip(words) {
            self.free_inputs.push(pic.input.0);
            let intra = pic.refs.is_empty();
            let expected = self.expected[usize::from(intra)];
            flying.push(Flying {
                first: self.read(words, 0, self.heads + expected)?,
                words,
                intra,
                recon: None,
            });
        }
        // Nobody sees the samples of a picture that is not predicted from.
        let shown = self.out.is_some();
        let seen = |k: usize| pics[k].reference || shown;
        self.run(&h264_enc_sort, E, count, |k| {
            let all = edges[k].iter().map(|e| e.1).sum();
            (0, if seen(k) { all } else { 0 })
        });
        let levels = (0..count).filter(|&k| seen(k)).map(|k| edges[k].len());
        for level in 0..levels.max().unwrap_or(0) {
            self.stats.filter_levels += 1;
            let each = planes * DEBLOCK_LINES;
            for kernel in [&h264_enc_deblock_across, &h264_enc_deblock_down] {
                self.run(kernel, Block::Decoder, count, |k| {
                    let run = edges[k].get(level).filter(|_| seen(k));
                    run.map_or((0, 0), |&(first, n)| (first * each, n * each))
                });
            }
        }
        if self.setup.inter {
            let pad = 2 * SUB_PAD as u32;
            let blocks = (self.geo.width[0] + pad) / 8 * ((self.geo.height[0] + pad) / 8);
            self.run(&h264_enc_half_samples, E, count, |k| {
                (0, if pics[k].reference { blocks } else { 0 })
            });
        }
        if shown {
            let items = (0..3)
                .filter(|&k| k < planes as usize)
                .map(|k| self.base.seen_w[k].div_ceil(PACKED) * self.base.seen_h[k])
                .sum();
            self.run(&h264_enc_pack, Block::Copy, count, |_| (0, items));
        }
        self.go()?;
        if let Some(out) = self.out.clone() {
            for (f, b) in flying.iter_mut().zip(out) {
                f.recon = Some(self.read(b, 0, b.len)?);
            }
        }
        for pic in pics {
            self.stats.pictures += 1;
            self.frames[pic.frame.0].made = true;
            for &f in pic.refs.iter().chain([&pic.frame]) {
                self.release(f);
            }
        }
        Ok(flying)
    }

    /// The parameter blocks of these pictures, as [`Engine::params`] has
    /// them.
    fn parameters(&self, pics: &[Picture], words: &[Buf]) -> Vec<u8> {
        let mut all = vec![0u8; PARAMS.2];
        let mut put = |at: usize, bytes: &[u8]| {
            all[at..at + bytes.len()].copy_from_slice(bytes);
        };
        for (k, pic) in pics.iter().enumerate() {
            let lists = pic.refs.len() as u32;
            let frame = &self.frames[pic.frame.0];
            let mut e = Enc {
                input: ptr(pic.input.0),
                low: ptr(frame.low),
                cur: ptr(frame.cur),
                half: ptr(frame.half),
                heads: ptr(words[k]),
                words: at(words[k], self.heads / 2),
                lists,
                qp: i32::from(pic.qp),
                ..self.lanes[k]
            };
            e.motion[2] = ptr(frame.motion);
            // What a bit is worth, by what hangs on the picture; measured,
            // see docs/gpu-h264-encode.md.
            let scale: f64 = match (lists, pic.reference) {
                (0, _) => 0.8,
                (1, _) => 1.3,
                (_, true) => 1.5,
                _ => 1.4,
            };
            for l in &mut e.lambda {
                l.ssd *= scale as f32;
                l.satd = (f64::from(l.satd) * scale.sqrt()).round() as u32;
            }
            let mut views = [View {
                data: null(),
                parity: 2,
                pad: 0,
            }; 2];
            for (l, r) in pic.refs.iter().enumerate() {
                let r = &self.frames[r.0];
                e.low_ref[l] = ptr(r.low);
                e.cur_ref[l] = ptr(r.cur);
                e.half_ref[l] = ptr(r.half);
                e.col = ptr(r.motion);
                views[l].data = ptr(r.cur);
            }
            if lists == 0 {
                e.intra_order = ptr(self.diagonals_buf);
                e.intra_runs = ptr(self.diagonal_runs);
                e.edge_order = ptr(self.diagonals_buf);
            }
            let (sw, sh) = self.setup.chroma.subsampling();
            let start = k * ENC_BLOCK;
            let dec = Pic {
                cur: ptr(frame.cur),
                #[allow(
                    clippy::cast_ptr_alignment,
                    reason = "`Enc` holds addresses, so what comes after it is aligned for them"
                )]
                views: at::<u8>(self.params, start + size_of::<Enc>()) as *const View,
                mc: e.mc,
                weights: null(),
                residual: null(),
                intra: null(),
                coefs: null(),
                deblock: e.sorted,
                ranges: null(),
                edges: null(),
                plane_off: self.geo.off,
                stride: self.geo.width,
                width: self.geo.width,
                height: self.geo.height,
                max: [e.max; 3],
                mb_h: [
                    16,
                    self.geo.height[1] / self.mbh,
                    self.geo.height[2] / self.mbh,
                ],
                parity: 2,
                planes: e.planes,
                sub_x: sw / 2,
                sub_y: sh / 2,
                luma_style: u32::from(e.luma_planes == 3),
                narrow: e.narrow,
            };
            let out = self.out.as_ref().map(|o| o[k]);
            let copy = Copy2 {
                src: ptr(frame.cur),
                out: out.map_or(null_mut(), ptr),
                src_off: e.off,
                stride: e.stride,
                width: e.seen_w,
                rows: std::array::from_fn(|k| {
                    if k < e.planes as usize {
                        e.seen_h[k]
                    } else {
                        0
                    }
                }),
                out_off: e.input_off,
                bytes: e.bytes,
                present: 0,
                chunk: PACKED,
            };
            // SAFETY: none has padding that is read; see `bytes_of`'s use
            // for the decoder's.
            unsafe {
                put(start, bytes_of(std::slice::from_ref(&e)));
                put(start + size_of::<Enc>(), bytes_of(&views));
                put(
                    PARAMS.0 + k * size_of::<Pic>(),
                    bytes_of(std::slice::from_ref(&dec)),
                );
                put(
                    PARAMS.1 + k * size_of::<Copy2>(),
                    bytes_of(std::slice::from_ref(&copy)),
                );
            }
        }
        all
    }

    /// A picture's heads and its payload, waiting for them.
    pub fn records(&mut self, f: Flying) -> DeviceResult<(Vec<Head>, Vec<u16>)> {
        let mut bytes = self.take(f.first)?;
        let heads: Vec<Head> = bytes[..self.heads]
            .as_chunks::<8>()
            .0
            .iter()
            .take((self.mbw * self.mbh) as usize)
            .map(|b| Head {
                bits: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                len: u16::from_le_bytes([b[4], b[5]]),
                qp: i16::from_le_bytes([b[6], b[7]]),
            })
            .collect();
        let len: usize = heads.iter().map(|h| usize::from(h.len) * 2).sum();
        // What the lengths name is copied; what the rest says is looked at by
        // who reads it (`encode::h264_pic::device`).
        if len > self.words - self.heads {
            return Err(DeviceError(format!("a payload of {len} bytes")));
        }
        let end = self.heads + len;
        if end > bytes.len() {
            // Later pictures are in front of this copy by now.
            let rest = self.read(f.words, bytes.len(), end - bytes.len())?;
            let rest = self.take(rest)?;
            bytes.extend(rest);
        }
        // Launches that write to it come after these copies.
        self.free_words.push(f.words);
        // The next will be about as long.
        let most = self.words - self.heads;
        self.expected[usize::from(f.intra)] = (len * 5 / 4 + 4096).next_multiple_of(64).min(most);
        let words = bytes[self.heads..end].as_chunks::<2>().0;
        Ok((
            heads,
            words.iter().map(|&b| u16::from_le_bytes(b)).collect(),
        ))
    }
}

/// The items [`Enc::intra_order`], [`Enc::edge_order`] and
/// [`Enc::intra_runs`] take of a picture of `n` macroblocks, one after the
/// other.
fn order_len(n: usize, mbw: u32, mbh: u32) -> usize {
    2 * n + (mbw + 2 * mbh + 4) as usize
}

/// Refuses marks that `h264_enc_strengths` does not leave. Macroblock
/// addresses and launches are made from them, so nothing that came back
/// wrong may name an edge at the picture's own, and an intra macroblock has
/// all of its others.
fn check_marks(marks: &[u8], mbw: usize) -> DeviceResult<()> {
    for (mb, &m) in marks.iter().enumerate() {
        let (left, top) = (mb % mbw > 0, mb >= mbw);
        let intra = |mb: usize| marks[mb] & IS_INTRA != 0;
        let mut may = HAS_EDGE | IS_INTRA;
        let mut must = 0;
        if m & (HAS_LEFT | HAS_TOP | IS_INTRA) != 0 {
            must |= HAS_EDGE;
        }
        if left {
            may |= HAS_LEFT;
            if intra(mb) || intra(mb - 1) {
                must |= HAS_LEFT;
            }
        }
        if top {
            may |= HAS_TOP;
            if intra(mb) || intra(mb - mbw) {
                must |= HAS_TOP;
            }
        }
        if m & !may != 0 || m & must != must {
            return Err(DeviceError(format!("macroblock {mb} marked {m:#x}")));
        }
    }
    Ok(())
}

/// The levels of the intra macroblocks: each after those it may predict
/// from, to the left, above left, above and above right.
fn intra_levels(marks: &[u8], mbw: usize) -> Vec<u32> {
    let mut level = vec![0; marks.len()];
    for mb in 0..marks.len() {
        if marks[mb] & IS_INTRA == 0 {
            continue;
        }
        let (x, y) = (mb % mbw, mb / mbw);
        let mut l = if x > 0 { level[mb - 1] } else { 0 };
        if y > 0 {
            let up = &level[mb - mbw - usize::from(x > 0)..=mb - mbw + usize::from(x + 1 < mbw)];
            l = up.iter().copied().fold(l, u32::max);
        }
        level[mb] = l + 1;
    }
    level
}

/// The levels of the macroblocks with edges to filter: a left edge changes
/// the neighbour's samples, an upper one the upper one's, which the upper
/// right one's left edge changes as well.
fn filter_levels(marks: &[u8], mbw: usize) -> Vec<u32> {
    let mut level = vec![0; marks.len()];
    for mb in 0..marks.len() {
        if marks[mb] & HAS_EDGE == 0 {
            continue;
        }
        let mut l = 0;
        if marks[mb] & HAS_LEFT != 0 {
            l = level[mb - 1];
        }
        if marks[mb] & HAS_TOP != 0 {
            l = l.max(level[mb - mbw]);
            if mb % mbw + 1 < mbw && marks[mb - mbw + 1] & HAS_LEFT != 0 {
                l = l.max(level[mb - mbw + 1]);
            }
        }
        level[mb] = l + 1;
    }
    level
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::h264::enc::tests::Rng;

    /// Whatever the marks, they are refused, or the launches made of them
    /// have every macroblock marked for them once and none beside, and none
    /// beside or above it in its own level.
    #[test]
    fn marks_name_macroblocks_once() {
        let mut r = Rng(77);
        let mut taken = 0;
        for _ in 0..20_000 {
            let mbw = 1 + r.below(5) as usize;
            let n = mbw * (1 + r.below(5) as usize);
            let rare = r.below(4);
            let intra: Vec<bool> = (0..n).map(|_| r.below(4) < rare).collect();
            // As the kernel makes them, some edges not being there.
            let mut marks: Vec<u8> = (0..n)
                .map(|mb| {
                    let (x, y) = (mb % mbw, mb / mbw);
                    let mut m = 0;
                    if x > 0 && (intra[mb] || intra[mb - 1] || r.below(2) == 0) {
                        m |= HAS_LEFT | HAS_EDGE;
                    }
                    if y > 0 && (intra[mb] || intra[mb - mbw] || r.below(2) == 0) {
                        m |= HAS_TOP | HAS_EDGE;
                    }
                    if intra[mb] {
                        m |= IS_INTRA | HAS_EDGE;
                    }
                    m
                })
                .collect();
            assert!(check_marks(&marks, mbw).is_ok());
            for _ in 0..r.below(4) {
                marks[r.below(n as u64) as usize] =
                    r.next() as u8 & [15, 0xff][r.below(2) as usize];
            }
            if check_marks(&marks, mbw).is_err() {
                continue;
            }
            taken += 1;
            for (level, bit) in [
                (intra_levels(&marks, mbw), IS_INTRA),
                (filter_levels(&marks, mbw), HAS_EDGE),
            ] {
                let order = Order::new(&level);
                let mut listed = order.list.clone();
                listed.sort_unstable();
                let marked: Vec<u32> = (0..n as u32)
                    .filter(|&mb| marks[mb as usize] & bit != 0)
                    .collect();
                assert_eq!(listed, marked);
                let ranges: Vec<_> = order.levels().collect();
                assert_eq!(
                    ranges.iter().map(|l| l.1 as usize).sum::<usize>(),
                    marked.len()
                );
                assert!(
                    ranges
                        .iter()
                        .all(|&(at, n)| (at + n) as usize <= order.list.len())
                );
                for mb in 0..n {
                    if level[mb] == 0 {
                        continue;
                    }
                    let needs = |flag: u8| bit == IS_INTRA || marks[mb] & flag != 0;
                    assert!(mb % mbw == 0 || !needs(HAS_LEFT) || level[mb - 1] < level[mb]);
                    assert!(mb < mbw || !needs(HAS_TOP) || level[mb - mbw] < level[mb]);
                }
            }
        }
        assert!(taken > 5000, "{taken}");
    }
}
