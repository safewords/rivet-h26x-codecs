//! [`H264Encoder`] with its sample work on a
//! [`Device`](crate::gpu::device::Device): picture types, references,
//! quantisers, headers and the entropy coding, around
//! `gpu::h264::enc`'s pictures.
//!
//! Pictures are planned in coding order, and coded in rounds of a few that
//! do not depend on each other: a card is as good as idle with what one
//! picture's chains of intra macroblocks and filtered edges have for it at a
//! time. With three B pictures between references, one of them a reference
//! itself, a round is a P picture, the middle B picture before it and the
//! other two before that. For this [`AHEAD`] pictures are held back. A rate
//! controller cannot plan that far without hearing of a picture's size, and
//! has rounds of one ([`AHEAD_RATED`]).
//!
//! Which pictures make a round, and when the oldest is waited for, depends on
//! their order alone and not on the number of threads or on how fast each
//! part was, so the stream is the same one every time.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use super::{
    Access, BWeighting, BWeights, BitWriter, Coded, Config, Core, Entropy, Error, H264Encoder,
    Inner, Kind, LOG2_MAX_FRAME_NUM, LOG2_MAX_POC_LSB, RateControl, RateController, Result, Sample,
    syn,
};
use crate::encode::h264_pic::{
    IntraTools, PicMotion, WeightCensus,
    device::{DevicePicture, Limits},
};
use crate::encode::rc::Pending;
use crate::encode::{h264_cabac_mb, h264_cavlc_mb, h264_me};
use crate::gpu::device::{Device, DeviceError, DeviceResult, Read};
use crate::gpu::h264::enc::{
    DeviceStats, Engine, Flying, Frame as DeviceFrame, Picture, Setup, Source,
};

/// How many planned pictures there are to choose a round from.
const AHEAD: usize = 8;
/// The same where a rate controller waits to hear of their sizes.
const AHEAD_RATED: usize = 1;
/// How many rounds are on their way or being written at most when another is
/// launched.
const ROUNDS: u64 = 3;
/// The same as for [`AHEAD_RATED`].
const ROUNDS_RATED: u64 = 4;
/// Slices written at a time at most: two rounds'.
const WRITERS: usize = 8;

/// What [`H264Encoder`] has when a device does its sample work.
pub(super) struct DeviceSide {
    engine: Engine,
    /// Source pictures by display index, on the device already.
    held: std::collections::BTreeMap<u64, Source>,
    /// References as of the last picture planned, newest last: order count,
    /// picture, `frame_num`.
    refs: Vec<(i32, DeviceFrame, u32)>,
    /// The pictures planned and not returned, in coding order.
    queue: VecDeque<InFlight>,
    ahead: usize,
    rounds: u64,
    /// The next round's number.
    round: u64,
    writers: Writers,
    /// The first failure: every call after it gives it again.
    failed: Option<DeviceError>,
}

/// A picture between its plan and its access unit.
struct InFlight {
    c: Coded,
    qp: u8,
    /// The parameter sets and messages before the slice.
    prefix: Vec<u8>,
    /// The slice header.
    slice: BitWriter,
    pending: Option<Pending>,
    recon: Option<Read>,
    stage: Stage,
}

/// How far a picture has come.
enum Stage {
    /// It is to be coded.
    Planned(Picture),
    /// The device has it, of this round.
    Flying(Flying, u64),
    /// It is being written, of this round.
    Writing(Receiver<DeviceResult<Written>>, u64),
    /// Between two of the others.
    Moving,
}

/// A slice to write.
struct Job {
    g: syn::Geometry,
    cabac: bool,
    transform_8x8: bool,
    kind: Kind,
    qp: u8,
    slice: BitWriter,
    pic: DevicePicture,
    /// Its macroblocks may have quantisers of their own.
    adaptive: bool,
    /// [`Engine::reach`].
    reach: i32,
}

/// A slice's payload, and its macroblocks for the census.
struct Written {
    nal: Vec<u8>,
    motion: PicMotion,
}

impl Job {
    /// Spells the picture out through the same writers as ever, whose walks
    /// find the decisions made; or says what is wrong with the records.
    fn write(self) -> DeviceResult<Written> {
        let limits = Limits {
            lists: match self.kind {
                Kind::Idr | Kind::I => 0,
                Kind::P => 1,
                Kind::B => 2,
            },
            qp: self.qp,
            adaptive: self.adaptive,
            transform_8x8: self.transform_8x8,
            reach: self.reach,
        };
        self.pic.check(&self.g, &limits).map_err(DeviceError)?;
        let mut tools = IntraTools::<u8>::new(self.transform_8x8, false, self.g.bit_depth);
        tools.decided = Some(self.pic);
        let (g, tools, qp) = (&self.g, &tools, self.qp);
        let mut w = self.slice;
        let mut none = syn_none();
        let motion = match (self.kind, self.cabac) {
            (Kind::Idr | Kind::I, true) => {
                h264_cabac_mb::write_intra_picture_cabac(&mut w, g, tools, qp, &[], &mut none)
            }
            (Kind::Idr | Kind::I, false) => {
                h264_cavlc_mb::write_intra_picture(&mut w, g, tools, qp, &[], &mut none)
            }
            (Kind::P, true) => h264_cabac_mb::write_p_picture_cabac(
                &mut w,
                g,
                tools,
                qp,
                &[],
                &mut none,
                &[],
                &[],
                None,
            ),
            (Kind::P, false) => {
                h264_cavlc_mb::write_p_picture(&mut w, g, tools, qp, &[], &mut none, &[], &[], None)
            }
            (Kind::B, cabac) => {
                // The device's records say which quarters direct prediction
                // finds still, so the co-located picture is not read.
                let col = PicMotion::new(0, 0);
                let col = crate::encode::h264_pic::Colocated::progressive(&col);
                let write = if cabac {
                    h264_cabac_mb::write_b_picture_cabac
                } else {
                    h264_cavlc_mb::write_b_picture
                };
                write(
                    &mut w,
                    g,
                    tools,
                    qp,
                    &[],
                    &mut none,
                    [&[], &[]],
                    h264_me::BMore::none(),
                    &col,
                    BWeights::Default,
                )
            }
        };
        if !self.cabac {
            w.rbsp_trailing_bits();
        }
        Ok(Written {
            nal: w.into_nal(),
            motion,
        })
    }
}

/// No reconstruction: the walks do not make one.
fn syn_none() -> [syn::Recon<u8>; 0] {
    []
}

/// The threads slices are written on; with one, the caller's.
struct Writers {
    jobs: Option<Sender<(Job, Sender<DeviceResult<Written>>)>>,
    threads: Vec<JoinHandle<()>>,
}

impl Writers {
    fn new(threads: usize) -> Writers {
        if threads <= 1 {
            return Writers {
                jobs: None,
                threads: Vec::new(),
            };
        }
        let (jobs, take) = channel::<(Job, Sender<DeviceResult<Written>>)>();
        let take = Arc::new(Mutex::new(take));
        let threads = (0..threads.min(WRITERS))
            .filter_map(|_| {
                let take = Arc::clone(&take);
                std::thread::Builder::new()
                    .name("h264-write".into())
                    .spawn(move || {
                        loop {
                            // A writer that panicked did so without the lock.
                            let job = take.lock().map_or(None, |t| t.recv().ok());
                            let Some((job, done)) = job else { return };
                            // Nobody waits any more if the encoder failed.
                            let _ = done.send(job.write());
                        }
                    })
                    .ok()
            })
            .collect::<Vec<_>>();
        Writers {
            jobs: (!threads.is_empty()).then_some(jobs),
            threads,
        }
    }

    fn write(&self, job: Job) -> Receiver<DeviceResult<Written>> {
        let (done, wait) = channel();
        match &self.jobs {
            Some(jobs) => {
                // Fails only when every writer is gone, which `wait` shows.
                let _ = jobs.send((job, done));
            }
            None => {
                let _ = done.send(job.write());
            }
        }
        wait
    }
}

impl Drop for Writers {
    fn drop(&mut self) {
        self.jobs = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Refuses what the device path does not do, by name.
fn check(cfg: &Config) -> Result<()> {
    let refused = [
        (cfg.interlace.is_some(), "interlaced coding"),
        (cfg.rate == RateControl::Lossless, "lossless coding"),
        (cfg.weighted_pred, "weighted prediction (weighted_pred)"),
        (
            matches!(
                cfg.b_weighting,
                Some(BWeighting::Explicit | BWeighting::Implicit)
            ),
            "B weighting (b_weighting)",
        ),
        (
            cfg.cpb_ms > 0,
            "a coded picture buffer (cpb_ms; it takes coding a picture again)",
        ),
        (
            cfg.tree_lookahead > 0,
            "macroblock quantiser propagation (tree_lookahead)",
        ),
    ];
    for (asked, what) in refused {
        if asked {
            return Err(Error::unsupported(format!(
                "H.264 encode on a device: {what}"
            )));
        }
    }
    Ok(())
}

impl H264Encoder {
    /// An encoder whose sample work runs on `device`: motion search, mode
    /// decision, transforms, reconstruction and the loop filter. The CPU
    /// keeps the picture types, rate control and the entropy coding, on
    /// [`Config::threads`] threads.
    ///
    /// The stream is the same for every number of threads, but not the one
    /// [`H264Encoder::new`] makes of the same configuration: the device
    /// searches and decides by its own methods, and [`Config::preset`],
    /// [`Config::subparts`] and [`Config::legacy_decisions`], which steer
    /// the software's, mean nothing to it. It predicts from the nearest
    /// picture each way whatever [`Config::max_refs`] is. An access unit is
    /// returned a few pictures later than the software's would be.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] names the setting that the device path does
    /// not have; [`Error::Device`] is the device's own failure, here or from
    /// any later call, after which every call fails.
    pub fn with_device(cfg: Config, device: Box<dyn Device>) -> Result<Self> {
        check(&cfg)?;
        let mut enc = Self::new(cfg)?;
        let side = with_core!(&mut enc.inner, e => {
            let threads = match e.cfg.threads {
                0 => std::thread::available_parallelism().map_or(1, usize::from),
                n => n,
            };
            DeviceSide::new(&e.cfg, &e.geom, threads, device)?
        });
        enc.device = Some(Box::new(side));
        Ok(enc)
    }

    /// What the device has done so far; `None` without one.
    pub fn device_stats(&self) -> Option<DeviceStats> {
        self.device.as_ref().map(|d| d.engine.stats)
    }

    /// Has the device code a picture at a time.
    #[cfg(test)]
    pub(crate) fn one_at_a_time(&mut self) {
        if let Some(d) = self.device.as_mut() {
            (d.ahead, d.rounds) = (AHEAD_RATED, ROUNDS_RATED);
        }
    }

    /// Has the device send every reconstruction back, or none.
    pub(super) fn keep_on_device(&mut self, keep: bool) -> Result<()> {
        if let Some(d) = self.device.as_mut() {
            d.engine.keep(keep).map_err(|e| d.fail(e))?;
        }
        Ok(())
    }
}

impl DeviceSide {
    fn new(
        cfg: &Config,
        g: &syn::Geometry,
        threads: usize,
        device: Box<dyn Device>,
    ) -> Result<DeviceSide> {
        let level = crate::encode::level::h264(cfg, g)?;
        let engine = Engine::new(
            device,
            Setup {
                width: cfg.width,
                height: cfg.height,
                chroma: cfg.chroma,
                bit_depth: cfg.bit_depth,
                transform_8x8: cfg.transform_8x8,
                max_vmv_r: crate::encode::level::MotionLimits::h264(level.idc).max_vmv_r,
                // `encode::aq`'s slope.
                adapt: 0.5 * cfg.aq_strength.max(0.0),
                inter: cfg.gop != 0,
            },
        )
        .ok_or_else(|| {
            Error::unsupported(format!(
                "H.264 encode on a device: a {}x{} picture",
                cfg.width, cfg.height
            ))
        })??;
        let rated = matches!(cfg.rate, RateControl::Bitrate { .. });
        Ok(DeviceSide {
            engine,
            held: std::collections::BTreeMap::default(),
            refs: Vec::new(),
            queue: VecDeque::new(),
            ahead: if rated { AHEAD_RATED } else { AHEAD },
            rounds: if rated { ROUNDS_RATED } else { ROUNDS },
            round: 0,
            writers: Writers::new(threads),
            failed: None,
        })
    }

    fn fail(&mut self, e: DeviceError) -> Error {
        self.queue.clear();
        self.failed = Some(e.clone());
        Error::Device(e)
    }

    /// Whatever fails on the device has failed for good.
    fn guard<T>(&mut self, r: Result<T>) -> Result<T> {
        if let Err(Error::Device(e)) = &r {
            let e = e.clone();
            return Err(self.fail(e));
        }
        r
    }

    /// [`H264Encoder::push`].
    pub fn push<S: Sample>(&mut self, core: &mut Core<S>, picture: &[u8]) -> Result<Vec<Access>> {
        if let Some(e) = &self.failed {
            return Err(Error::Device(e.clone()));
        }
        if picture.len() != core.frame_bytes {
            return Err(Error::bitstream(format!(
                "H.264 encode: picture is {} bytes, expected {}",
                picture.len(),
                core.frame_bytes
            )));
        }
        if S::BYTES > 1 {
            // The kernels take the samples as they come.
            let max = (1u32 << core.cfg.bit_depth) - 1;
            let pairs = picture.as_chunks::<2>().0;
            if let Some(v) = pairs
                .iter()
                .map(|p| u16::from_le_bytes(*p))
                .find(|&v| u32::from(v) > max)
            {
                return Err(Error::bitstream(format!(
                    "H.264 encode: source sample {v} exceeds the declared {}-bit depth",
                    core.cfg.bit_depth
                )));
            }
        }
        let display = core.next_display;
        core.next_display += 1;
        let source = match self.engine.source(picture) {
            Ok(s) => s,
            Err(e) => return Err(self.fail(e)),
        };
        self.held.insert(display, source);
        core.offer_forced_idr(display);
        let ready = core.sched.push();
        let out = self.code(core, ready);
        self.guard(out)
    }

    /// [`H264Encoder::flush`].
    pub fn flush<S: Sample>(&mut self, core: &mut Core<S>) -> Result<Vec<Access>> {
        if let Some(e) = &self.failed {
            return Err(Error::Device(e.clone()));
        }
        let ready = core.sched.flush();
        let out = self.code(core, ready).and_then(|mut out| {
            while self.planned() > 0 {
                self.launch(core, &mut out)?;
            }
            while !self.queue.is_empty() {
                out.push(self.finish(core)?);
            }
            Ok(out)
        });
        self.guard(out)
    }

    /// How many pictures are to be coded.
    fn planned(&self) -> usize {
        let planned = |f: &&InFlight| matches!(f.stage, Stage::Planned(_));
        self.queue.iter().filter(planned).count()
    }

    fn code<S: Sample>(&mut self, core: &mut Core<S>, ready: Vec<Coded>) -> Result<Vec<Access>> {
        let mut out = Vec::new();
        for c in ready {
            let src = self.held.remove(&c.display).ok_or_else(|| {
                Error::bitstream("H.264 encode: scheduler released an absent picture")
            })?;
            // Before the next is planned, so that its quantiser knows.
            self.collect(core, &mut out)?;
            self.plan(core, c, src)?;
            while self.planned() >= self.ahead {
                self.launch(core, &mut out)?;
            }
        }
        Ok(out)
    }

    /// Waits for the pictures that are to be done before another round is
    /// launched.
    fn collect<S: Sample>(&mut self, core: &mut Core<S>, out: &mut Vec<Access>) -> Result<()> {
        while let Some(f) = self.queue.front() {
            match f.stage {
                Stage::Flying(_, r) | Stage::Writing(_, r) if r + self.rounds <= self.round => {
                    out.push(self.finish(core)?);
                }
                _ => break,
            }
        }
        Ok(())
    }

    /// Launches the next round.
    fn launch<S: Sample>(&mut self, core: &mut Core<S>, out: &mut Vec<Access>) -> Result<()> {
        self.collect(core, out)?;
        // The first picture planned can always be coded: the ones before it
        // are launched.
        let mut which = Vec::new();
        for (i, f) in self.queue.iter().enumerate() {
            if let Stage::Planned(pic) = &f.stage
                && which.len() < self.engine.at_once()
                && self.engine.can(pic)
            {
                which.push(i);
            }
        }
        let pics = which.iter().filter_map(|&i| {
            match std::mem::replace(&mut self.queue[i].stage, Stage::Moving) {
                Stage::Planned(pic) => Some(pic),
                _ => None,
            }
        });
        let pics: Vec<_> = pics.collect();
        let flying = self.engine.encode(&pics)?;
        drop(pics);
        for (i, mut f) in which.into_iter().zip(flying) {
            self.queue[i].recon = f.recon.take();
            self.queue[i].stage = Stage::Flying(f, self.round);
        }
        self.round += 1;
        // The round before this one is done by now: the device answered in
        // the middle of this one.
        for i in 0..self.queue.len() {
            if matches!(self.queue[i].stage, Stage::Flying(_, r) if r + 1 < self.round) {
                self.write(core, i)?;
            }
        }
        Ok(())
    }

    /// Settles everything about a picture but its macroblocks, and writes its
    /// headers.
    fn plan<S: Sample>(&mut self, core: &mut Core<S>, c: Coded, src: Source) -> Result<()> {
        let idr = c.kind == Kind::Idr;
        if idr {
            // As `Core::commit`: a decoder drops them all here.
            for (_, f, _) in self.refs.drain(..) {
                self.engine.release(f);
            }
            core.frame_num = 0;
        }
        // The nearest picture each way.
        let near = |before: bool| {
            let side = self.refs.iter().enumerate();
            side.filter(|(_, r)| (r.0 < c.poc) == before)
                .min_by_key(|(_, r)| r.0.abs_diff(c.poc))
                .map(|(i, _)| i)
        };
        let lists: Vec<usize> = match c.kind {
            Kind::Idr | Kind::I => Vec::new(),
            Kind::P => near(true).into_iter().collect(),
            Kind::B => near(true).into_iter().chain(near(false)).collect(),
        };
        let wanted = match c.kind {
            Kind::Idr | Kind::I => 0,
            Kind::P => 1,
            Kind::B => 2,
        };
        if lists.len() != wanted {
            return Err(Error::bitstream(
                "H.264 encode: an inter picture without its references",
            ));
        }
        let qp = core.pick_picture_qp(&c);
        let pending = core.rc.as_mut().and_then(RateController::take_pending);
        let refs: Vec<DeviceFrame> = lists.iter().map(|&i| self.refs[i].1).collect();
        for &f in &refs {
            self.engine.hold(f);
        }
        let frame = self.engine.frame()?;
        let (prefix, slice) = self.headers(core, &c, qp, lists.first().copied());
        // The decoder now holds the sets there are.
        core.sent_sets = Some(core.current_sets());
        if idr {
            core.idr_pic_id ^= 1;
        }
        if c.reference {
            self.engine.hold(frame);
            self.refs.push((c.poc, frame, core.frame_num));
            core.frame_num = (core.frame_num + 1) & ((1 << LOG2_MAX_FRAME_NUM) - 1);
            while self.refs.len() > core.cfg.max_refs.max(1) as usize {
                let (_, f, _) = self.refs.remove(0);
                self.engine.release(f);
            }
        }
        self.queue.push_back(InFlight {
            c,
            qp,
            prefix,
            slice,
            pending,
            recon: None,
            stage: Stage::Planned(Picture {
                input: src,
                qp,
                refs,
                frame,
                reference: c.reference,
            }),
        });
        Ok(())
    }

    /// Everything before a picture's macroblocks, as
    /// `Core::code_attempt_weighted` writes it for what is supported here.
    fn headers<S: Sample>(
        &self,
        core: &Core<S>,
        c: &Coded,
        qp: u8,
        l0: Option<usize>,
    ) -> (Vec<u8>, BitWriter) {
        let idr = c.kind == Kind::Idr;
        let mut out = core.param_sets(idr);
        if idr {
            let mastering = core.cfg.mastering_display.as_ref();
            let light = core.cfg.content_light.as_ref();
            for sei in [
                mastering.map(syn::write_mastering_display_sei),
                light.map(syn::write_content_light_level_sei),
            ]
            .into_iter()
            .flatten()
            {
                out.extend_from_slice(&syn::annexb(syn::NAL_SEI, 0, &sei));
            }
        }
        // A P picture's default list starts at the reference decoded last,
        // which under a pyramid is not the nearest earlier one.
        let l0_mod = match (c.kind, l0) {
            (Kind::P, Some(p)) if p + 1 != self.refs.len() => {
                let max = 1u32 << LOG2_MAX_FRAME_NUM;
                Some((core.frame_num + max - self.refs[p].2) % max - 1)
            }
            _ => None,
        };
        let mut w = BitWriter::with_capacity(core.frame_bytes / 8 + 256);
        syn::write_slice_header(
            &syn::SliceHeader {
                kind: c.kind,
                frame_num: core.frame_num,
                idr_pic_id: core.idr_pic_id,
                poc_lsb: (c.poc as u32) & ((1 << LOG2_MAX_POC_LSB) - 1),
                qp,
                log2_max_frame_num: LOG2_MAX_FRAME_NUM,
                log2_max_poc_lsb: LOG2_MAX_POC_LSB,
                reference: c.reference,
                deblock: true,
                cabac: core.cfg.entropy == Entropy::Cabac,
                direct_spatial: c.kind == Kind::B,
                pred_weights: None,
                interlaced: false,
                bottom_field: None,
                delta_poc_bottom: 0,
                l0_mod,
                l0_active: 1,
                l1_active: 1,
            },
            core.pps_qp,
            &mut w,
        );
        (out, w)
    }

    /// Has picture `i` of the queue written, once the device is done with it.
    fn write<S: Sample>(&mut self, core: &Core<S>, i: usize) -> DeviceResult<()> {
        let f = &mut self.queue[i];
        match std::mem::replace(&mut f.stage, Stage::Moving) {
            Stage::Flying(flying, round) => {
                let (heads, words) = self.engine.records(flying)?;
                let job = Job {
                    g: core.geom,
                    cabac: core.cfg.entropy == Entropy::Cabac,
                    transform_8x8: core.cfg.transform_8x8,
                    kind: f.c.kind,
                    qp: f.qp,
                    adaptive: core.cfg.aq_strength > 0.0,
                    reach: self.engine.reach(),
                    slice: std::mem::take(&mut f.slice),
                    pic: DevicePicture { heads, words },
                };
                f.stage = Stage::Writing(self.writers.write(job), round);
            }
            other => f.stage = other,
        }
        Ok(())
    }

    /// Waits for the oldest picture, and accounts for it.
    fn finish<S: Sample>(&mut self, core: &mut Core<S>) -> Result<Access> {
        self.write(core, 0)?;
        let gone = || Error::Device(DeviceError("a slice writer is gone".into()));
        let f = self.queue.pop_front().ok_or_else(gone)?;
        let Stage::Writing(wait, _) = f.stage else {
            return Err(gone());
        };
        let w = wait.recv().map_err(|_| gone())??;
        if let Some(r) = f.recon {
            core.recon.push(self.engine.take(r)?);
        }
        let c = f.c;
        let idr = c.kind == Kind::Idr;
        let mut data = f.prefix;
        data.extend_from_slice(&syn::annexb(
            if idr { syn::NAL_IDR } else { syn::NAL_SLICE },
            if c.reference { 3 } else { 0 },
            &w.nal,
        ));
        core.census
            .add(c.kind, &w.motion.info.mbs, f.qp, WeightCensus::default());
        core.emitted += data.len() as u64 * 8;
        if let (Some(rc), Some(p)) = (core.rc.as_mut(), f.pending) {
            rc.put_pending(p);
            rc.account_stuffed(data.len(), 0);
        }
        Ok(Access {
            data,
            keyframe: idr,
            poc: c.poc,
            encode_index: c.encode,
            display: c.display,
        })
    }
}
