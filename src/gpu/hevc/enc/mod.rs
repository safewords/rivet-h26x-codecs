//! H.265 encoding on a [`Device`].
//!
//! The device does whatever touches samples: search, decisions, transforms,
//! reconstruction and the filters (`gpu`, [`kernels`]). The CPU decides
//! what each picture is and how finely it is quantised, and writes the
//! syntax (`syntax`) some pictures behind the device, on several threads
//! if it has them. `docs/gpu-hevc-encode.md` has the whole story.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

use super::kernels as hevc_dec;
use super::record::Layout;
use crate::encode::gop::{Coded, Kind, Scheduler};
use crate::encode::h265::{Census, LOG2_MAX_POC_LSB, parsed_sets, pic_kind, refs_kept, sao_flags};
use crate::encode::h265_syntax::{self as syn, PpsOptions};
use crate::encode::h265_tune::Tune;
use crate::encode::rc::{Pending, RateController};
use crate::encode::{Access, BWeighting, Config, RateControl};
use crate::gpu::device::{Buf, Device, DeviceError, DeviceResult, Kernel};
use crate::hevc::pic::Geometry;
use crate::{ChromaFormat, Error, Result};

mod check;
mod gpu;
pub mod kernels;
mod syntax;
#[cfg(test)]
mod tests;

use gpu::{Gpu, Levelled, Quality, Surface};
use kernels::{HevcEncPicture, hevc_enc_kernels};
use syntax::{Job, Motion};

/// Wraps the kernels as functions of a parameter block's address.
macro_rules! host_kernels {
    ($count:ident; $($name:ident($params:ident)),* $(,)?) => {
        /// Every kernel, in the order of `KernelId`.
        pub static KERNELS: [Kernel; [$(stringify!($name)),*].len()] = [$({
            unsafe fn host(p: *const u8, item: u32) {
                #[allow(clippy::cast_ptr_alignment, reason = "the parameter block is the kernel's own, passed by its address")]
                unsafe { kernels::$name(&*p.cast::<$params>(), item) }
            }
            Kernel { name: stringify!($name), host }
        }),*];
    };
}
hevc_enc_kernels!(host_kernels, KERNELS);

/// Positions in [`KERNELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelId {
    Load,
    Shrink,
    RowsBetween,
    Between,
    CoarseRows,
    Coarse,
    RefineRows,
    Refine,
    Start,
    Window,
    Fraction,
    Choose,
    Both,
    Combine,
    SmoothTiles,
    Smooth,
    SkipTiles,
    Skip,
    InterResidual,
    TryInter,
    Lines,
    ModeTiles,
    Modes,
    IntraResidual,
    Tried,
    Guess,
    TrialForward,
    TrialQuantise,
    Decide,
    Spread,
    ProposeTiles,
    Propose,
    Adopt,
    PredictLuma,
    PredictChroma,
    Residual,
    Forward,
    Quantise,
    Shape,
    Rebuild,
    TaskLines,
    TaskTry,
    TaskForward,
    TaskQuantise,
    TaskRebuild,
    Deblock,
    Sao,
    Tally,
    Measure,
    Count,
    Place,
    Total,
    Pack,
}

/// What an encoder has had its device do
/// ([`H265Encoder::device_stats`](crate::encode::h265::H265Encoder::device_stats)).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct HevcEncoderDeviceStats {
    /// Pictures coded.
    pub pictures: u64,
    /// Kernel launches.
    pub launches: u64,
    /// The most launches one picture took.
    pub most_launches: u64,
    /// Work items of all launches.
    pub items: u64,
    /// Bytes uploaded: pictures, parameters, intra blocks.
    pub uploaded: u64,
    /// Bytes read back: decisions, levels, wanted reconstructions.
    pub read_back: u64,
    /// Coding units: predicted from another picture, from two, intra.
    pub units: [u64; 3],
    /// Units by size: 8, 16, 32.
    pub unit_sizes: [u64; 3],
    /// Intra transform blocks.
    pub intra_blocks: u64,
    /// The most launches the intra blocks of a picture took.
    pub intra_levels: u64,
}

/// A picture others may predict from.
struct Reference {
    poc: i32,
    surface: Arc<Surface>,
    motion: Arc<Motion>,
}

/// A picture the device decides on: what becomes of it after that. It is left
/// at that when a picture's turn is over, so that the caller's next one is
/// uploaded meanwhile and nothing waits for the decisions.
struct Deciding {
    c: Coded,
    begun: gpu::Begun,
    qp: u8,
    sao: bool,
    col: Option<Arc<Motion>>,
    pocs: [Vec<i32>; 2],
    pending: Option<Pending>,
    /// The launches it took so far.
    launches: u64,
}

/// A picture between the device and the caller.
struct Flight {
    c: Coded,
    state: State,
    /// Its place in the rate controller's plans.
    pending: Option<Pending>,
    shown: Option<Vec<u8>>,
}

enum State {
    /// The device is at work on it.
    Device(Levelled, Box<Prepared>),
    Writing(JoinHandle<DeviceResult<Vec<u8>>>),
    Written(Vec<u8>),
    /// Taken out to be moved on.
    Moving,
}

/// What a [`Job`] is made of before the levels are there.
struct Prepared {
    header: syn::SliceHeader,
    nal: u8,
    before: Vec<u8>,
    motion: Arc<Motion>,
    col: Option<Arc<Motion>>,
    pocs: [Vec<i32>; 2],
}

/// The most pictures between a picture's coding and its bytes at a constant
/// quantiser.
const BEHIND: usize = 4;
/// The same under a bitrate, where a picture's size matters to those after
/// it: the controller learns it this many pictures later, whatever the
/// threads.
const BEHIND_RATED: usize = 2;

/// The encoder behind [`H265Encoder::with_device`].
///
/// [`H265Encoder::with_device`]: crate::encode::h265::H265Encoder::with_device
pub(crate) struct DeviceEncoder {
    cfg: Config,
    geom: syn::Geometry,
    geo: Arc<Geometry>,
    options: PpsOptions,
    pps_qp: i32,
    tune: Tune,
    threads: usize,
    pub frame_bytes: usize,
    sched: Scheduler,
    force: bool,
    next_display: u64,
    /// Pictures the device has and codes later, by display order.
    held: BTreeMap<u64, Buf>,
    pub rc: Option<RateController>,
    last_anchor_qp: Option<u8>,
    gpu: Gpu,
    refs: Vec<Reference>,
    /// The picture after those in `flight`.
    deciding: Option<Deciding>,
    flight: VecDeque<Flight>,
    pub keep_shown: bool,
    pub shown: Vec<Vec<u8>>,
    failed: Option<DeviceError>,
    /// Empty: the software encoder's.
    pub census: Census,
}

/// The parts of `cfg` this encoder cannot honour, by name.
fn unsupported(cfg: &Config) -> Option<&'static str> {
    let bitrate = matches!(cfg.rate, RateControl::Bitrate { .. });
    if cfg.chroma != ChromaFormat::Yuv420 {
        Some("chroma: only 4:2:0")
    } else if !(8..=10).contains(&cfg.bit_depth) {
        Some("bit_depth: only 8 to 10")
    } else if matches!(cfg.rate, RateControl::Lossless) {
        Some("rate: lossless")
    } else if cfg.cpb_ms != 0 || cfg.cbr {
        Some("cpb_ms, cbr: a declared buffer (pictures are not coded again)")
    } else if cfg.lookahead > 0 && bitrate {
        Some("lookahead")
    } else if cfg.aq_strength > 0.0 {
        Some("aq_strength")
    } else if cfg.weighted_pred || matches!(cfg.b_weighting, Some(w) if w != BWeighting::Default) {
        Some("weighted_pred, b_weighting")
    } else if cfg.interlace.is_some() {
        Some("interlace")
    } else if cfg.width > 16384 || cfg.height > 16384 {
        Some("width, height: a side above 16384")
    } else if cfg.width < 16 || cfg.height < 16 {
        Some("width, height: a side below 16")
    } else {
        None
    }
}

impl DeviceEncoder {
    pub fn new(cfg: Config, device: Box<dyn Device>) -> Result<Self> {
        cfg.validate()?;
        if let Some(what) = unsupported(&cfg) {
            return Err(Error::unsupported(format!(
                "H.265 encode on a device: {what}"
            )));
        }
        let geom = syn::Geometry::new(&cfg);
        let options = PpsOptions {
            // What the device does under every setting.
            sign_hiding: true,
            ..PpsOptions::default()
        };
        let pps_qp = match cfg.rate {
            RateControl::ConstantQp(q) => i32::from(q.min(51)),
            _ => 26,
        };
        let (sps, pps) = parsed_sets(&cfg, &geom, pps_qp, false, true, None, &options);
        let layout = Layout::new(&sps);
        let chroma = [cfg.width.div_ceil(2), cfg.height.div_ceil(2)];
        let shown = [[cfg.width, cfg.height], chroma, chroma];
        let samples: usize = shown.iter().map(|[w, h]| *w as usize * *h as usize).sum();
        let gpu = Gpu::new(device, layout, shown, geom.log2_ctb, refs_kept(&cfg))?;
        let rc = match cfg.rate {
            RateControl::Bitrate { bps } => Some(RateController::new(
                bps,
                cfg.frame_rate_f64(),
                cfg.width,
                cfg.height,
                cfg.gop,
                cfg.bframes,
            )),
            _ => None,
        };
        Ok(DeviceEncoder {
            geo: Arc::new(Geometry::new(&sps, &pps)),
            options,
            pps_qp,
            tune: Tune::of(&cfg),
            threads: match cfg.threads {
                0 => crate::threading::default_threads(),
                n => n,
            },
            frame_bytes: samples * if cfg.bit_depth > 8 { 2 } else { 1 },
            sched: Scheduler::new(cfg.gop, cfg.bframes).with_pyramid(cfg.pyramid),
            force: false,
            next_display: 0,
            held: BTreeMap::new(),
            rc,
            last_anchor_qp: None,
            gpu,
            refs: Vec::new(),
            deciding: None,
            flight: VecDeque::new(),
            keep_shown: false,
            shown: Vec::new(),
            failed: None,
            census: Census::default(),
            geom,
            cfg,
        })
    }

    pub fn stats(&self) -> HevcEncoderDeviceStats {
        self.gpu.stats.clone()
    }

    /// See [`H265Encoder::rate_report`].
    ///
    /// [`H265Encoder::rate_report`]: crate::encode::h265::H265Encoder::rate_report
    pub fn rate_report(&self) -> Option<(f64, f64)> {
        let RateControl::Bitrate { bps } = self.cfg.rate else {
            return None;
        };
        let rc = self.rc.as_ref()?;
        Some((rc.achieved_bps(self.cfg.frame_rate_f64()), bps.into()))
    }

    /// See [`Scheduler::force_idr`].
    pub fn force_idr(&mut self) {
        self.force = true;
    }

    pub fn push(&mut self, picture: &[u8]) -> Result<Vec<Access>> {
        self.working()?;
        if picture.len() != self.frame_bytes {
            return Err(Error::bitstream(format!(
                "H.265 encode: picture is {} bytes, expected {}",
                picture.len(),
                self.frame_bytes
            )));
        }
        if self.cfg.bit_depth > 8 {
            let max = (1u16 << self.cfg.bit_depth) - 1;
            let samples = picture.as_chunks::<2>().0.iter();
            let most = samples.map(|b| u16::from_le_bytes(*b)).max();
            if let Some(v) = most.filter(|v| *v > max) {
                return Err(Error::bitstream(format!(
                    "H.265 encode: source sample {v} exceeds the declared {}-bit depth",
                    self.cfg.bit_depth
                )));
            }
        }
        if std::mem::take(&mut self.force) {
            self.sched.force_idr();
        }
        // Nothing after an error would be right.
        let held = self.gpu.hold(picture);
        let held = held.inspect_err(|e| self.failed = Some(e.clone()))?;
        self.held.insert(self.next_display, held);
        self.next_display += 1;
        let ready = self.sched.push();
        self.code(ready, false)
    }

    pub fn flush(&mut self) -> Result<Vec<Access>> {
        self.working()?;
        let ready = self.sched.flush();
        self.code(ready, true)
    }

    fn working(&self) -> Result<()> {
        match &self.failed {
            Some(e) => Err(e.clone().into()),
            None => Ok(()),
        }
    }

    fn code(&mut self, ready: Vec<Coded>, all: bool) -> Result<Vec<Access>> {
        let mut out = Vec::new();
        let r = self.code_into(ready, all, &mut out);
        if let Err(Error::Device(e)) = &r {
            // Nothing after this would be right.
            self.failed = Some(e.clone());
            self.deciding = None;
            self.flight.clear();
        }
        r.map(|()| out)
    }

    fn code_into(&mut self, ready: Vec<Coded>, all: bool, out: &mut Vec<Access>) -> Result<()> {
        let behind = if self.rc.is_some() {
            BEHIND_RATED
        } else {
            BEHIND
        };
        for c in ready {
            while self.flight.len() + usize::from(self.deciding.is_some()) >= behind {
                out.push(self.land()?);
            }
            self.code_decided()?;
            self.begin(c)?;
        }
        if all {
            self.code_decided()?;
            while !self.flight.is_empty() {
                out.push(self.land()?);
            }
            self.gpu.device_finish()?;
        }
        Ok(())
    }

    /// Finishes the oldest picture under way.
    fn land(&mut self) -> Result<Access> {
        let state = self.flight.front().map(|f| &f.state);
        if matches!(state, Some(State::Device(..))) {
            self.write_waiting()?;
        }
        let f = self.flight.pop_front().expect("a picture is under way");
        let data = match f.state {
            State::Written(d) => d,
            State::Writing(h) => h.join().map_err(|_| disordered())??,
            State::Device(..) | State::Moving => return Err(disordered().into()),
        };
        if let (Some(rc), Some(p)) = (self.rc.as_mut(), f.pending) {
            rc.put_pending(p);
            rc.account_stuffed(data.len(), 0);
        }
        if let Some(s) = f.shown {
            self.shown.push(s);
        }
        Ok(Access {
            data,
            keyframe: f.c.kind == Kind::Idr,
            poc: f.c.poc,
            encode_index: f.c.encode,
            display: f.c.display,
        })
    }

    /// Fetches the levels of the last picture the device was given, if that
    /// has not been done, and has them written.
    fn write_waiting(&mut self) -> Result<()> {
        let Some(f) = self.flight.back_mut() else {
            return Ok(());
        };
        let (levelled, p) = match std::mem::replace(&mut f.state, State::Moving) {
            State::Device(l, p) => (l, p),
            other => {
                f.state = other;
                return Ok(());
            }
        };
        let mut tail = self.gpu.finish(levelled)?;
        f.shown = tail.shown.take();
        let job = Job {
            geom: self.geom,
            geo: self.geo.clone(),
            header: p.header,
            pps_qp: self.pps_qp,
            nal: p.nal,
            before: p.before,
            motion: p.motion,
            col: p.col,
            pocs: p.pocs,
            poc: f.c.poc,
            tail,
        };
        let busy = self.flight.iter().filter(|f| match &f.state {
            State::Writing(h) => !h.is_finished(),
            _ => false,
        });
        // This thread writes too when the others are enough.
        let state = if busy.count() + 1 < self.threads {
            let spawned = std::thread::Builder::new()
                .name("h265-write".into())
                .spawn(move || syntax::write(job));
            State::Writing(spawned.map_err(|e| DeviceError(format!("no thread: {e}")))?)
        } else {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| syntax::write(job)));
            State::Written(r.map_err(|_| disordered())??)
        };
        if let Some(f) = self.flight.back_mut() {
            f.state = state;
        }
        Ok(())
    }

    fn pick_qp(&mut self, c: &Coded) -> u8 {
        let RateControl::ConstantQp(q) = self.cfg.rate else {
            let Some(rc) = self.rc.as_mut() else {
                return 26;
            };
            let planned = rc.pick_qp(pic_kind(c.kind));
            // As the software encoder: a B picture is not quantised much
            // finer than what it predicts from.
            let qp = match (c.kind, self.last_anchor_qp) {
                (Kind::B, Some(anchor)) if planned + 3 < anchor => anchor - 3,
                _ => planned,
            };
            if qp != planned {
                rc.note_recode(qp);
            }
            return qp;
        };
        (i32::from(q) + self.tune.qp_offset(&self.cfg, c)).clamp(0, 51) as u8
    }

    fn begin(&mut self, c: Coded) -> Result<()> {
        let source = self.held.remove(&c.display).ok_or_else(|| {
            Error::bitstream("H.265 encode: scheduler released an absent picture")
        })?;
        if c.kind == Kind::Idr {
            self.refs.clear();
        }
        let qp = self.pick_qp(&c);
        let pending = self.rc.as_mut().and_then(RateController::take_pending);
        if c.kind != Kind::B {
            self.last_anchor_qp = Some(qp);
        }

        // Nearest first, as a decoder makes the lists.
        let most = |n: usize| n.clamp(1, gpu::MAX_REFS / 2);
        let b_refs = most(self.tune.b_refs);
        let mut lists: [Vec<&Reference>; 2] = Default::default();
        if !c.kind.is_intra() {
            lists[0].extend(self.refs.iter().filter(|r| r.poc < c.poc));
            lists[0].sort_by_key(|r| -r.poc);
            lists[0].truncate(if c.kind == Kind::B {
                b_refs
            } else {
                most(self.cfg.max_refs as usize)
            });
        }
        if c.kind == Kind::B {
            lists[1].extend(self.refs.iter().filter(|r| r.poc > c.poc));
            lists[1].sort_by_key(|r| r.poc);
            lists[1].truncate(b_refs);
        }
        let needed = match c.kind {
            Kind::Idr | Kind::I => 0,
            Kind::P => 1,
            Kind::B => 2,
        };
        if lists.iter().filter(|l| !l.is_empty()).count() != needed {
            return Err(Error::bitstream(
                "H.265 encode: an inter picture without its references",
            ));
        }
        let pocs = [0, 1].map(|l| lists[l].iter().map(|r| r.poc).collect::<Vec<_>>());
        let surfaces = [0, 1].map(|l| {
            lists[l]
                .iter()
                .map(|r| r.surface.clone())
                .collect::<Vec<_>>()
        });
        let col = match c.kind {
            Kind::B => lists[1].first(),
            _ => lists[0].first(),
        };
        let tmvp = syn::tmvp_enabled(&self.cfg);
        let col = col.filter(|_| tmvp).map(|r| r.motion.clone());

        let sao = self.cfg.sao && (c.reference || self.tune.sao_nonref);
        let up = 4f32.powi(self.cfg.bit_depth as i32 - 8);
        let base = 2f32.powf((f32::from(qp) - 12.0) / 3.0) * up;
        let quality = Quality {
            qp: qp.into(),
            lambda: 0.85 * base * self.tune.lambda_of(&c),
            lambda_sao: 0.57 * base,
            sao,
        };
        let launches = self.gpu.stats.launches;
        let begun = self
            .gpu
            .begin(source, [&surfaces[0], &surfaces[1]], quality)?;
        self.deciding = Some(Deciding {
            c,
            begun,
            qp,
            sao,
            col,
            pocs,
            pending,
            launches: self.gpu.stats.launches - launches,
        });
        Ok(())
    }

    /// Codes the picture begun last as was decided.
    fn code_decided(&mut self) -> Result<()> {
        // The one before it, while the device decides.
        self.write_waiting()?;
        let Some(d) = self.deciding.take() else {
            return Ok(());
        };
        let (c, pocs) = (d.c, d.pocs);
        let launches = self.gpu.stats.launches - d.launches;
        let (units, surface, levelled) = self.gpu.code(d.begun, self.keep_shown, c.reference)?;
        let s = &mut self.gpu.stats;
        s.most_launches = s.most_launches.max(s.launches - launches);
        let motion = Arc::new(Motion {
            units,
            size: (self.geom.coded_width, self.geom.coded_height),
            depth: self.cfg.bit_depth,
            poc: c.poc,
            pocs: pocs.clone(),
            frame: OnceLock::new(),
        });
        if c.reference {
            self.refs.push(Reference {
                poc: c.poc,
                surface,
                motion: motion.clone(),
            });
            while self.refs.len() > refs_kept(&self.cfg) {
                let oldest = (0..self.refs.len()).min_by_key(|&i| self.refs[i].poc);
                self.refs.remove(oldest.unwrap_or(0));
            }
        }

        let used = || pocs.iter().flatten();
        let kept = self.refs.iter().map(|r| r.poc);
        let kept = kept.filter(|p| *p != c.poc && used().all(|u| u != p));
        let header = syn::SliceHeader {
            kind: c.kind,
            poc_lsb: (c.poc as u32) & ((1 << LOG2_MAX_POC_LSB) - 1),
            qp: d.qp.into(),
            log2_max_poc_lsb: LOG2_MAX_POC_LSB,
            ref_deltas: used().map(|p| p - c.poc).collect(),
            kept_deltas: kept.map(|p| p - c.poc).collect(),
            sao: sao_flags(self.cfg.sao, 1).map(|_| syn::SaoFlags {
                luma: d.sao,
                chroma: Some(d.sao),
            }),
            pred_weights: None,
            tmvp: syn::tmvp_enabled(&self.cfg).then_some(syn::Tmvp {
                enabled: true,
                col_from_l0: c.kind != Kind::B,
            }),
        };
        let (nal, before) = match c.kind {
            Kind::Idr => (syn::NAL_IDR_N_LP, self.parameter_sets()),
            _ if c.reference => (syn::NAL_TRAIL_R, Vec::new()),
            _ => (syn::NAL_TRAIL_N, Vec::new()),
        };
        let prepared = Prepared {
            header,
            nal,
            before,
            motion,
            col: d.col,
            pocs,
        };
        self.flight.push_back(Flight {
            c,
            state: State::Device(levelled, Box::new(prepared)),
            pending: d.pending,
            shown: None,
        });
        Ok(())
    }

    /// What precedes every IDR picture's slice.
    fn parameter_sets(&self) -> Vec<u8> {
        let (cfg, g) = (&self.cfg, &self.geom);
        let mut out = syn::annexb(syn::NAL_VPS, &syn::write_vps(cfg, g));
        let sps = syn::write_sps(cfg, g, LOG2_MAX_POC_LSB, None);
        out.extend(syn::annexb(syn::NAL_SPS, &sps));
        let pps = syn::write_pps_opts(self.pps_qp, false, true, &self.options);
        out.extend(syn::annexb(syn::NAL_PPS, &pps));
        if let Some(m) = &cfg.mastering_display {
            let sei = syn::write_mastering_display_sei(m);
            out.extend(syn::annexb(syn::NAL_PREFIX_SEI, &sei));
        }
        if let Some(c) = &cfg.content_light {
            let sei = syn::write_content_light_level_sei(c);
            out.extend(syn::annexb(syn::NAL_PREFIX_SEI, &sei));
        }
        out
    }
}

/// The writer panicked. [`check`] is there so that nothing a device gives
/// back can make it; the tests hold it to that.
fn disordered() -> DeviceError {
    DeviceError("a picture's writer gave up".into())
}
