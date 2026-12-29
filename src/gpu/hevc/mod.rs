//! H.265 reconstruction on a [`Device`].
//!
//! The CPU parses (CABAC, motion vector prediction, coefficient scaling);
//! `Recorder`s take down, per substream, what is to be done to the
//! samples. When a picture's last substream has ended its records become
//! one upload and a list of launches (`build`), and the `Engine` hands
//! the pictures to the device in decoding order. `docs/gpu-hevc.md` has the
//! whole story.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use super::device::{Buf, Device, DeviceError, DeviceResult, Kernel, Read, bytes_of};
use crate::hevc::frame::{Frame, Sample};
use crate::hevc::hash::PictureHash;
use crate::hevc::pic::PicInfo;
use crate::hevc::pps::Pps;
use crate::hevc::sps::Sps;
use crate::picture::{ChromaFormat, OutputPool, Picture, Plane};

mod build;
pub mod enc;
pub mod kernels;
mod record;
#[cfg(test)]
mod tests;

pub(crate) use build::Filters;
use build::{Commands, MAX_REFS};
use kernels::{FILL_SAMPLES, HevcFill, HevcPack, HevcPicture, NO_REF, hevc_kernels, pack_items};
pub(crate) use record::{Coefficients, Layout, Recorder};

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
hevc_kernels!(host_kernels, KERNELS);

/// Positions in [`KERNELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelId {
    InterLuma,
    InterChroma,
    Blocks,
    Columns,
    Rows,
    Cross,
    Intra,
    Deblock,
    Sao,
    Fill,
    Pack,
}

/// What a decoder has had its device do, for tests and curiosity
/// ([`HevcDecoder::device_stats`](crate::hevc::HevcDecoder::device_stats)).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct HevcDeviceStats {
    /// Pictures reconstructed.
    pub pictures: u64,
    /// Those of them with lost or broken blocks.
    pub damaged_pictures: u64,
    /// Kernel launches, those that pack pictures for output included.
    pub launches: u64,
    /// The most launches one picture took.
    pub most_launches: u64,
    /// Bytes of commands and coefficients uploaded.
    pub uploaded: u64,
    /// Pictures downloaded.
    pub downloads: u64,
    /// Inter prediction blocks (16x16 luma samples at most).
    pub inter_blocks: u64,
    /// Those predicted from two references.
    pub bi_blocks: u64,
    /// Those with explicit weights.
    pub weighted_blocks: u64,
    /// Residual blocks: DCT, DST, transquant bypass, transform skip, PCM,
    /// and without coefficients of their own.
    pub residual_blocks: [u64; 6],
    /// Residuals rotated by 180 degrees.
    pub rotated_blocks: u64,
    /// Residuals coded as differences (RDPCM).
    pub rdpcm_blocks: u64,
    /// Chroma residuals predicted from luma's.
    pub cross_component_blocks: u64,
    /// Intra blocks by mode, 0 to 34 (empty before the first picture).
    pub intra_blocks: Vec<u64>,
    /// The most intra dependency levels of a picture.
    pub intra_levels: u64,
    /// Deblocked edge segments: luma, chroma.
    pub edges: [u64; 2],
    /// CTB components with a band offset.
    pub sao_band: u64,
    /// CTB components with an edge offset.
    pub sao_edge: u64,
}

impl HevcDeviceStats {
    fn add(&mut self, o: &HevcDeviceStats) {
        self.inter_blocks += o.inter_blocks;
        self.bi_blocks += o.bi_blocks;
        self.weighted_blocks += o.weighted_blocks;
        for (a, b) in self.residual_blocks.iter_mut().zip(o.residual_blocks) {
            *a += b;
        }
        self.rotated_blocks += o.rotated_blocks;
        self.rdpcm_blocks += o.rdpcm_blocks;
        self.cross_component_blocks += o.cross_component_blocks;
        self.intra_blocks.resize(35, 0);
        for (a, b) in self.intra_blocks.iter_mut().zip(&o.intra_blocks) {
            *a += b;
        }
        self.intra_levels = self.intra_levels.max(o.intra_levels);
        for (a, b) in self.edges.iter_mut().zip(o.edges) {
            *a += b;
        }
        self.sao_band += o.sao_band;
        self.sao_edge += o.sao_edge;
    }
}

/// How often a picture on its way back is looked for.
const WAIT: std::time::Duration = std::time::Duration::from_micros(50);

/// A lock that a panic elsewhere has not made useless.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The tools the device path does not have, by name. Everything else the
/// software decoder decodes at 8 to 12 bits it reconstructs.
pub(crate) fn unsupported_sps(sps: &Sps) -> Option<&'static str> {
    if sps.separate_colour_plane {
        Some("separate colour planes on a device")
    } else if sps.wide_pipeline() {
        Some("more than 12 bits or extended precision on a device")
    } else if sps.palette_mode() {
        Some("palette mode on a device")
    } else if sps.width > 65528 || sps.height > 65528 {
        Some("a picture side above 65528 samples on a device")
    } else {
        None
    }
}

/// See [`unsupported_sps`].
pub(crate) fn unsupported_pps(pps: &Pps) -> Option<&'static str> {
    if pps.curr_pic_ref() {
        Some("prediction from the current picture on a device")
    } else if pps.act() {
        Some("the adaptive colour transform on a device")
    } else {
        None
    }
}

// ----------------------------------------------------------------------
// Pictures on the device
// ----------------------------------------------------------------------

/// A picture's samples in device memory. Dropped, the buffer is used again:
/// device calls happen in order, so whatever still reads it reads it first.
struct Surface {
    buf: Buf,
    layout: Layout,
    free: Arc<Mutex<Vec<Buf>>>,
}

impl Drop for Surface {
    fn drop(&mut self) {
        lock(&self.free).push(self.buf);
    }
}

/// Where a frame's samples are, once its picture has been handed to the
/// device.
#[derive(Default)]
struct Slot {
    surface: Mutex<Option<Arc<Surface>>>,
    shown: Mutex<Option<Shown>>,
}

/// A finished picture on its way back, packed as it is handed out. It sets
/// out right behind the launches that make it: whoever wants it then waits
/// for that much and no more, and the device has the next ones to do.
struct Shown {
    /// `None` once it has been taken.
    read: Option<Read>,
    /// What it shows; no data yet.
    picture: Picture,
    crop: (u32, u32, u32, u32),
    len: usize,
    /// Where a copy goes that nobody came for.
    left: Arc<Mutex<Vec<Read>>>,
}

impl Drop for Shown {
    fn drop(&mut self) {
        lock(&self.left).extend(self.read.take());
    }
}

/// A frame's tie to the device: what [`SharedFrame`] holds instead of
/// samples.
///
/// [`SharedFrame`]: crate::hevc::frame::SharedFrame
pub(crate) struct DeviceFrame {
    engine: Arc<Engine>,
    slot: Arc<Slot>,
}

impl DeviceFrame {
    pub fn new(engine: &Arc<Engine>) -> DeviceFrame {
        DeviceFrame {
            engine: engine.clone(),
            slot: Arc::default(),
        }
    }

    /// Whether [`DeviceFrame::read`] has nothing to wait for (or will fail).
    pub fn arrived(&self) -> bool {
        self.engine.arrived(&self.slot).unwrap_or(true)
    }

    /// The finished picture, cropped and packed; and, with a `hash`, the
    /// components that differ from it.
    pub fn read(
        &self,
        crop: (u32, u32, u32, u32),
        poc: i32,
        decode_index: u64,
        pool: &OutputPool,
        hash: Option<PictureHash>,
    ) -> DeviceResult<(Picture, Result<(), String>)> {
        let r = self
            .engine
            .read(&self.slot, crop, poc, decode_index, pool, hash);
        if let Err(e) = &r {
            self.engine.fail(e.clone());
        }
        r
    }
}

/// A picture being decoded for the device.
pub(crate) struct DevicePicture {
    engine: Arc<Engine>,
    /// Its place in the order of submission.
    ticket: u64,
    submitted: AtomicBool,
    slot: Arc<Slot>,
    /// Its cropping window, if it will be handed out.
    show: Option<(u32, u32, u32, u32)>,
    layout: Layout,
    /// The reference table: frame ids and where their samples will be
    /// (`None`: a stand-in for a lost picture).
    refs: Vec<(u64, Option<Arc<Slot>>)>,
    #[allow(clippy::vec_box)] // They come from and go to a slice's state boxed.
    records: Mutex<Vec<Box<Recorder>>>,
}

impl DevicePicture {
    /// `show`: its cropping window, if it is one to hand out. `refs`: the
    /// pictures in its reference picture set, by id.
    pub fn new<'a>(
        engine: &Arc<Engine>,
        frame: &DeviceFrame,
        sps: &Sps,
        show: Option<(u32, u32, u32, u32)>,
        refs: impl Iterator<Item = (u64, Option<&'a DeviceFrame>)>,
    ) -> DevicePicture {
        let mut table: Vec<(u64, Option<Arc<Slot>>)> = Vec::new();
        for (id, f) in refs {
            if table.iter().all(|(i, _)| *i != id) && table.len() < MAX_REFS {
                table.push((id, f.map(|f| f.slot.clone())));
            }
        }
        DevicePicture {
            engine: engine.clone(),
            ticket: engine.tickets.fetch_add(1, Ordering::Relaxed),
            submitted: AtomicBool::new(false),
            slot: frame.slot.clone(),
            show,
            layout: Layout::new(sps),
            refs: table,
            records: Mutex::new(Vec::new()),
        }
    }

    /// A recorder for a substream whose slice has these references (frame
    /// ids per list).
    pub fn recorder(&self, order: (usize, usize), lists: [Vec<u64>; 2]) -> Box<Recorder> {
        let mut r = lock(&self.engine.recorders).pop().unwrap_or_default();
        let refs = lists.map(|l| {
            l.iter()
                .map(|id| {
                    let i = self.refs.iter().position(|(i, _)| i == id);
                    i.map_or(NO_REF, |i| i as u8)
                })
                .collect()
        });
        r.start(order, &self.layout, refs);
        r
    }

    /// A substream's commands, when it has ended.
    pub fn keep(&self, r: Box<Recorder>) {
        lock(&self.records).push(r);
    }

    /// Every substream has ended: puts the picture together and gives it to
    /// the device once the ones before it have been. `errors`: some blocks
    /// may be missing. `done` runs when later pictures may refer to it.
    pub fn submit<S: Sample>(
        &self,
        frame: &Frame<S>,
        info: &PicInfo,
        pps: &Pps,
        filters: Filters,
        errors: bool,
        done: Box<dyn FnOnce() + Send>,
    ) {
        let mut records = std::mem::take(&mut *lock(&self.records));
        let commands = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let pieces = records.iter_mut().map(|r| &mut **r).collect();
            build::build(&self.layout, pieces, frame, info, pps, filters, errors)
        }));
        lock(&self.engine.recorders).append(&mut records);
        if commands.is_err() {
            self.engine
                .fail(DeviceError("a picture's commands do not add up".into()));
        }
        self.hand_over(commands.ok(), done);
    }

    fn hand_over(&self, commands: Option<Commands>, done: Box<dyn FnOnce() + Send>) {
        if self.submitted.swap(true, Ordering::AcqRel) {
            return;
        }
        self.engine.submit(
            self.ticket,
            Job {
                layout: self.layout,
                slot: self.slot.clone(),
                show: self.show,
                refs: self.refs.iter().map(|(_, s)| s.clone()).collect(),
                commands,
                done,
            },
        );
    }
}

impl Drop for DevicePicture {
    /// A picture that never ended must not hold up the ones after it.
    fn drop(&mut self) {
        self.hand_over(None, Box::new(|| ()));
    }
}

// ----------------------------------------------------------------------
// The device's side
// ----------------------------------------------------------------------

/// A picture ready for the device.
struct Job {
    layout: Layout,
    slot: Arc<Slot>,
    show: Option<(u32, u32, u32, u32)>,
    refs: Vec<Option<Arc<Slot>>>,
    commands: Option<Commands>,
    done: Box<dyn FnOnce() + Send>,
}

#[derive(Default)]
struct Queue {
    /// The ticket the device gets next.
    next: u64,
    waiting: BTreeMap<u64, Job>,
    /// Some thread is handing pictures over.
    busy: bool,
}

/// The device and the pictures on their way to it, shared by a decoder's
/// threads.
pub(crate) struct Engine {
    tickets: AtomicU64,
    queue: Mutex<Queue>,
    driver: Mutex<Driver>,
    /// The first thing that failed.
    error: Mutex<Option<DeviceError>>,
    failed: AtomicBool,
    /// Recorders to use again, for their allocations.
    #[allow(clippy::vec_box)]
    recorders: Mutex<Vec<Box<Recorder>>>,
}

struct Driver {
    device: Box<dyn Device>,
    free: Arc<Mutex<Vec<Buf>>>,
    /// The upload buffer. One is enough: the device runs in order, so an
    /// upload waits for the launches that read the one before.
    arena: Buf,
    /// The residuals of the picture being reconstructed.
    residual: Buf,
    /// The packed picture on its way out.
    packed: Buf,
    /// See [`Shown::left`].
    left: Arc<Mutex<Vec<Read>>>,
    /// The parameters of `hevc_fill` and `hevc_pack`.
    params: Buf,
    /// A mid-grey picture that stands in for lost references.
    grey: Option<Arc<Surface>>,
    stats: HevcDeviceStats,
}

impl Engine {
    pub fn new(device: Box<dyn Device>) -> Arc<Engine> {
        Arc::new(Engine {
            tickets: AtomicU64::new(0),
            queue: Mutex::default(),
            driver: Mutex::new(Driver {
                device,
                free: Arc::default(),
                arena: Buf::default(),
                residual: Buf::default(),
                packed: Buf::default(),
                left: Arc::default(),
                params: Buf::default(),
                grey: None,
                stats: HevcDeviceStats::default(),
            }),
            error: Mutex::new(None),
            failed: AtomicBool::new(false),
            recorders: Mutex::default(),
        })
    }

    pub fn stats(&self) -> HevcDeviceStats {
        lock(&self.driver).stats.clone()
    }

    fn fail(&self, e: DeviceError) {
        lock(&self.error).get_or_insert(e);
        self.failed.store(true, Ordering::Release);
    }

    /// What went wrong, if something has: nothing decoded since is right.
    pub fn error(&self) -> Option<DeviceError> {
        if !self.failed.load(Ordering::Acquire) {
            return None;
        }
        lock(&self.error).clone()
    }

    /// Waits for the device to be done with everything handed to it.
    pub fn finish(&self) -> DeviceResult<()> {
        if let Err(e) = lock(&self.driver).device.finish() {
            self.fail(e);
        }
        self.error().map_or(Ok(()), Err)
    }

    /// Hands `job` over in its turn: by this thread, now, unless pictures
    /// before it are missing or another thread is at it already.
    fn submit(&self, ticket: u64, job: Job) {
        let mut q = lock(&self.queue);
        q.waiting.insert(ticket, job);
        if q.busy {
            return;
        }
        q.busy = true;
        loop {
            let next = q.next;
            let Some(job) = q.waiting.remove(&next) else {
                break;
            };
            q.next += 1;
            drop(q);
            let Job {
                layout,
                slot,
                show,
                refs,
                commands,
                done,
            } = job;
            if self.error().is_none() {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut d = lock(&self.driver);
                    let s = d.reconstruct(&layout, &refs, commands)?;
                    let shown = show.map(|crop| d.show(&s, crop)).transpose()?;
                    Ok((s, shown))
                }));
                match r {
                    Ok(Ok((s, shown))) => {
                        *lock(&slot.shown) = shown;
                        *lock(&slot.surface) = Some(s);
                    }
                    Ok(Err(e)) => self.fail(e),
                    Err(_) => self.fail(DeviceError("a device call panicked".into())),
                }
            }
            done();
            q = lock(&self.queue);
        }
        q.busy = false;
    }

    /// Whether the picture in `slot`, which has been handed over, is here.
    fn arrived(&self, slot: &Slot) -> DeviceResult<bool> {
        match lock(&slot.shown).as_ref().and_then(|s| s.read.as_ref()) {
            Some(read) => lock(&self.driver).device.arrived(read),
            None => Ok(true),
        }
    }

    fn read(
        &self,
        slot: &Slot,
        crop: (u32, u32, u32, u32),
        poc: i32,
        decode_index: u64,
        pool: &OutputPool,
        hash: Option<PictureHash>,
    ) -> DeviceResult<(Picture, Result<(), String>)> {
        if let Some(e) = self.error() {
            return Err(e);
        }
        let surface = lock(&slot.surface).clone();
        let surface = surface.ok_or_else(|| DeviceError("the picture never got there".into()))?;
        // Nobody holds the device while it is waited for: the pictures being
        // parsed go to it as they are ready.
        while !self.arrived(slot)? {
            std::thread::sleep(WAIT);
        }
        let mut d = lock(&self.driver);
        let matches = match hash {
            Some(h) => d.verify(&surface, &h)?,
            None => Ok(()),
        };
        let shown = match lock(&slot.shown).take() {
            Some(s) if s.crop == crop => s,
            _ => d.show(&surface, crop)?,
        };
        Ok((d.output(shown, poc, decode_index, pool)?, matches))
    }
}

impl Driver {
    fn run(&mut self, k: KernelId, params: Buf, first: u32, count: u32) -> DeviceResult<()> {
        self.stats.launches += 1;
        self.device.run(&KERNELS[k as usize], params, first, count)
    }

    /// Makes `*b` at least `len` bytes, its contents gone.
    fn grow(device: &mut dyn Device, b: &mut Buf, len: usize) -> DeviceResult<()> {
        if b.len >= len {
            return Ok(());
        }
        if b.len > 0 {
            device.free(std::mem::take(b));
        }
        *b = device.alloc(len + len / 2)?;
        Ok(())
    }

    fn surface(&mut self, layout: &Layout) -> DeviceResult<Arc<Surface>> {
        let bytes = layout.bytes();
        let mut found = None;
        let mut free = lock(&self.free);
        // Those of another size belonged to a stream that has ended.
        for b in free.drain(..).collect::<Vec<_>>() {
            if b.len != bytes {
                self.device.free(b);
            } else if found.is_none() {
                found = Some(b);
            } else {
                free.push(b);
            }
        }
        drop(free);
        let buf = match found {
            Some(b) => b,
            None => self.device.alloc(bytes)?,
        };
        Ok(Arc::new(Surface {
            buf,
            layout: *layout,
            free: self.free.clone(),
        }))
    }

    /// Uploads the parameters of a launch that is not a picture's.
    fn small_params<T: Copy>(&mut self, p: &T) -> DeviceResult<Buf> {
        Self::grow(&mut *self.device, &mut self.params, 256)?;
        // SAFETY: only `HevcFill` and `HevcPack`, which have no padding.
        let bytes = unsafe { bytes_of(std::slice::from_ref(p)) };
        self.device.upload(self.params, 0, bytes)?;
        Ok(self.params)
    }

    /// Fills a surface with mid-grey.
    fn fill_grey(&mut self, s: &Surface) -> DeviceResult<()> {
        let l = &s.layout;
        for c in 0..l.components() as usize {
            let p = HevcFill {
                samples: (s.buf.ptr + 2 * l.start(c) as u64) as *mut u16,
                count: l.plane(c) as u32,
                value: 1 << (l.depth[c] - 1),
            };
            let params = self.small_params(&p)?;
            self.run(KernelId::Fill, params, 0, p.count.div_ceil(FILL_SAMPLES))?;
        }
        Ok(())
    }

    fn grey(&mut self, layout: &Layout) -> DeviceResult<Arc<Surface>> {
        if let Some(g) = &self.grey
            && g.layout == *layout
        {
            return Ok(g.clone());
        }
        let g = self.surface(layout)?;
        self.fill_grey(&g)?;
        self.grey = Some(g.clone());
        Ok(g)
    }

    fn reconstruct(
        &mut self,
        layout: &Layout,
        refs: &[Option<Arc<Slot>>],
        commands: Option<Commands>,
    ) -> DeviceResult<Arc<Surface>> {
        let before = self.stats.launches;
        self.stats.pictures += 1;
        let Some(mut commands) = commands else {
            self.stats.damaged_pictures += 1;
            return self.grey(layout);
        };
        let mut recon = self.surface(layout)?;
        // Held until everything has been launched: a reference let go of in
        // between would be handed out as a new surface.
        let mut held = Vec::with_capacity(refs.len());
        for r in refs {
            let s = r.as_ref().and_then(|s| lock(&s.surface).clone());
            held.push(match s {
                Some(s) if s.layout == *layout => s,
                _ => self.grey(layout)?,
            });
        }
        let output = if commands.sao {
            self.surface(layout)?
        } else {
            recon.clone()
        };
        if commands.damaged {
            self.stats.damaged_pictures += 1;
            self.fill_grey(&recon)?;
        }
        Self::grow(&mut *self.device, &mut self.arena, commands.len())?;
        Self::grow(&mut *self.device, &mut self.residual, layout.bytes())?;
        let addresses: Vec<u64> = held.iter().map(|s| s.buf.ptr).collect();
        let bytes = commands.finish(
            self.arena.ptr,
            recon.buf.ptr,
            output.buf.ptr,
            self.residual.ptr,
            &addresses,
            layout,
        );
        self.stats.uploaded += bytes.len() as u64;
        self.device.upload(self.arena, 0, bytes)?;
        for l in &commands.launches {
            self.run(l.kernel, self.arena, l.first, l.count)?;
        }
        if commands.sao {
            recon = output;
        }
        self.stats.add(&commands.tally);
        let launches = self.stats.launches - before;
        self.stats.most_launches = self.stats.most_launches.max(launches);
        Ok(recon)
    }

    /// Has the device pack a picture as the decoder hands it out (what
    /// [`Frame::to_picture`] makes of the samples of a software one) and
    /// begins to copy it.
    fn show(&mut self, s: &Surface, crop: (u32, u32, u32, u32)) -> DeviceResult<Shown> {
        let unwanted = std::mem::take(&mut *lock(&self.left));
        for r in unwanted {
            let mut data = vec![0; r.len];
            self.device.take(r, &mut data)?;
        }
        let l = &s.layout;
        let (left, right, top, bottom) = crop;
        let width = l.width[0].saturating_sub(left + right).max(1);
        let height = l.height[0].saturating_sub(top + bottom).max(1);
        let bytes = if l.depth[0] > 8 || l.depth[1] > 8 {
            2
        } else {
            1
        };
        let [sx, sy] = l.shift;
        let mut p = HevcPack {
            src: [std::ptr::null(); 3],
            dst: std::ptr::null_mut(),
            stride: l.width,
            width: [0; 3],
            height: [0; 3],
            bytes,
        };
        let mut planes = Vec::with_capacity(3);
        let mut len = 0usize;
        for c in 0..l.components() as usize {
            let (sx, sy) = if c == 0 { (0, 0) } else { (sx, sy) };
            let (w, h) = (width.div_ceil(1 << sx), height.div_ceil(1 << sy));
            let first = (top >> sy) as usize * l.width[c] as usize + (left >> sx) as usize;
            p.src[c] = (s.buf.ptr + 2 * (l.start(c) + first) as u64) as *const u16;
            p.width[c] = w;
            p.height[c] = h;
            planes.push(Plane {
                offset: len,
                width: w,
                height: h,
            });
            len += w as usize * h as usize * bytes as usize;
        }
        Self::grow(&mut *self.device, &mut self.packed, len)?;
        p.dst = self.packed.ptr as *mut u8;
        let params = self.small_params(&p)?;
        self.run(KernelId::Pack, params, 0, pack_items(&p))?;
        let read = self.device.read(self.packed, 0, len)?;
        let picture = Picture {
            width,
            height,
            bit_depth: l.depth[0],
            bit_depth_chroma: l.depth[1],
            chroma: match (l.components(), l.shift) {
                (1, _) => ChromaFormat::Monochrome,
                (_, [1, 1]) => ChromaFormat::Yuv420,
                (_, [1, 0]) => ChromaFormat::Yuv422,
                _ => ChromaFormat::Yuv444,
            },
            data: Vec::new(),
            planes,
            poc: 0,
            decode_index: 0,
            pool: None,
        };
        Ok(Shown {
            read: Some(read),
            picture,
            crop,
            len,
            left: self.left.clone(),
        })
    }

    /// The picture [`Driver::show`] set on its way, once it has come.
    fn output(
        &mut self,
        mut shown: Shown,
        poc: i32,
        decode_index: u64,
        pool: &OutputPool,
    ) -> DeviceResult<Picture> {
        let read = shown.read.take();
        let read = read.ok_or_else(|| DeviceError("a picture was taken twice".into()))?;
        let mut data = pool.take(shown.len);
        self.device.take(read, &mut data)?;
        self.stats.downloads += 1;
        let mut picture = shown.picture.clone();
        picture.data = data;
        picture.poc = poc;
        picture.decode_index = decode_index;
        picture.pool = Some(pool.clone());
        Ok(picture)
    }

    /// Checks a surface against the picture hash the stream carried.
    fn verify(&mut self, s: &Surface, h: &PictureHash) -> DeviceResult<Result<(), String>> {
        let l = &s.layout;
        let mut all = vec![0u8; l.bytes()];
        self.device.download(s.buf, 0, &mut all)?;
        Ok(crate::hevc::hash::verify_planes(
            h,
            l.components() as usize,
            |c| {
                let plane = &all[2 * l.start(c)..2 * (l.start(c) + l.plane(c))];
                let wide = l.depth[c] > 8;
                let samples = plane.as_chunks::<2>().0.iter();
                let samples = samples.map(|s| u16::from_ne_bytes(*s));
                let bytes = if wide {
                    samples.flat_map(|s| s.to_le_bytes()).collect()
                } else {
                    samples.map(|s| s as u8).collect()
                };
                (bytes, l.width[c] as usize, wide)
            },
        ))
    }
}
