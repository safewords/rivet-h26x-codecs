//! The device's side of the encoder: memory, parameters and launches.

use std::sync::{Arc, Mutex};

use super::check;
#[allow(
    clippy::wildcard_imports,
    reason = "the blocks and flags the kernels share with this side"
)]
use super::kernels::*;
use super::{HevcEncoderDeviceStats, KERNELS, KernelId};
use crate::gpu::device::{Buf, Device, DeviceError, DeviceResult, Read, bytes_of};
use crate::gpu::hevc::build::{Levels, starts};
use crate::gpu::hevc::kernels::{
    CORNER, HevcIntra, HevcPack, HevcPicture, HevcRef, HevcSao, pack_items,
};
use crate::gpu::hevc::record::Layout;
use crate::gpu::hevc::{KERNELS as DECODE_KERNELS, KernelId as DecodeKernel, lock};
use crate::hevc::ctu::chroma_qp;
use crate::hevc::tables_gen::{BETA_TABLE, TC_TABLE};

/// Rows of [`HevcEncPicture::satd`] that other kernels than the search need:
/// 11 modes for 7 transform blocks per 8x8 samples.
const MODE_SLOTS: usize = 11 * 7;
/// The same of `squares`: 7 merge candidates, or 4 for 3 sizes.
const SQUARE_SLOTS: usize = 12;

/// The most reference pictures of a picture, both lists together.
pub(super) const MAX_REFS: usize = 8;

const PARAMS: usize = size_of::<HevcEncPicture>().next_multiple_of(16);
/// What launches differ in, of a picture's: [`HevcEncPicture::log2`] and
/// [`HevcEncPicture::pass`]. The parameters are there once for each, so that
/// between two launches nothing has to be copied.
const STEPS: [(u32, u32); 23] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (0, 8),
    (1, 0),
    (2, 0),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
    (4, 0),
    (4, 1),
    (4, 2),
    (4, 3),
    (5, 0),
    (5, 1),
    (5, 2),
    (5, 3),
];

const REFS: usize = STEPS.len() * PARAMS;
const LOWS: usize = REFS + (MAX_REFS * size_of::<HevcRef>()).next_multiple_of(16);
const PARAM_BYTES: usize = LOWS + MAX_REFS * size_of::<HevcEncLow>();

/// Values whose every bit pattern is one, without padding.
///
/// # Safety
/// Every pattern of bytes is a value.
pub(super) unsafe trait Plain: Copy + Default {}
unsafe impl Plain for u8 {}
unsafe impl Plain for u16 {}
unsafe impl Plain for u32 {}

/// Waits for `read` and gives it as values.
fn take<T: Plain>(device: &mut dyn Device, read: Read) -> DeviceResult<Vec<T>> {
    let mut out = vec![T::default(); read.len.div_ceil(size_of::<T>())];
    // SAFETY: `Plain`, and `out` holds at least `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), read.len) };
    device.take(read, bytes)?;
    Ok(out)
}

/// A picture other pictures may predict from: its samples, its source's
/// shrunk versions, and once something may refer to it, its samples between
/// ([`HevcEncLow::between`]). Dropped, its memory is used again: device calls happen
/// in order, so whatever still reads it reads it first.
pub(super) struct Surface {
    samples: Buf,
    low: Buf,
    between: Buf,
    free: Free,
}

/// The memory of pictures nothing refers to any more.
type Free = Arc<Mutex<Vec<[Buf; 3]>>>;

impl Drop for Surface {
    fn drop(&mut self) {
        lock(&self.free).push([self.samples, self.low, self.between]);
    }
}

/// Where the arrays are in the working memory.
#[derive(Default, Clone)]
struct Places {
    src: usize,
    src8: usize,
    recon: usize,
    halfway: usize,
    coarse: [usize; 3],
    rows: usize,
    satd: usize,
    squares: usize,
    found: [usize; 3],
    motion: [usize; 3],
    skip: [usize; 3],
    inter: [usize; 3],
    lines: [usize; 4],
    modes: [usize; 4],
    trial_residual: [usize; 4],
    trial_work: [usize; 4],
    trial_groups: [usize; 4],
    guess: [usize; 3],
    best: [usize; 3],
    choice: [usize; 3],
    units: usize,
    next: usize,
    cbf: usize,
    levels: [usize; 3],
    work: [usize; 3],
    residual: [usize; 3],
    groups: [usize; 3],
    quarter_levels: usize,
    tasks: usize,
    task_lines: usize,
    task_residual: usize,
    tally: usize,
    task_work: usize,
    task_levels: usize,
    task_groups: usize,
    sao: usize,
    offsets: usize,
    packed: usize,
    shown: usize,
}

/// What a picture is to be coded with.
#[derive(Clone, Copy)]
pub(super) struct Quality {
    /// `SliceQpY`.
    pub qp: i32,
    /// The Lagrangian against squared error.
    pub lambda: f32,
    /// SAO's.
    pub lambda_sao: f32,
    pub sao: bool,
}

/// A picture whose decisions are on their way.
pub(super) struct Begun {
    p: HevcEncPicture,
    units: Read,
    target: Arc<Surface>,
    /// Keeps the references from being written over.
    _refs: Vec<Arc<Surface>>,
    sao: bool,
}

/// A picture whose levels are on their way.
pub(super) struct Levelled {
    /// 0 for an intra picture, 1 for another.
    kind: usize,
    tail: Read,
    /// Where the words' lengths and the words begin in `tail`.
    offsets: usize,
    packed: usize,
    shown: Option<Read>,
}

/// What the CPU needs of a finished picture.
pub(super) struct Tail {
    pub sao: Vec<HevcSao>,
    /// Where each CTB's words begin.
    pub first: Vec<u32>,
    pub words: Vec<u16>,
    pub shown: Option<Vec<u8>>,
}

pub(super) struct Gpu {
    device: Box<dyn Device>,
    layout: Layout,
    /// The caller's picture, per component.
    shown: [[u32; 2]; 3],
    log2_ctb: u32,
    ctbs: [u32; 2],
    params: Buf,
    /// Those of [`Gpu::pack_shown`].
    pack_params: Buf,
    memory: Buf,
    at: Places,
    free: Free,
    /// The memory of pictures already loaded.
    inputs: Vec<Buf>,
    levels: Levels,
    /// The words of the largest intra picture so far, and of the largest
    /// other one.
    pub(super) most_words: [usize; 2],
    pub stats: HevcEncoderDeviceStats,
}

impl Gpu {
    pub fn new(
        mut device: Box<dyn Device>,
        layout: Layout,
        shown: [[u32; 2]; 3],
        log2_ctb: u32,
        refs: usize,
    ) -> DeviceResult<Gpu> {
        let [w, h] = [layout.width[0], layout.height[0]];
        let ctbs = [w, h].map(|n| blocks(n, log2_ctb));
        let ctb_count = (ctbs[0] * ctbs[1]) as usize;
        let cells = (w / 8 * (h / 8)) as usize;
        let refs = refs.min(MAX_REFS);
        let mut end = 0usize;
        let mut room = |bytes: usize| {
            let at = end;
            end = (at + bytes).next_multiple_of(256);
            at
        };
        let bytes = if layout.depth[0] > 8 { 2 } else { 1 };
        let picture: usize = shown.iter().map(|[w, h]| (w * h) as usize * bytes).sum();
        let count = |log2: u32| (blocks(w, log2) * blocks(h, log2)) as usize;
        let sizes = [3, 4, 5].map(count);
        // The coefficients of whole CTBs, over the picture's edge or not.
        let luma = ctb_count << (2 * log2_ctb);
        let chroma = luma >> (layout.shift[0] + layout.shift[1]);
        let coefficients = [luma, chroma, chroma];
        let mut at = Places {
            src: room(layout.bytes()),
            src8: room((w * h) as usize),
            recon: room(layout.bytes()),
            halfway: room(3 * 2 * (w * h) as usize),
            ..Places::default()
        };
        // The first level's cells are the most, with their rows.
        at.rows = room(
            refs * (count(4) * NEAR_ROWS as usize).max(count(6) * COARSE_ROWS as usize)
                * size_of::<HevcEncFound>(),
        );
        let slots = (refs * SLOTS).max(MODE_SLOTS);
        at.satd = room(2 * slots * cells);
        at.squares = room(4 * SQUARE_SLOTS * cells);
        for s in 0..4 {
            let log2 = s as u32 + 2;
            let n = count(log2);
            let samples = n << (2 * log2);
            at.lines[s] = room(2 * n * ((8 << log2) + 8));
            at.modes[s] = room(n * size_of::<HevcEncModes>());
            at.trial_residual[s] = room(2 * samples);
            at.trial_work[s] = room(2 * samples);
            at.trial_groups[s] = room(samples / 16 * size_of::<HevcEncGroup>());
        }
        for k in 0..3 {
            let n = sizes[k];
            let cells = count(coarse_log2(k as u32));
            at.coarse[k] = room(refs * cells * size_of::<HevcEncVector>());
            at.found[k] = room(refs * n * size_of::<HevcEncFound>());
            at.skip[k] = room(n * size_of::<HevcEncSkip>());
            at.motion[k] = room(n * size_of::<HevcEncMotion>());
            at.inter[k] = room(n * 4);
            at.guess[k] = room(n * size_of::<HevcEncGuess>());
            at.best[k] = room(n * 4);
            at.choice[k] = room(n);
            at.levels[k] = room(2 * coefficients[k]);
            at.work[k] = room(2 * coefficients[k]);
            at.residual[k] = room(2 * coefficients[k]);
            at.groups[k] = room(coefficients[k] / 16 * size_of::<HevcEncGroup>());
        }
        at.quarter_levels = room(2 * luma);
        at.units = room(cells * size_of::<HevcEncUnit>());
        at.next = room(cells * size_of::<HevcEncMotion>());
        at.cbf = room(cells * CBF_CELL);
        // At most 4x4 luma blocks everywhere, and their chroma.
        at.tasks = room(cells * 6 * size_of::<HevcEncTask>());
        let samples = TASKS as usize * TASK_SAMPLES;
        at.task_lines = room(2 * TASKS as usize * TASK_LINES);
        at.task_residual = room(2 * samples);
        at.tally = room(4 * 3 * ctb_count * TALLY);
        at.task_work = room(2 * samples);
        at.task_levels = room(2 * samples);
        at.task_groups = room(samples / 16 * size_of::<HevcEncGroup>());
        // These three together, for one read.
        at.sao = room(ctb_count * size_of::<HevcSao>());
        at.offsets = room((ctb_count + ctbs[1] as usize + 1) * 4);
        // Every coefficient, the masks of 16, the words that say which
        // masks there are, and the coding units' heads.
        let all = luma + 2 * chroma;
        at.packed = room(2 * (all + all / 16 * 2 + cells));
        at.shown = room(picture);
        let params = device.alloc(PARAM_BYTES)?;
        let pack_params = device.alloc(size_of::<HevcPack>())?;
        let memory = device.alloc(end)?;
        Ok(Gpu {
            device,
            levels: Levels::new(&layout),
            layout,
            shown,
            log2_ctb,
            ctbs,
            params,
            pack_params,
            inputs: Vec::new(),
            memory,
            at,
            free: Arc::default(),
            most_words: [0; 2],
            stats: HevcEncoderDeviceStats::default(),
        })
    }

    fn sizes(&self) -> std::ops::RangeInclusive<u32> {
        3..=self.log2_ctb
    }

    /// Blocks of `1 << log2` luma samples in the picture.
    fn count(&self, log2: u32) -> u32 {
        blocks(self.layout.width[0], log2) * blocks(self.layout.height[0], log2)
    }

    fn upload(&mut self, dst: Buf, at: usize, bytes: &[u8]) -> DeviceResult<()> {
        self.stats.uploaded += bytes.len() as u64;
        self.device.upload(dst, at, bytes)
    }

    fn read(&mut self, at: usize, len: usize) -> DeviceResult<Read> {
        self.stats.read_back += len as u64;
        self.device.read(self.memory, at, len)
    }

    /// Launches `k` for `count` items, `log2` and `pass` being what they
    /// are to it.
    fn run(
        &mut self,
        k: KernelId,
        (log2, pass): (u32, u32),
        first: u32,
        count: u32,
    ) -> DeviceResult<()> {
        if count == 0 {
            return Ok(());
        }
        let step = STEPS.iter().position(|s| *s == (log2, pass));
        let step = step.expect("`STEPS` has every step");
        let params = Buf {
            ptr: self.params.ptr + (step * PARAMS) as u64,
            len: size_of::<HevcEncPicture>(),
        };
        self.stats.launches += 1;
        self.stats.items += u64::from(count);

        self.device.run(&KERNELS[k as usize], params, first, count)
    }

    fn surface(&mut self) -> DeviceResult<Arc<Surface>> {
        let found = lock(&self.free).pop();
        let [samples, low, between] = if let Some(b) = found {
            b
        } else {
            let low = (1..=3).map(|l| 2 * self.count(l) as usize).sum();
            let luma = (self.layout.width[0] * self.layout.height[0]) as usize;
            [
                self.device.alloc(self.layout.bytes())?,
                self.device.alloc(low)?,
                self.device.alloc(16 * luma)?,
            ]
        };
        Ok(Arc::new(Surface {
            samples,
            low,
            between,
            free: self.free.clone(),
        }))
    }

    fn planes(&self, base: u64) -> [*mut u16; 3] {
        [0, 1, 2].map(|c| (base + 2 * self.layout.start(c) as u64) as *mut u16)
    }

    fn lows(&self, s: &Surface) -> [*mut u16; 3] {
        let half = 2 * u64::from(self.count(1));
        let quarter = 2 * u64::from(self.count(2));
        [0, half, half + quarter].map(|o| (s.low.ptr + o) as *mut u16)
    }

    /// Loads a picture, searches it and decides how to code it. `lists`:
    /// the references of each list.
    /// Gives the device a picture to be coded later.
    pub fn hold(&mut self, picture: &[u8]) -> DeviceResult<Buf> {
        let to = match self.inputs.pop() {
            Some(b) => b,
            None => self.device.alloc(picture.len())?,
        };
        self.upload(to, 0, picture)?;
        Ok(to)
    }

    pub fn begin(
        &mut self,
        picture: Buf,
        lists: [&[Arc<Surface>]; 2],
        q: Quality,
    ) -> DeviceResult<Begun> {
        use KernelId as K;

        self.stats.pictures += 1;
        let l = self.layout;
        let target = self.surface()?;
        let refs: Vec<Arc<Surface>> = lists.iter().flat_map(|l| l.iter().cloned()).collect();
        debug_assert!(refs.len() <= MAX_REFS);
        let at = self.at.clone();
        let base = self.memory.ptr;
        let place = |o: usize| base + o as u64;
        // Without SAO the picture is finished where it is made.
        let recon = if q.sao {
            place(at.recon)
        } else {
            target.samples.ptr
        };
        let depth = l.depth[0] as i32;
        let up = depth - 8;
        let chroma = chroma_qp(1, q.qp);
        let tc = |qp: i32| u32::from(TC_TABLE[qp as usize]) << up;
        let mut p = HevcEncPicture {
            pic: HevcPicture {
                recon: self.planes(recon),
                output: self.planes(target.samples.ptr),
                refs: (self.params.ptr + REFS as u64) as *const HevcRef,
                inter: std::ptr::null(),
                weights: std::ptr::null(),
                blocks: std::ptr::null(),
                order: std::ptr::null(),
                coeffs: std::ptr::null(),
                intra: std::ptr::null(),
                edges: std::ptr::null(),
                sao: place(at.sao) as *const HevcSao,
                exempt: std::ptr::null(),
                residual: [std::ptr::null_mut(); 3],
                width: l.width,
                height: l.height,
                bit_depth: l.depth,
                components: 3,
                chroma_shift_x: l.shift[0],
                chroma_shift_y: l.shift[1],
                log2_ctb: self.log2_ctb,
                ctbs_wide: self.ctbs[0],
            },
            input: picture.ptr as *const u8,
            src: self.planes(place(at.src)),
            src8: place(at.src8) as *mut u8,
            low: self.lows(&target),
            ref_low: (self.params.ptr + LOWS as u64) as *const HevcEncLow,
            between: target.between.ptr as *mut u8,
            halfway: place(at.halfway) as *mut i16,
            coarse: at.coarse.map(|o| place(o) as *mut HevcEncVector),
            rows: place(at.rows) as *mut HevcEncFound,
            satd: place(at.satd) as *mut u16,
            squares: place(at.squares) as *mut u32,
            found: at.found.map(|o| place(o) as *mut HevcEncFound),
            motion: at.motion.map(|o| place(o) as *mut HevcEncMotion),
            skip: at.skip.map(|o| place(o) as *mut HevcEncSkip),
            inter: at.inter.map(|o| place(o) as *mut f32),
            lines: at.lines.map(|o| place(o) as *mut u16),
            modes: at.modes.map(|o| place(o) as *mut HevcEncModes),
            trial_residual: at.trial_residual.map(|o| place(o) as *mut i16),
            trial_work: at.trial_work.map(|o| place(o) as *mut i16),
            trial_groups: at.trial_groups.map(|o| place(o) as *mut HevcEncGroup),
            guess: at.guess.map(|o| place(o) as *mut HevcEncGuess),
            best: at.best.map(|o| place(o) as *mut f32),
            choice: at.choice.map(|o| place(o) as *mut u8),
            units: place(at.units) as *mut HevcEncUnit,
            next: place(at.next) as *mut HevcEncMotion,
            cbf: place(at.cbf) as *mut u8,
            levels: at.levels.map(|o| place(o) as *mut i16),
            work: at.work.map(|o| place(o) as *mut i16),
            residual: at.residual.map(|o| place(o) as *mut i16),
            groups: at.groups.map(|o| place(o) as *mut HevcEncGroup),
            quarter_levels: place(at.quarter_levels) as *mut i16,
            tasks: place(at.tasks) as *const HevcEncTask,
            task_lines: place(at.task_lines) as *mut u16,
            task_residual: place(at.task_residual) as *mut i16,
            tally: place(at.tally) as *mut i32,
            task_work: place(at.task_work) as *mut i16,
            task_levels: place(at.task_levels) as *mut i16,
            task_groups: place(at.task_groups) as *mut HevcEncGroup,
            sao: place(at.sao) as *mut HevcSao,
            offsets: place(at.offsets) as *mut u32,
            packed: place(at.packed) as *mut u16,
            refs: lists.map(|l| l.len() as u32),
            bytes: if depth > 8 { 2 } else { 1 },
            shown_width: self.shown.map(|[w, _]| w),
            shown_height: self.shown.map(|[_, h]| h),
            qp: [q.qp, chroma, chroma].map(|v| (v + 6 * up) as u32),
            beta: u32::from(BETA_TABLE[q.qp as usize]) << up,
            tc: [tc(q.qp), tc(q.qp + 2), tc(chroma + 2)],
            lambda: q.lambda,
            // As much less as chroma's QP is lower (8.6.1).
            lambda_chroma: q.lambda * 2f32.powf((chroma - q.qp) as f32 / 3.0),
            lambda_satd: q.lambda.sqrt() / (1 << up) as f32,
            lambda_sao: q.lambda_sao,
            log2: 0,
            pass: 0,
        };
        #[allow(
            clippy::large_stack_arrays,
            reason = "filled once per picture, and copied at once"
        )]
        let mut steps = [0u8; REFS];
        for (to, step) in steps.as_chunks_mut::<PARAMS>().0.iter_mut().zip(STEPS) {
            (p.log2, p.pass) = step;
            // SAFETY: the struct has no padding (`tests` counts).
            let bytes = unsafe { bytes_of(std::slice::from_ref(&p)) };
            to[..bytes.len()].copy_from_slice(bytes);
        }
        self.upload(self.params, 0, &steps)?;
        let table: Vec<HevcRef> = refs
            .iter()
            .map(|r| HevcRef {
                planes: self.planes(r.samples.ptr).map(|p| p.cast_const()),
            })
            .collect();
        let low: Vec<HevcEncLow> = refs
            .iter()
            .map(|r| HevcEncLow {
                planes: self.lows(r).map(|p| p.cast_const()),
                between: r.between.ptr as *const u8,
            })
            .collect();
        if !refs.is_empty() {
            // SAFETY: arrays of addresses.
            let (table, low) = unsafe { (bytes_of(&table), bytes_of(&low)) };
            self.upload(self.params, REFS, table)?;
            self.upload(self.params, LOWS, low)?;
        }

        let p = &mut p;
        self.run(K::Load, (0, 0), 0, load_items(p))?;
        // What is uploaded to it from now on comes after that.
        self.inputs.push(picture);
        let cells = self.count(3);
        self.device
            .fill(self.memory, at.cbf, cells as usize * CBF_CELL, 0)?;
        for level in 0..3 {
            self.run(K::Shrink, (level, 0), 0, shrink_items(p, level))?;
        }

        let inter = !refs.is_empty();
        let tiles = every_tile(p);
        let every = every_block(p);
        if inter {
            // The best motion into each reference, all of them at once.
            self.run(K::CoarseRows, (0, 0), 0, coarse_items(p, true))?;
            self.run(K::Coarse, (0, 0), 0, coarse_items(p, false))?;
            self.run(K::Refine, (1, 0), 0, refine_items(p, 1, false))?;
            self.run(K::RefineRows, (0, 0), 0, refine_items(p, 0, true))?;
            self.run(K::Refine, (0, 0), 0, refine_items(p, 0, false))?;
            let of = search_tiles(p);
            for log2 in self.sizes().rev() {
                let n = self.count(log2) * refs.len() as u32;
                for (step, k) in [K::Start, K::Window, K::Fraction, K::Fraction]
                    .into_iter()
                    .enumerate()
                {
                    let step = (log2, step as u32);
                    self.run(k, step, 0, of)?;
                    self.run(K::Choose, step, 0, n)?;
                }
            }

            if p.refs[1] > 0 {
                self.run(K::Both, (0, 0), 0, tiles)?;
            }
            self.run(K::Combine, (0, 0), 0, every)?;
            for colour in 0..2 {
                self.run(K::SmoothTiles, (0, colour), 0, tiles)?;
                self.run(K::Smooth, (0, colour), 0, every)?;
            }
            self.run(K::SkipTiles, (0, 0), 0, tiles)?;
            self.run(K::Skip, (0, 0), 0, every)?;

            self.run(K::InterResidual, (0, TRY_INTER), 0, tiles)?;
            self.trial(TRY_INTER, 1..self.log2_ctb - 1)?;
            self.run(K::TryInter, (0, TRY_INTER), 0, every)?;
        }

        // Every block predicted from the samples around it. Those of 4x4 are
        // the first of every launch, and only for intra pictures.
        let sizes = u32::from(inter)..self.log2_ctb - 1;
        let blocks = every_transform(p);
        let first = |s: u32| if s > 0 { 4 * cells } else { 0 };
        // And the first of the tiles they are looked at in.
        let tile = |s: u32| if s > 0 { (s + 3) * cells } else { 0 };
        let lines = line_items(p) / (self.log2_ctb - 1);
        let (from, count) = (sizes.start, sizes.end - sizes.start);
        self.run(K::Lines, (0, 0), from * lines, count * lines)?;
        for round in 0..2 {
            let tiles = tile(sizes.end) - tile(from);
            self.run(K::ModeTiles, (0, round), tile(from), tiles)?;
            self.run(K::Modes, (0, round), first(from), blocks - first(from))?;
        }
        // The best of them by what coding a block with each costs; of an
        // inter picture's, where few come to anything, just the first.
        let tried = if inter { 1 } else { MODES_TRIED as u32 };
        for step in 0..tried {
            self.run(
                K::IntraResidual,
                (0, step),
                4 * from * cells,
                4 * count * cells,
            )?;
            self.trial(step, sizes.clone())?;
            self.run(K::Tried, (0, step), first(from), blocks - first(from))?;
        }
        // Quarters of larger blocks, with the same mode.
        let (step, quarters) = (MODES_TRIED as u32, 1..sizes.end - 1);
        let count = quarters.end - quarters.start;
        self.run(K::IntraResidual, (0, step), 4 * cells, 4 * count * cells)?;
        self.trial(step, quarters)?;
        let last = blocks - self.count(self.log2_ctb);
        self.run(K::Tried, (0, step), first(1), last - first(1))?;
        self.run(K::Guess, (0, 0), 0, every)?;
        for log2 in self.sizes() {
            self.run(K::Decide, (log2, 0), 0, self.count(log2))?;
        }
        self.run(K::Spread, (0, 0), 0, cells)?;
        if inter {
            for pass in 0..4 {
                self.run(K::ProposeTiles, (0, pass & 1), 0, cells)?;
                self.run(K::Propose, (0, pass & 1), 0, cells)?;
                self.run(K::Adopt, (0, pass & 1), 0, cells)?;
            }
        }
        let units = self.read(at.units, cells as usize * size_of::<HevcEncUnit>())?;
        Ok(Begun {
            p: *p,
            units,
            target,
            _refs: refs,
            sao: q.sao,
        })
    }

    /// Transforms and quantises residuals on trial, of transform sizes
    /// `4 << s` for `s` in `sizes`.
    fn trial(&mut self, step: u32, sizes: std::ops::Range<u32>) -> DeviceResult<()> {
        use KernelId as K;
        let cells = self.count(3);
        for (k, per) in [
            (K::TrialForward, TRIAL_FORWARD),
            (K::TrialQuantise, TRIAL_QUANTISE),
        ] {
            let of = cells * per;
            let count = (sizes.end - sizes.start) * of;
            self.run(k, (0, step), sizes.start * of, count)?;
        }
        Ok(())
    }

    /// Codes the picture [`Gpu::begin`] decided on, once its units have
    /// arrived, and filters it. Gives the units, the finished picture and
    /// what is still to come.
    pub fn code(
        &mut self,
        b: Begun,
        want_shown: bool,
        reference: bool,
    ) -> DeviceResult<(Vec<HevcEncUnit>, Arc<Surface>, Levelled)> {
        use KernelId as K;

        let Begun {
            mut p,
            units,
            target,
            _refs,
            sao,
        } = b;
        let units: Vec<HevcEncUnit> = take(&mut *self.device, units)?;
        let p = &mut p;
        // The launches below are made of them.
        let [w, h] = [self.layout.width[0], self.layout.height[0]].map(|n| n as usize / 8);
        check::units(&units, (w, h), self.log2_ctb, p.refs)?;
        let cells = self.count(3);
        let squares = self.count(4);
        if p.refs[0] > 0 {
            self.run(K::PredictLuma, (0, 0), 0, cells)?;
            self.run(K::PredictChroma, (0, 0), 0, 2 * cells)?;
            // Of luma, one transform and four; of chroma, Cb and Cr.
            for (chroma, columns, groups) in [(0, 8, 4), (1, 4, 1)] {
                self.run(K::Residual, (0, chroma), 0, 2 * cells)?;
                self.run(K::Forward, (0, chroma), 0, 2 * columns * cells)?;
                self.run(K::Quantise, (0, chroma), 0, 2 * groups * cells)?;
                if chroma == 0 {
                    self.run(K::Shape, (0, 0), 0, cells)?;
                }
            }
            self.run(K::Rebuild, (0, 1), 0, rebuild_items(p))?;
        }
        let (tasks, levels) = self.tasks(&units);
        if !tasks.is_empty() {
            // SAFETY: the struct has no padding.
            let bytes = unsafe { bytes_of(&tasks) };
            self.upload(self.memory, self.at.tasks, bytes)?;
            for l in levels.windows(2) {
                for first in (l[0]..l[1]).step_by(TASKS as usize) {
                    let n = (l[1] - first).min(TASKS);
                    for (k, per) in [
                        (K::TaskLines, TASK_LINE),
                        (K::TaskTry, TASK_TRY),
                        (K::TaskForward, TASK_FORWARD),
                        (K::TaskQuantise, TASK_QUANTISE),
                        (K::TaskRebuild, TASK_REBUILD),
                    ] {
                        self.run(k, (0, 1), first * per, n * per)?;
                    }
                }
            }
            self.stats.intra_blocks += tasks.len() as u64;
            self.stats.intra_levels = self.stats.intra_levels.max(levels.len() as u64 - 1);
        }
        self.run(K::Deblock, (0, 0), 0, cells)?;
        self.run(K::Deblock, (0, 1), 0, cells)?;
        let ctbs = self.ctbs[0] * self.ctbs[1];
        if sao {
            self.run(K::Tally, (0, 1), 0, tally_items(p))?;
            self.run(K::Measure, (0, 1), 0, 2 * ctbs)?;
            self.run(K::Sao, (0, 1), 0, squares)?;
        }
        self.run(K::Count, (0, 1), 0, ctbs)?;
        self.run(K::Place, (0, 1), 0, self.ctbs[1])?;
        self.run(K::Total, (0, 1), 0, 1)?;
        self.run(K::Pack, (0, 1), 0, ctbs)?;
        if reference {
            self.run(K::RowsBetween, (0, 1), 0, between_items(p, true))?;
            self.run(K::Between, (0, 1), 0, between_items(p, false))?;
        }
        // As many words as the largest picture of its kind had and some; the rest, if
        // there is any, by a second copy.
        let at = &self.at;
        let (first, offsets, packed) = (at.sao, at.offsets, at.packed);
        let room = at.shown - packed;
        let kind = usize::from(p.refs[0] > 0);
        let most = self.most_words[kind];
        // Whole `u32`s, which is how `finish` counts what has come.
        let expected = (2 * (most + most / 4) + 4096).next_multiple_of(4);
        let tail = self.read(first, packed - first + expected.min(room))?;
        let shown = if want_shown {
            Some(self.pack_shown(&target)?)
        } else {
            None
        };
        Ok((
            units,
            target,
            Levelled {
                tail,
                kind,
                offsets: offsets - first,
                packed: packed - first,
                shown,
            },
        ))
    }

    /// The finished picture as the caller's are laid out, with the
    /// decoder's kernel.
    fn pack_shown(&mut self, s: &Surface) -> DeviceResult<Read> {
        let l = &self.layout;
        let p = HevcPack {
            src: self.planes(s.samples.ptr).map(|p| p.cast_const()),
            dst: (self.memory.ptr + self.at.shown as u64) as *mut u8,
            stride: l.width,
            width: self.shown.map(|[w, _]| w),
            height: self.shown.map(|[_, h]| h),
            bytes: if l.depth[0] > 8 { 2 } else { 1 },
        };
        let len = self.shown.iter().map(|[w, h]| (w * h * p.bytes) as usize);
        let len = len.sum();
        // SAFETY: the struct has no padding.
        let bytes = unsafe { bytes_of(std::slice::from_ref(&p)) };
        self.upload(self.pack_params, 0, bytes)?;
        self.stats.launches += 1;
        self.stats.items += u64::from(pack_items(&p));
        let kernel = &DECODE_KERNELS[DecodeKernel::Pack as usize];
        self.device
            .run(kernel, self.pack_params, 0, pack_items(&p))?;
        self.read(self.at.shown, len)
    }

    /// Waits for what [`Gpu::code`] left to come. Before the next picture's
    /// [`Gpu::code`]: it may still have to fetch some.
    pub fn finish(&mut self, l: Levelled) -> DeviceResult<Tail> {
        let bytes: Vec<u32> = take(&mut *self.device, l.tail)?;
        let ctbs = (self.ctbs[0] * self.ctbs[1]) as usize;
        let offsets = &bytes[l.offsets / 4..];
        let rows = &offsets[ctbs..=(ctbs + self.ctbs[1] as usize)];
        let total = rows[self.ctbs[1] as usize] as usize;
        // Whether the places are right is seen with the words
        // (`check::words`); this is what is allocated and copied by.
        if total > (self.at.shown - self.at.packed) / 2 {
            return Err(DeviceError("it packed more than there can be".into()));
        }
        let first = (0..ctbs)
            .map(|i| offsets[i].wrapping_add(rows[i / self.ctbs[0] as usize]))
            .collect();
        // SAFETY: `HevcSao` is integers without padding, no more aligned
        // than `bytes`, which holds one per CTB at its start.
        let sao = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<HevcSao>(), ctbs) };
        let sao = sao.to_vec();
        let most = &mut self.most_words[l.kind];
        *most = total.max(*most);
        let packed = &bytes[l.packed / 4..];
        let words = if total <= 2 * packed.len() {
            // SAFETY: any two bytes are a `u16`.
            unsafe { std::slice::from_raw_parts(packed.as_ptr().cast::<u16>(), total) }.to_vec()
        } else {
            let read = self.read(self.at.packed, 2 * total)?;
            take(&mut *self.device, read)?
        };
        let shown = match l.shown {
            Some(r) => Some(take(&mut *self.device, r)?),
            None => None,
        };
        Ok(Tail {
            sao,
            first,
            words,
            shown,
        })
    }

    /// The intra transform blocks among `units`, in launches that each need
    /// only what those before it made, and where each launch begins. Counts the
    /// units.
    fn tasks(&mut self, units: &[HevcEncUnit]) -> (Vec<HevcEncTask>, Vec<u32>) {
        let (w, h) = (self.layout.width[0], self.layout.height[0]);
        let wide = w / 8;
        let log2_ctb = self.log2_ctb;
        let ctb_cells = 1 << (log2_ctb - 3);
        let mut found: Vec<(u32, HevcEncTask)> = Vec::new();
        let stats = &mut self.stats;
        self.levels.clear();
        let levels = &mut self.levels;
        let shift = self.layout.shift;
        let mut add = |x: u32, y: u32, log2: u32, comp: usize, mode: u8, cbf: u32, least: u32| {
            // `x`, `y` and `log2` are luma's.
            let (left, top) = neighbours(
                log2_ctb,
                (w as i32, h as i32),
                x as i32,
                y as i32,
                1 << log2,
            );
            let down = u32::from(comp != 0);
            let at = place(log2_ctb, w.div_ceil(1 << log2_ctb), x, y) >> (2 * down);
            let mask = |samples: u32| (1u32 << (samples / 4)) - 1;
            let b = HevcIntra {
                x: (x >> down) as u16,
                y: (y >> down) as u16,
                left: mask(left),
                top: mask(top),
                block: at,
                log2: (log2 - down) as u8,
                comp: comp as u8,
                mode,
                flags: if left > 0 && top > 0 { CORNER } else { 0 },
            };
            // Every neighbour there is: the mode is not settled yet.
            let level = levels.place_after(&b, shift, least);
            let task = HevcEncTask {
                x: x >> down,
                y: y >> down,
                log2: log2 - down,
                comp: comp as u32,
                left: left >> down,
                top: top >> down,
                place: at,
                cbf,
                mode: mode.into(),
            };
            found.push((level - 1, task));
            level
        };
        for ctb in 0..self.ctbs[0] * self.ctbs[1] {
            let (cx, cy) = (ctb % self.ctbs[0], ctb / self.ctbs[0]);
            let mut z = 0;
            while z < ctb_cells * ctb_cells {
                let (dx, dy) = cell_of(z);
                let (x, y) = (cx * ctb_cells + dx, cy * ctb_cells + dy);
                if x >= wide || y >= h / 8 {
                    z += 1;
                    continue;
                }
                let cell = y * wide + x;
                let u = &units[cell as usize];
                z += 1 << (2 * (u.log2 - 3));
                stats.unit_sizes[u.log2 as usize - 3] += 1;
                let two = u.motion.refs.iter().all(|r| *r != super::kernels::NO_REF);
                stats.units[if u.kind == INTRA { 2 } else { usize::from(two) }] += 1;
                if u.kind != INTRA {
                    continue;
                }
                let (x, y, log2) = (8 * x, 8 * y, u32::from(u.log2));
                let cbf = cell * CBF_CELL as u32;
                let half = 1 << (log2 - 1);
                let quarter = |i: u32| (x + (i & 1) * half, y + (i >> 1) * half);
                // Chroma follows the first luma mode, once that is chosen.
                let mut first = 0;
                if u.shape == WHOLE {
                    first = add(x, y, log2, 0, u.modes[0], cbf, 0);
                } else {
                    for i in 0..4 {
                        let (x, y) = quarter(i);
                        let l = add(x, y, log2 - 1, 0, u.modes[i as usize], cbf + i, 0);
                        first = if i == 0 { l } else { first };
                    }
                }
                let mode = chroma_mode(u);
                if u.shape == QUARTERS {
                    for i in 0..4 {
                        let (x, y) = quarter(i);
                        add(x, y, log2 - 1, 1, mode, cbf + 4 + i, 0);
                    }
                } else {
                    add(x, y, log2, 1, mode, cbf + 4, first);
                }
            }
        }
        let deepest = found.iter().map(|f| f.0 + 1).max().unwrap_or(0) as usize;
        let mut counts = vec![0; deepest + 1];
        for f in &found {
            counts[f.0 as usize] += 1;
        }
        let first = starts(&counts);
        let mut next = first.clone();
        let Some(some) = found.first() else {
            return (Vec::new(), first);
        };
        let mut tasks = vec![some.1; found.len()];
        for (level, t) in found {
            let at = &mut next[level as usize];
            tasks[*at as usize] = t;
            *at += 1;
        }
        (tasks, first)
    }

    pub fn device_finish(&mut self) -> DeviceResult<()> {
        self.device.finish()
    }
}

/// The 8x8 cell of a CTB that is number `z` in decoding order.
pub(super) fn cell_of(z: u32) -> (u32, u32) {
    ((z & 1) | (z >> 1 & 2), (z >> 1 & 1) | (z >> 2 & 2))
}

/// `IntraPredModeC` of a unit (8.4.3).
pub(super) fn chroma_mode(u: &HevcEncUnit) -> u8 {
    let luma = u.modes[0];
    match [0, 26, 10, 1].get(u.chroma as usize) {
        None => luma,
        Some(&m) if m == luma => 34,
        Some(&m) => m,
    }
}

/// The device's addresses in a [`HevcEncPicture`] are not the CPU's to use.
unsafe impl Send for Begun {}
unsafe impl Plain for HevcEncUnit {}

impl Default for HevcEncUnit {
    fn default() -> Self {
        HevcEncUnit {
            motion: HevcEncMotion {
                mv: [HevcEncVector::default(); 2],
                refs: [super::kernels::NO_REF; 2],
            },
            log2: 3,
            kind: INTRA,
            modes: [1; 4],
            shape: WHOLE,
            chroma: 4,
        }
    }
}
