//! The HEVC decoder.
//!
//! The caller's thread parses NAL headers, decides picture boundaries,
//! derives POC / RPS / reference lists and drives the DPB. Everything
//! sample-related runs on worker threads at two levels of parallelism:
//!
//! - **pictures** in flight concurrently (frame threading), each waiting on
//!   exactly the rows of its references that its motion vectors reach;
//! - **substreams** within a picture (WPP CTB rows, tiles, slice segments)
//!   as independent tasks, each CTB waiting for the neighbours the standard
//!   lets it read (left, above, above-right) — the wavefront.
//!
//! Every task depends only on tasks submitted before it, and the task queue
//! is FIFO, so a task that waits is always waiting on something already
//! running or done. The in-loop filters run one CTB row behind, from
//! whichever task completes a row, and a per-picture finisher publishes the
//! last rows once the main thread has closed the picture.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::cabac::Cabac;
use crate::dsp::Cpu;
use crate::dsp::hevc::HevcDsp;
use crate::nal::{
    HevcNalHeader, annexb_nals, escaped_offset, unescape_rbsp, unescape_rbsp_positions,
    unescaped_offset,
};
use crate::picture::Picture;
use crate::threading::{Pool, default_threads, prof};
use crate::{Error, Result};

#[cfg(feature = "gpu")]
use crate::gpu::fixed;

use super::ctu::{SliceDec, TraceCfg};
use super::ctx::Contexts;
use super::deblock::{DeblockScratch, deblock_rows};
use super::dpb::{Dpb, DpbPic, RefSets};
use super::frame::{Frame, FramePool, Sample, SharedFrame};
use super::inter::McScratch;
use super::intra::IntraScratch;
use super::mvpred::RefCtx;
use super::pic::{Geometry, PicInfo, PicInfoPool, SliceFilterParams};
use super::pps::Pps;
use super::sao::{SaoBand, sao_ctb_row};
use super::scc::SccDec;
use super::slice::{SliceHeader, SliceType, nal_type};
use super::sps::{ScalingList, Sps, Vps};

// ----------------------------------------------------------------------
// Per-picture shared state
// ----------------------------------------------------------------------

/// What one slice segment's substream tasks share.
struct Segment {
    hdr: SliceHeader,
    /// The independent header this segment belongs to (itself if independent).
    ind: Arc<SliceHeader>,
    rbsp: Arc<Vec<u8>>,
    /// Substream start offsets into `rbsp`.
    substreams: Vec<usize>,
    /// Per substream: the CTB (raster address) it starts at, and whether it
    /// starts a new tile (as opposed to a WPP row inside a tile).
    starts: Vec<(usize, bool)>,
    /// Per substream: already handed to the pool.
    submitted: Vec<AtomicBool>,
    /// Substreams handed to the pool so far.
    spawned: AtomicUsize,
    slice_idx: u16,
    /// Contexts + qPY at the end of the segment (for a dependent successor).
    end_state: Mutex<Option<(Contexts, i32)>>,
    finished: AtomicBool,
    /// How many segments of the picture arrived before it.
    #[cfg(feature = "gpu")]
    arrival: usize,
}

/// What a blocked task waits for.
#[derive(Clone)]
enum WaitOn {
    /// A CTB (raster address) of this picture to be decoded.
    Ctb(usize),
    /// A slice segment to have run to its end.
    Segment(Arc<Segment>),
}

/// The state of a picture being decoded, shared by its tasks.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent switches of a picture"
)]
struct PicShared<S: Sample> {
    frame: Arc<SharedFrame<S>>,
    info: UnsafeCell<PicInfo>,
    /// Where the side data goes back to when the picture is dropped.
    info_pool: PicInfoPool,
    sps: Sps,
    pps: Pps,
    poc: i32,
    sets: RefSets<S>,
    scaling: Option<ScalingList>,
    dsp: HevcDsp<S>,
    /// Per CTB: decoded.
    ctb_done: Vec<AtomicBool>,
    /// Decoded CTB count.
    done_count: AtomicUsize,
    /// Tasks submitted so far / finished so far / currently blocked in a wait.
    tasks_submitted: AtomicUsize,
    tasks_finished: AtomicUsize,
    tasks_waiting: AtomicUsize,
    /// Tasks run on the pool (false = inline on the caller's thread, where a
    /// wait can never be satisfied later and returns at once).
    parallel: bool,
    /// The main thread has sent everything.
    closed: AtomicBool,
    /// A task of the closed picture has waited on lost data (see
    /// `blocking_wait`): every further wait on something not yet decoded
    /// fails at once instead of re-establishing the same verdict.
    lost: AtomicBool,
    /// The tail (last filter rows, completion) has been run.
    tail_done: AtomicBool,
    /// Per CTB row: contexts after its second CTB (WPP storage).
    wpp_ctx: Vec<UnsafeCell<Option<Contexts>>>,
    /// Tile columns (the stride of `wpp_ctx`).
    wpp_cols: usize,
    segments: Mutex<Vec<Arc<Segment>>>,
    /// Waiting on CTBs / tasks.
    lock: Mutex<()>,
    cv: Condvar,
    /// Decoded CTBs per CTB row (a row is complete at `wc`).
    row_ctbs: Vec<AtomicUsize>,
    /// CTBs per row.
    wc: usize,
    /// Rows complete from the top (the `decoded` frontier), see
    /// `publish_decoded_frontier`.
    decoded_rows: AtomicUsize,
    /// The task pool (None = inline).
    pool: Option<Arc<Pool>>,
    /// The filter pool: its tasks never wait, so they always make progress
    /// even when every decoding worker is blocked on a dependency (which is
    /// why they cannot share the decoding workers' queue).
    filter_pool: Option<Arc<Pool>>,
    /// Inline mode: tasks queued in FIFO order and run one after another by
    /// the caller's thread (a task must not run in the middle of another).
    inline_queue: Mutex<std::collections::VecDeque<Box<dyn FnOnce() + Send>>>,
    /// The row-pipelined filters (locked only when a row completes).
    filters: Mutex<RowFilterState<S>>,
    /// A row completed while another thread held `filters`.
    filter_pending: AtomicBool,
    frames: FramePool<S>,
    /// `pps_curr_pic_ref_enabled_flag`: the picture's own samples before
    /// the in-loop filters, for its blocks that predict from it (8.1.3:
    /// "the current decoded picture before the invocation of the in-loop
    /// filter process"). Every coding unit is copied here as soon as it is
    /// reconstructed, by the task that decoded it — the same disjoint-region
    /// discipline as the frame — so the row filters can trail the decode as
    /// usual. Allocated with the frame, returned to the pool at the tail.
    ibc: UnsafeCell<Option<Frame<S>>>,
    deblock: bool,
    sao: bool,
    trace: TraceCfg,
    warnings: Arc<AtomicU64>,
    /// Reconstruction on a device: the substreams' records. The frame then
    /// has motion but no samples, and `progress.done` jumps from nothing to
    /// complete when the picture has been handed to the device.
    #[cfg(feature = "gpu")]
    device: Option<crate::gpu::hevc::DevicePicture>,
    /// When the picture was created (profiling).
    created: prof::At,
    /// When its first CTB was decoded (profiling).
    first_ctb: Mutex<prof::At>,
    /// Test-only: the hooks may act on this picture (see `hang_hook::ARMED`).
    #[cfg(test)]
    hang_hooks: bool,
}

// SAFETY: `info` and the frame are written by tasks in disjoint CTB regions
// and read only after the writing task published `ctb_done` (Release/Acquire
// through the atomics); the row filters take a mutex.
unsafe impl<S: Sample> Sync for PicShared<S> {}
unsafe impl<S: Sample> Send for PicShared<S> {}

impl<S: Sample> Drop for PicShared<S> {
    fn drop(&mut self) {
        let geo = self.info.get_mut().geo.clone();
        let info = std::mem::replace(self.info.get_mut(), PicInfo::empty(geo));
        self.info_pool.give(info);
    }
}

impl<S: Sample> PicShared<S> {
    /// Whether the samples are a device's to make.
    #[inline(always)]
    #[cfg_attr(
        not(feature = "gpu"),
        allow(clippy::unused_self, reason = "only a device is asked")
    )]
    fn on_device(&self) -> bool {
        #[cfg(feature = "gpu")]
        return self.device.is_some();
        #[cfg(not(feature = "gpu"))]
        false
    }

    #[allow(clippy::mut_from_ref)]
    unsafe fn info(&self) -> &mut PicInfo {
        unsafe { &mut *self.info.get() }
    }
    #[allow(clippy::mut_from_ref)]
    unsafe fn frame_mut(&self) -> &mut Frame<S> {
        unsafe { self.frame.get_mut() }
    }

    /// Advance the "rows decoded from the top" frontier over every complete
    /// row and publish it as the frame's `decoded` progress.
    fn publish_decoded_frontier(&self, height: usize) {
        let guard = self.lock.lock().unwrap();
        let mut r = self.decoded_rows.load(Ordering::Acquire);
        let hc = self.row_ctbs.len();
        let width_ctbs = self.wc;
        while r < hc && self.row_ctbs[r].load(Ordering::Acquire) >= width_ctbs {
            r += 1;
        }
        self.decoded_rows.store(r, Ordering::Release);
        drop(guard);
        let ctb = 1usize << self.sps.log2_ctb_size;
        self.frame
            .progress
            .set_decoded(((r * ctb).min(height)) as i32);
    }

    fn mark_ctb_done(&self, addr: usize) {
        self.ctb_done[addr].store(true, Ordering::Release);
        self.done_count.fetch_add(1, Ordering::AcqRel);
        // Only wake sleepers when there are any (spinners see the flag).
        if self.tasks_waiting.load(Ordering::Acquire) > 0 {
            let _g = self.lock.lock().unwrap();
            self.cv.notify_all();
        }
    }

    /// Wait for CTB `addr` of this picture. An error means it will never be
    /// decoded (lost data): nothing that could produce it can run.
    fn wait_ctb(pic: &Arc<Self>, addr: usize) -> Result<()> {
        struct T(prof::At);
        impl Drop for T {
            fn drop(&mut self) {
                prof::add(&prof::WAIT_NEIGHBOUR, self.0);
            }
        }

        if pic.ctb_done[addr].load(Ordering::Acquire) || !pic.parallel {
            return Ok(());
        }
        let _t = T(prof::at());
        // Test-only: the stalled-sleeper test wants the last rows' waits
        // (on the row above them) to block instead of spinning.
        #[cfg(test)]
        let spin = !pic.hang_hooks
            || hang_hook::WAKE_STALL_US.load(Ordering::Relaxed) == 0
            || addr / pic.wc + 3 < pic.row_ctbs.len();
        #[cfg(not(test))]
        let spin = true;
        // Spin briefly: the producer is usually one CTB away.
        let start = crate::platform::Stamp::now();
        if spin {
            loop {
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
                if pic.ctb_done[addr].load(Ordering::Acquire) {
                    return Ok(());
                }
                if start.elapsed() > std::time::Duration::from_micros(15) {
                    break;
                }
            }
        }
        if Self::blocking_wait(pic, &WaitOn::Ctb(addr)) {
            Ok(())
        } else {
            Err(Error::bitstream(format!(
                "CTB {addr} (row {}, column {}) was never decoded: nothing that could produce it can run (lost data)",
                addr / pic.wc,
                addr % pic.wc
            )))
        }
    }

    fn satisfied(&self, on: &WaitOn) -> bool {
        match on {
            WaitOn::Ctb(addr) => self.ctb_done[*addr].load(Ordering::Acquire),
            WaitOn::Segment(seg) => seg.finished.load(Ordering::Acquire),
        }
    }

    /// Block until `on` is satisfied (true), or until nothing can ever
    /// satisfy it (false: lost data — the caller fails rather than decode
    /// from blocks that were never written).
    ///
    /// That verdict needs the picture closed, no task able to run — every
    /// unfinished task of the picture blocked, or every worker of the pool
    /// blocked so that queued tasks never start — and no blocked task's
    /// wait satisfiable. The last is read from what each waits for, not
    /// from how long it has been counted as blocked: a task that was
    /// satisfied but not yet scheduled stays counted, and under a heavily
    /// oversubscribed machine that lasts longer than any timer — a waiter
    /// that gave up on it would decode from blocks it was about to write.
    fn blocking_wait(pic: &Arc<Self>, on: &WaitOn) -> bool {
        let pool = pic
            .pool
            .as_ref()
            .expect("blocking waits happen on the pool");
        let mut g = pic.lock.lock().unwrap();
        pic.tasks_waiting.fetch_add(1, Ordering::AcqRel);
        let id = pool.register_wait(Box::new({
            let (p, on) = (pic.clone(), on.clone());
            move || p.satisfied(&on)
        }));
        #[cfg(test)]
        {
            // Test-only: a task on the picture's second-to-last row, waiting
            // on the row above it, that the scheduler leaves asleep — counted,
            // its dependency arriving meanwhile — for longer than the
            // lost-data verdict takes, while the last row's tasks, waiting on
            // it, judge (`wpp_gate_tests`).
            let us = hang_hook::WAKE_STALL_US.load(Ordering::Relaxed);
            let stall_row = matches!(on, WaitOn::Ctb(a) if a / pic.wc + 3 == pic.row_ctbs.len());
            if pic.hang_hooks
                && us > 0
                && stall_row
                && hang_hook::WAKE_STALL_BUDGET
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |b| b.checked_sub(1))
                    .is_ok()
            {
                drop(g);
                std::thread::sleep(std::time::Duration::from_micros(us));
                g = pic.lock.lock().unwrap();
            }
        }
        // Held for a moment before it is believed: a task between being
        // counted and being queued, or between finishing and its successor
        // starting, looks like nothing running.
        let mut stuck_since: Option<crate::platform::Stamp> = None;
        let satisfied = loop {
            if pic.satisfied(on) {
                break true;
            }
            let closed = pic.closed.load(Ordering::Acquire);
            let submitted = pic.tasks_submitted.load(Ordering::Acquire);
            let finished = pic.tasks_finished.load(Ordering::Acquire);
            let waiting = pic.tasks_waiting.load(Ordering::Acquire);
            let nothing_runs = finished + waiting >= submitted || pool.blocked() >= pool.threads();
            if !closed {
                // Open: whatever we wait for is produced by this picture's
                // own tasks, which announce it on this condvar.
                stuck_since = None;
                g = pic.cv.wait(g).unwrap();
                continue;
            }
            if pic.lost.load(Ordering::Acquire) {
                break false;
            }
            if nothing_runs && !pool.any_wait_satisfiable() {
                let since = *stuck_since.get_or_insert_with(crate::platform::Stamp::now);
                if since.elapsed() > std::time::Duration::from_millis(200) {
                    pic.lost.store(true, Ordering::Release);
                    break false;
                }
            } else {
                stuck_since = None;
            }
            // Closed: the verdict also depends on the pool and on other
            // pictures' tasks, whose changes are not announced here — poll.
            let (g2, _) = pic
                .cv
                .wait_timeout(g, std::time::Duration::from_millis(50))
                .unwrap();
            g = g2;
        };
        pool.unregister_wait(id);
        pic.tasks_waiting.fetch_sub(1, Ordering::AcqRel);
        pic.cv.notify_all();
        satisfied
    }

    /// Wait for the CTBs a CTB at `(rx, ry)` may read: left, above,
    /// above-right, above-left — when they are in the same tile.
    fn wait_neighbours(pic: &Arc<Self>, rx: usize, ry: usize) -> Result<()> {
        let info = unsafe { pic.info() };
        let wc = info.wc;
        let addr = ry * wc + rx;
        let tile = info.ctb_tile[addr];
        let need = |a: usize| -> Result<()> {
            if info.ctb_tile[a] == tile {
                Self::wait_ctb(pic, a)?;
            }
            Ok(())
        };
        if ry > 0 {
            if rx + 1 < wc {
                need(addr - wc + 1)?;
            }
            need(addr - wc)?;
            if rx > 0 {
                need(addr - wc - 1)?;
            }
        }
        if rx > 0 {
            need(addr - 1)?;
        }
        Ok(())
    }

    /// A row completed: filter every complete row in order, unless another
    /// thread is already doing so (it will pick the new row up).
    fn run_filters(&self, frame: &mut Frame<S>, info: &PicInfo) {
        loop {
            let Ok(mut f) = self.filters.try_lock() else {
                self.filter_pending.store(true, Ordering::Release);
                // The holder may have just released without seeing the flag.
                if self.filters.try_lock().is_err() {
                    return;
                }
                continue;
            };
            self.filter_pending.store(false, Ordering::Release);
            f.row_done(self, frame, info);
            drop(f);
            if !self.filter_pending.load(Ordering::Acquire) {
                return;
            }
        }
    }

    fn task_finished(&self) {
        self.tasks_finished.fetch_add(1, Ordering::AcqRel);
        {
            let _g = self.lock.lock().unwrap();
            self.cv.notify_all();
        }
        self.maybe_finish();
    }

    /// Whether the picture is closed and every task has run.
    fn all_done(&self) -> bool {
        self.closed.load(Ordering::Acquire)
            && self.tasks_finished.load(Ordering::Acquire)
                >= self.tasks_submitted.load(Ordering::Acquire)
    }

    /// Run the tail exactly once, on whichever thread observes the picture
    /// to be complete (the last task, or the closer).
    fn maybe_finish(&self) {
        if self.all_done() && !self.tail_done.swap(true, Ordering::AcqRel) {
            finish_picture_tasks(self);
        }
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<Box<dyn std::any::Any + Send>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_scratch<S: Sample>() -> McScratch<S> {
    SCRATCH
        .with(|s| {
            let mut v = s.borrow_mut();
            let pos = v.iter().position(|b| b.is::<McScratch<S>>());
            pos.map(|i| {
                *v.swap_remove(i)
                    .downcast::<McScratch<S>>()
                    .expect("checked")
            })
        })
        .unwrap_or_default()
}

fn give_scratch<S: Sample>(m: McScratch<S>) {
    SCRATCH.with(|s| s.borrow_mut().push(Box::new(m)));
}

// ----------------------------------------------------------------------
// Substream tasks
// ----------------------------------------------------------------------

/// Decode one substream (`sub` of segment `seg`): from its first CTB until
/// `end_of_slice_segment_flag`, the end of the tile, or the end of the CTB
/// row (with WPP).
fn run_substream<S: Sample>(
    pic_arc: &Arc<PicShared<S>>,
    seg_arc: &Arc<Segment>,
    sub: usize,
) -> Result<()> {
    let pic: &PicShared<S> = pic_arc;
    let seg: &Segment = seg_arc;
    let sps = &pic.sps;
    let pps = &pic.pps;
    let hdr = &seg.hdr;
    let ind = &*seg.ind;
    // SAFETY: see PicShared.
    let info: &mut PicInfo = unsafe { pic.info() };
    let frame: &mut Frame<S> = unsafe { pic.frame_mut() };
    let wc = info.wc;
    let n_ctbs = wc * info.hc;

    // Where this substream starts.
    let seg_start_rs = hdr.segment_address as usize;
    let seg_start_ts = info.ctb_rs_to_ts[seg_start_rs] as usize;
    let tile_col_start = |rs: usize| -> usize {
        let rx = rs % wc;
        let mut start = 0;
        for &b in &pps.col_bd {
            if (b as usize) <= rx {
                start = b as usize;
            }
        }
        start
    };
    let _ = seg_start_ts;
    let Some(&(start_rs, _)) = seg.starts.get(sub) else {
        return Err(Error::bitstream("entry point beyond the picture"));
    };
    #[cfg(test)]
    if pic.hang_hooks && start_rs == hang_hook::FAIL_SUBSTREAM_AT.load(Ordering::Relaxed) {
        return Err(Error::bitstream("test: injected substream failure"));
    }
    let mut ctb_addr_rs = start_rs;
    let mut ctb_addr_ts = info.ctb_rs_to_ts[ctb_addr_rs] as usize;
    let Some(&data_start) = seg.substreams.get(sub) else {
        return Err(Error::bitstream("missing entry point"));
    };
    let cabac = Cabac::new(&seg.rbsp[data_start..]);
    let init_type = match ind.slice_type {
        SliceType::I => 0,
        SliceType::P => {
            if ind.cabac_init {
                2
            } else {
                1
            }
        }
        SliceType::B => {
            if ind.cabac_init {
                1
            } else {
                2
            }
        }
    };
    let slice_addr = ind.segment_address;

    // Reference lists.
    let lists = if ind.slice_type == SliceType::I {
        [Vec::new(), Vec::new()]
    } else {
        pic.sets.build_ref_lists(ind)?
    };
    // SAFETY: reference reads wait on progress.
    let ref_frames: [Vec<&Frame<S>>; 2] = [
        lists[0].iter().map(|e| unsafe { e.frame.get() }).collect(),
        lists[1].iter().map(|e| unsafe { e.frame.get() }).collect(),
    ];
    let ref_shared: [Vec<&SharedFrame<S>>; 2] = [
        lists[0].iter().map(|e| &*e.frame).collect(),
        lists[1].iter().map(|e| &*e.frame).collect(),
    ];
    let pocs: [Vec<i32>; 2] = [
        lists[0].iter().map(|e| e.poc).collect(),
        lists[1].iter().map(|e| e.poc).collect(),
    ];
    let long_term: [Vec<bool>; 2] = [
        lists[0].iter().map(|e| e.long_term).collect(),
        lists[1].iter().map(|e| e.long_term).collect(),
    ];
    let is_cur: [Vec<bool>; 2] = [
        lists[0].iter().map(|e| e.cur).collect(),
        lists[1].iter().map(|e| e.cur).collect(),
    ];
    let no_backward_pred = pocs[0].iter().chain(pocs[1].iter()).all(|&p| p <= pic.poc);
    let (col, col_shared) = if ind.temporal_mvp_enabled && ind.slice_type != SliceType::I {
        let list = usize::from(ind.slice_type == SliceType::B && !ind.collocated_from_l0);
        match lists[list].get(ind.collocated_ref_idx as usize) {
            Some(e) if e.cur => {
                return Err(Error::bitstream(
                    "the collocated picture is the current picture",
                ));
            }
            Some(e) => (Some(unsafe { e.frame.get() }), Some(&*e.frame)),
            None => return Err(Error::bitstream("collocated_ref_idx out of range")),
        }
    } else {
        (None, None)
    };
    let refs = RefCtx {
        pocs,
        long_term,
        col,
        cur_poc: pic.poc,
        no_backward_pred,
        tmvp: ind.temporal_mvp_enabled,
        max_merge_cand: ind.max_num_merge_cand as usize,
        log2_par_mrg_level: pps.log2_parallel_merge_level,
        is_b: ind.slice_type == SliceType::B,
        num_ref_idx: [ind.num_ref_idx[0] as usize, ind.num_ref_idx[1] as usize],
        col_from_l0: ind.collocated_from_l0,
    };

    // Contexts at the start (9.3.1).
    let first_in_tile =
        ctb_addr_ts == 0 || info.tile_id_ts[ctb_addr_ts] != info.tile_id_ts[ctb_addr_ts - 1];
    let row_start = pps.entropy_coding_sync && ctb_addr_rs % wc == tile_col_start(ctb_addr_rs);
    let mut cx = Contexts::new(init_type, ind.slice_qp);
    cx.palette = super::scc::palette_predictor_init(sps, pps);
    let mut first_qg = true;
    let mut qp_prev_init = ind.slice_qp;
    if first_in_tile {
        // init
    } else if row_start {
        // WPP: the row above must have passed its second CTB (we wait for
        // above-right anyway before the first CTB; do it now to read the
        // stored contexts).
        if let Some(saved) = wpp_sync_source(pic_arc, info, ctb_addr_rs, slice_addr)? {
            cx = saved;
        }
    } else if hdr.dependent && sub == 0 {
        // Continues the previous segment: wait for it to end.
        let prev = {
            let segs = pic.segments.lock().unwrap();
            let idx = segs
                .iter()
                .position(|s| std::ptr::eq(&raw const **s, seg))
                .unwrap_or(0);
            if idx > 0 {
                Some(segs[idx - 1].clone())
            } else {
                None
            }
        };
        if let Some(prev) = prev {
            wait_segment(pic_arc, &prev)?;
            if let Some((c, q)) = prev.end_state.lock().unwrap().clone() {
                cx = c;
                qp_prev_init = q;
                first_qg = false;
            }
        }
    }

    let mut dec = SliceDec {
        sps,
        pps,
        hdr: ind,
        frame,
        info,
        cabac,
        cx,
        refs,
        ref_frames,
        ref_shared,
        col_shared,
        slice_idx: seg.slice_idx,
        slice_addr,
        scaling: pic.scaling.clone(),
        qp_y: ind.slice_qp,
        qp_y_prev: qp_prev_init,
        cu_qp_delta_val: 0,
        is_cu_qp_delta_coded: false,
        is_cu_chroma_qp_offset_coded: false,
        cu_qp_offset_c: [0, 0],
        qg: (0, 0),
        qg_qp_prev: qp_prev_init,
        first_qg,
        last_pu_merged: false,
        ctb_addr_rs,
        ctb_addr_ts,
        coeffs: vec![0; 1024],
        luma_res: Vec::new(),
        luma_res_valid: false,
        wide: sps.wide_pipeline(),
        coeffs_wide: if sps.wide_pipeline() {
            vec![0; 1024]
        } else {
            Vec::new()
        },
        luma_res_wide: Vec::new(),
        dsp: pic.dsp,
        mc: {
            let mut m = take_scratch();
            if m.tmp.is_empty() {
                m = McScratch::new();
            }
            m
        },
        intra: IntraScratch::default(),
        warnings: 0,
        trace: pic.trace,
        scc: SccDec {
            // SAFETY: the unfiltered copy follows the frame's discipline —
            // each task writes the coding units it decodes and reads only
            // blocks decoded before them (8.5.3.2.1's constraints).
            ibc: unsafe { (*pic.ibc.get()).as_mut() },
            is_cur,
            two_versions: pps.two_versions_of_curr_dec_pic(sps),
            ..SccDec::default()
        },
        #[cfg(feature = "gpu")]
        recorder: pic.device.as_ref().map(|d| {
            let ids = [0, 1].map(|l: usize| lists[l].iter().map(|e| e.frame.id).collect());
            d.recorder((seg.arrival, sub), ids)
        }),
    };

    let result = (|| -> Result<()> {
        loop {
            let rx = ctb_addr_rs % wc;
            let ry = ctb_addr_rs / wc;
            PicShared::wait_neighbours(pic_arc, rx, ry)?;
            let t_dec = prof::at();
            if t_dec.is_some() {
                let mut f = pic.first_ctb.lock().unwrap();
                if f.is_none() {
                    *f = t_dec;
                }
            }
            #[cfg(feature = "gpu")]
            if let Some(rec) = &mut dec.recorder {
                rec.begin_ctb(ctb_addr_ts);
            }
            dec.decode_ctu(ctb_addr_rs, ctb_addr_ts)?;
            let end_of_slice_segment = dec.cabac.terminate() != 0;
            if prof::enabled() {
                prof::add(&prof::DECODE, t_dec);
            }
            if pic.trace.ctb && !pic.on_device() {
                // Checksum of the CTB's luma right after reconstruction.
                let ctb = 1usize << sps.log2_ctb_size;
                let (x0, y0) = (rx * ctb, ry * ctb);
                let (w, h) = (
                    ctb.min(dec.frame.width - x0),
                    ctb.min(dec.frame.height - y0),
                );
                let mut sum: u64 = 0;
                for yy in 0..h {
                    let off = dec.frame.y.offset(x0 as isize, (y0 + yy) as isize);
                    for xx in 0..w {
                        sum = sum
                            .wrapping_mul(31)
                            .wrapping_add(dec.frame.y.data[off + xx].to_i32() as u64);
                    }
                }
                eprintln!(
                    "ctb poc={} addr={} sum={sum:x} qp={} cx0={}",
                    pic.poc, ctb_addr_rs, dec.qp_y, dec.cx.c[0]
                );
            }
            if pps.entropy_coding_sync && rx == tile_col_start(ctb_addr_rs) + 1 {
                // WPP storage: written before this CTB is published; one
                // slot per (CTB row, tile column).
                // SAFETY: the slot is written by this task only.
                unsafe {
                    *pic.wpp_ctx[ry * pic.wpp_cols + tile_col_idx(pps, rx)].get() =
                        Some(dec.cx.clone());
                };
            }
            pic.mark_ctb_done(ctb_addr_rs);
            // The row below may start once we are two CTBs in (its first CTB
            // needs our second): hand its substream to the pool now, so tasks
            // start when their dependencies are met instead of blocking.
            if pps.entropy_coding_sync && rx > tile_col_start(ctb_addr_rs) {
                spawn_substream(pic_arc, seg_arc, sub + 1);
            }
            // The filters advance from whichever task completes a row — as
            // a task of their own when there is a pool, so decoding does not
            // stall behind deblocking / SAO of the rows above (a picture
            // decoded as one substream then overlaps its filtering with its
            // parsing, and with the other pictures in flight).
            if pic.row_ctbs[ry].fetch_add(1, Ordering::AcqRel) + 1 == wc {
                // The rows decoded from the top of the picture are final in
                // motion and side data: say so before the filters get to them
                // (TMVP of later pictures waits on this, not on filtering).
                // Rows can complete out of order — slices are independent and
                // run concurrently — so the frontier is the first incomplete
                // row, advanced under the picture lock.
                pic.publish_decoded_frontier(dec.frame.height);
                match &pic_arc.filter_pool {
                    _ if pic.on_device() => {}
                    Some(pool) => spawn_filter_task(pic_arc, pool),
                    None => {
                        let t_f = prof::at();
                        pic.run_filters(dec.frame, dec.info);
                        prof::add(&prof::FILTER, t_f);
                    }
                }
            }
            if end_of_slice_segment {
                // The segment's end state for a dependent successor.
                *seg.end_state.lock().unwrap() = Some((dec.cx.clone(), dec.qp_y));
                break;
            }
            // A one-CTB row: the row below starts as soon as this one ends.
            spawn_substream(pic_arc, seg_arc, sub + 1);
            ctb_addr_ts += 1;
            if ctb_addr_ts >= n_ctbs {
                return Err(Error::bitstream("slice segment runs past the picture"));
            }
            ctb_addr_rs = dec.info.ctb_ts_to_rs[ctb_addr_ts] as usize;
            let new_tile = dec.info.tile_id_ts[ctb_addr_ts] != dec.info.tile_id_ts[ctb_addr_ts - 1];
            let new_row =
                pps.entropy_coding_sync && ctb_addr_rs % wc == tile_col_start(ctb_addr_rs);
            if new_tile || new_row {
                // The next substream is another task's.
                break;
            }
            if dec.cabac.overrun() {
                return Err(Error::bitstream("slice data exhausted"));
            }
        }
        Ok(())
    })();
    pic.warnings.fetch_add(dec.warnings, Ordering::Relaxed);
    #[cfg(feature = "gpu")]
    if let (Some(d), Some(rec)) = (&pic.device, dec.recorder.take()) {
        d.keep(rec);
    }
    give_scratch(std::mem::take(&mut dec.mc));
    result
}

/// Hand substream `sub` of `seg` to the pool (or run it inline), once.
fn spawn_substream<S: Sample>(pic: &Arc<PicShared<S>>, seg: &Arc<Segment>, sub: usize) {
    let Some(flag) = seg.submitted.get(sub) else {
        return;
    };
    if flag.swap(true, Ordering::AcqRel) {
        return;
    }
    pic.tasks_submitted.fetch_add(1, Ordering::AcqRel);
    let pic_arc = pic.clone();
    let seg_arc = seg.clone();
    let last = sub + 1 == seg.substreams.len();
    let job = move || {
        // Whatever happens (including a panic), the task counts as finished
        // so the picture can complete.
        struct Done<'a, S: Sample>(&'a PicShared<S>, &'a Segment, bool);
        impl<S: Sample> Drop for Done<'_, S> {
            fn drop(&mut self) {
                if self.2 {
                    self.1.finished.store(true, Ordering::Release);
                }
                self.0.task_finished();
            }
        }
        let _done = Done(&pic_arc, &seg_arc, last);
        let r = run_substream(&pic_arc, &seg_arc, sub);
        if let Err(e) = r {
            if pic_arc.trace.cu || std::env::var_os("H26X_DEBUG").is_some() {
                eprintln!("substream error: poc={} sub={sub}: {e}", pic_arc.poc);
            }
            pic_arc.frame.progress.error.store(true, Ordering::Relaxed);
            pic_arc.warnings.fetch_add(1, Ordering::Relaxed);
            // The rows this substream would have queued never are: the gate
            // in `slice_nal` stops waiting for them on the lost-data verdict,
            // and tasks waiting on their CTBs fail once the picture is closed.
        }
    };
    #[cfg(test)]
    {
        let us = hang_hook::STALL_US.load(Ordering::Relaxed);
        if pic.hang_hooks && us > 0 {
            std::thread::sleep(std::time::Duration::from_micros(us));
        }
    }
    match &pic.pool {
        Some(pool) => pool.spawn(Box::new(job)),
        None => pic.inline_queue.lock().unwrap().push_back(Box::new(job)),
    }
    // Counted only once the job is in the queue. `slice_nal` reads `spawned`
    // to know the whole segment is queued before it queues the next one, and
    // that FIFO position is what puts a task's dependencies ahead of it.
    // Counting before the push let the main thread, woken by this notify,
    // queue every following segment ahead of this row while the worker was
    // preempted between the count and the push; every worker then blocked on
    // a CTB whose task sat at the back of the queue (WPP_C under load).
    seg.spawned.fetch_add(1, Ordering::AcqRel);
    {
        let _g = pic.lock.lock().unwrap();
        pic.cv.notify_all();
    }
}

/// Queue a task that runs the row filters for whatever rows are complete.
/// It waits for nothing, so its position in the pool's FIFO is harmless; it
/// counts as a task so the picture's tail runs after it.
fn spawn_filter_task<S: Sample>(pic: &Arc<PicShared<S>>, pool: &Arc<Pool>) {
    pic.tasks_submitted.fetch_add(1, Ordering::AcqRel);
    let pic_arc = pic.clone();
    pool.spawn(Box::new(move || {
        struct Done<'a, S: Sample>(&'a PicShared<S>);
        impl<S: Sample> Drop for Done<'_, S> {
            fn drop(&mut self) {
                self.0.task_finished();
            }
        }
        let _done = Done(&pic_arc);
        let t_f = prof::at();
        // SAFETY: the filters touch only rows the decoding tasks have
        // finished (row_ctbs), the same discipline as when a decoding task
        // runs them; the filter state is behind its mutex.
        let frame: &mut Frame<S> = unsafe { pic_arc.frame_mut() };
        let info: &PicInfo = unsafe { pic_arc.info() };
        pic_arc.run_filters(frame, info);
        prof::add(&prof::FILTER, t_f);
    }));
}

/// Inline mode: run queued tasks in order until none is left.
fn drain_inline<S: Sample>(pic: &PicShared<S>) {
    loop {
        let job = pic.inline_queue.lock().unwrap().pop_front();
        match job {
            Some(j) => j(),
            None => break,
        }
    }
}

/// The WPP synchronisation source for the first CTB of a row: the contexts
/// stored after the second CTB of the row above, if that CTB is in the same
/// slice and tile.
fn wpp_sync_source<S: Sample>(
    pic: &Arc<PicShared<S>>,
    info: &PicInfo,
    ctb_addr_rs: usize,
    slice_addr: u32,
) -> Result<Option<Contexts>> {
    let wc = info.wc;
    let row = ctb_addr_rs / wc;
    if row == 0 {
        return Ok(None);
    }
    let above_right = ctb_addr_rs + 1 - wc;
    if above_right / wc != row - 1 {
        return Ok(None);
    }
    // Availability needs the CTB decoded; wait for it (it precedes us).
    if info.ctb_tile[above_right] != info.ctb_tile[ctb_addr_rs] {
        return Ok(None);
    }
    PicShared::wait_ctb(pic, above_right)?;
    if info.ctb_slice_addr[above_right] != slice_addr {
        return Ok(None);
    }
    // SAFETY: written by the row above before it published that CTB.
    let col = tile_col_idx(&pic.pps, ctb_addr_rs % wc);
    Ok(unsafe { (*pic.wpp_ctx[(row - 1) * pic.wpp_cols + col].get()).clone() })
}

/// The tile column holding CTB column `rx`.
fn tile_col_idx(pps: &Pps, rx: usize) -> usize {
    let mut idx = 0;
    for (i, &b) in pps.col_bd.iter().enumerate().skip(1) {
        if (b as usize) <= rx {
            idx = i;
        }
    }
    idx
}

/// Wait for `seg` to run to its end (a dependent segment continues its
/// state); an error means it never will (lost data).
fn wait_segment<S: Sample>(pic: &Arc<PicShared<S>>, seg: &Arc<Segment>) -> Result<()> {
    if seg.finished.load(Ordering::Acquire) || !pic.parallel {
        return Ok(());
    }
    if PicShared::blocking_wait(pic, &WaitOn::Segment(seg.clone())) {
        Ok(())
    } else {
        Err(Error::bitstream(format!(
            "slice segment at CTB {} never ran to its end: nothing that could finish it can run (lost data)",
            seg.hdr.segment_address
        )))
    }
}

// ----------------------------------------------------------------------
// Row-pipelined loop filters
// ----------------------------------------------------------------------

/// Intra prediction reads the *unfiltered* samples of the row above, so a
/// CTB row may only be deblocked once the row below it is fully decoded. So
/// when CTB row `r` completes: row `r - 1` is deblocked (vertical edges then
/// horizontal — that settles row `r - 2`), row `r - 2` is SAO'd from the
/// deblocked copy, its borders are extended and its rows are published as
/// final for the pictures waiting on this one.
struct RowFilterState<S: Sample> {
    next_filter_row: usize,
    /// The deblocked source lines of the row being SAO'd (a CTB row plus a
    /// line above and below), and which picture rows they are.
    sao_src: Option<Box<Frame<S>>>,
    sao_band: SaoBand<S>,
    finished: bool,
    deblock_scratch: DeblockScratch,
}

impl<S: Sample> RowFilterState<S> {
    /// Some row just completed: act on every complete row in order.
    fn row_done(&mut self, pic: &PicShared<S>, frame: &mut Frame<S>, info: &PicInfo) {
        let wc = info.wc;
        while self.next_filter_row < info.hc
            && pic.row_ctbs[self.next_filter_row].load(Ordering::Acquire) >= wc
        {
            let r = self.next_filter_row;
            self.row_complete(pic, r, frame, info);
            self.next_filter_row += 1;
        }
    }

    fn row_span(pic: &PicShared<S>, r: usize, frame: &Frame<S>) -> (usize, usize) {
        let ctb = 1usize << pic.sps.log2_ctb_size;
        (r * ctb, ((r + 1) * ctb).min(frame.height))
    }

    fn row_complete(&mut self, pic: &PicShared<S>, r: usize, frame: &mut Frame<S>, info: &PicInfo) {
        let (_, y1) = Self::row_span(pic, r, frame);
        pic.frame.progress.set_decoded(y1 as i32);
        if r >= 1 {
            self.deblock_row(pic, r - 1, frame, info);
        }
        if r >= 2 {
            self.sao_and_publish(pic, r - 2, frame, info);
        }
    }

    fn deblock_row(&mut self, pic: &PicShared<S>, r: usize, frame: &mut Frame<S>, info: &PicInfo) {
        if !pic.deblock {
            return;
        }
        let (y0, y1) = Self::row_span(pic, r, frame);
        deblock_rows(
            &pic.dsp,
            &mut self.deblock_scratch,
            frame,
            info,
            &pic.pps,
            pic.sps.bit_depth_luma,
            pic.sps.bit_depth_chroma,
            y0 / 4,
            y1.div_ceil(4),
        );
    }

    fn sao_and_publish(
        &mut self,
        pic: &PicShared<S>,
        r: usize,
        frame: &mut Frame<S>,
        info: &PicInfo,
    ) {
        let (y0, y1) = Self::row_span(pic, r, frame);
        if pic.sao && pic.sps.sao_enabled {
            let ctb = 1usize << pic.sps.log2_ctb_size;
            // A band frame from the pool (recycled picture to picture: an
            // allocation per picture here was measurable in page faults).
            let frames = &pic.frames;
            let src = self.sao_src.get_or_insert_with(|| {
                Box::new(frames.take(
                    frame.width,
                    ctb + 4,
                    frame.chroma,
                    frame.bit_depth,
                    frame.bit_depth_chroma,
                ))
            });
            self.sao_band.fill(frame, src, ctb, r);
            sao_ctb_row(
                &pic.dsp,
                frame,
                src,
                &self.sao_band,
                info,
                &pic.sps,
                &pic.pps,
                r,
            );
        }
        frame.extend_rows(y0, y1);
        pic.frame.progress.set_done(y1 as i32);
    }

    /// End of picture: rows never completed count as complete; the last row
    /// is deblocked and the last two rows are finished.
    fn finish(&mut self, pic: &PicShared<S>, frame: &mut Frame<S>, info: &PicInfo) {
        if self.finished {
            return;
        }
        self.finished = true;
        for r in self.next_filter_row..info.hc {
            self.row_complete(pic, r, frame, info);
            self.next_filter_row = r + 1;
        }
        if info.hc > 0 {
            let last = info.hc - 1;
            self.deblock_row(pic, last, frame, info);
            if last >= 1 {
                self.sao_and_publish(pic, last - 1, frame, info);
            }
            self.sao_and_publish(pic, last, frame, info);
        }
        if let Some(src) = self.sao_src.take() {
            pic.frames.give(*src);
        }
    }
}

/// The tail of a picture: run once every task has finished — the last
/// filter rows, then completion.
fn finish_picture_tasks<S: Sample>(pic: &PicShared<S>) {
    #[cfg(feature = "gpu")]
    if let Some(d) = &pic.device {
        // SAFETY: all tasks are done; this is now the only accessor.
        let (frame, info) = unsafe { (pic.frame_mut(), &*pic.info()) };
        frame.poc = pic.poc;
        let shared = pic.frame.clone();
        let filters = crate::gpu::hevc::Filters {
            deblock: pic.deblock,
            sao: pic.sao && pic.sps.sao_enabled,
        };
        d.submit(
            frame,
            info,
            &pic.pps,
            filters,
            pic.frame.progress.error.load(Ordering::Relaxed),
            Box::new(move || shared.progress.finish()),
        );
        return;
    }
    let t = prof::at();
    // SAFETY: all tasks are done; this is now the only accessor.
    let frame: &mut Frame<S> = unsafe { pic.frame_mut() };
    let info: &PicInfo = unsafe { pic.info() };
    if frame.width != 0 {
        let mut f = pic.filters.lock().unwrap();
        f.finish(pic, frame, info);
    }
    // SAFETY: as above, no task is left to read the unfiltered copy.
    if let Some(m) = unsafe { (*pic.ibc.get()).take() } {
        pic.frames.give(m);
    }
    frame.poc = pic.poc;
    pic.frame.progress.finish();
    if prof::enabled() {
        prof::add(&prof::WAIT_TASKS, t);
        // Both are `Some` whenever this line runs: profiling was on when the
        // picture was created and when its first CTB was decoded, which is
        // the same flag read once per process.
        if let Some(created) = pic.created {
            let first = pic
                .first_ctb
                .lock()
                .unwrap()
                .map(|f| f.duration_since(created).as_micros())
                .unwrap_or(0);
            eprintln!(
                "pic poc={} created+{}us first-ctb, +{}us complete",
                pic.poc,
                first,
                created.elapsed().as_micros()
            );
        }
    }
}

// ----------------------------------------------------------------------
// The decoder (main thread)
// ----------------------------------------------------------------------

/// The picture currently being fed (main-thread view).
struct Current<S: Sample> {
    id: u64,
    pic_output: bool,
    shared: Arc<PicShared<S>>,
    /// The independent slice header in force (dependent segments copy it).
    independent: Option<Arc<SliceHeader>>,
    slice_count: u16,
    /// Buffers taken (first slice seen).
    buffers_ready: bool,
    /// What a card's own decoder will be given, instead of the segments.
    #[cfg(feature = "gpu")]
    fixed: Option<ForCard>,
}

/// A picture for a card's own decoder, while its slices come.
#[cfg(feature = "gpu")]
struct ForCard {
    nal_type: u8,
    set_bits: u32,
    set_from: u32,
    references: Vec<fixed::HevcReference>,
    sets: [Vec<u64>; 3],
    slices: fixed::Slices,
}

/// `H26X_TRACE_PS=1`: print every parsed SPS / PPS.
fn trace_ps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("H26X_TRACE_PS").is_some_and(|v| v == "1"))
}

/// The decoder for one sample type (see [`HevcDecoder`], which picks it).
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent state and switches of a decoder"
)]
pub(crate) struct HevcDecoderImpl<S: Sample> {
    vps: HashMap<u32, Vps>,
    sps: HashMap<u32, Sps>,
    pps: HashMap<u32, Pps>,
    dpb: Dpb<S>,
    cur: Option<Current<S>>,
    prev_tid0_poc: i32,
    first_in_sequence: bool,
    no_rasl_output: bool,
    skipping: bool,
    decode_index: u64,
    warnings: Arc<AtomicU64>,
    dsp: HevcDsp<S>,
    /// Substream tasks (FIFO, dependency order = submission order).
    tasks: Option<Arc<Pool>>,
    /// Row filter tasks (deblocking / SAO / publish); see `PicShared::filter_pool`.
    filter_tasks: Option<Arc<Pool>>,
    /// The last segment handed out (its rows are queued lazily by the rows
    /// above; the next segment waits until they are all queued so that FIFO
    /// order stays dependency order).
    last_segment: Option<(Arc<PicShared<S>>, Arc<Segment>)>,
    frames: FramePool<S>,
    deblock: bool,
    sao: bool,
    /// Scan/tile tables of the last picture's parameter sets, reused while
    /// the geometry (size, CTB size, tile boundaries) stays the same.
    geometry: Option<(GeoKey, Arc<Geometry>)>,
    /// Pictures started and possibly still decoding, oldest first: the
    /// caller's thread waits for the oldest before starting more than
    /// `max_in_flight` (back-pressure without blocking any worker).
    in_flight: std::collections::VecDeque<Arc<SharedFrame<S>>>,
    max_in_flight: usize,
    /// Output buffers, recycled through the pictures handed out.
    output_pool: crate::picture::OutputPool,
    /// Recycled per-picture side data.
    info_pool: PicInfoPool,
    /// The colour plane this decoder reconstructs when the active SPS has
    /// `separate_colour_plane_flag` (8.1.3: each plane is decoded "as if
    /// only a CVS with monochrome colour format with that particular value
    /// of `colour_plane_id` would be present"). [`HevcDecoder`] runs one of
    /// these per plane and joins their output; plane 0 is also the decoder
    /// of every stream without separate planes.
    plane: u32,
    /// The slice segments being fed belong to another colour plane (set by
    /// each independent segment, inherited by the dependent ones after it).
    other_plane: bool,
    /// That other plane's independent header, for parsing its dependent
    /// segments (whose headers carry no `colour_plane_id` of their own).
    other_independent: Option<Arc<SliceHeader>>,
    /// A picture has begun (`first_slice_segment_in_pic_flag`) whose slices
    /// of this decoder's colour plane have not: with separate planes only
    /// the first segment of the whole picture carries the flag, so this
    /// plane's first segment starts its picture without it.
    awaiting_plane: bool,
    /// Where the samples are made, if not here.
    #[cfg(feature = "gpu")]
    device: Option<Arc<crate::gpu::hevc::Engine>>,
    /// The card's own decoder that decodes the slices, if one does.
    #[cfg(feature = "gpu")]
    fixed: Option<Arc<fixed::Fixed>>,
    /// Test-only: created on a thread with `hang_hook::ARMED` set.
    #[cfg(test)]
    hang_hooks: bool,
}

/// What the geometry tables depend on.
#[derive(Clone, PartialEq, Eq)]
struct GeoKey {
    width: u32,
    height: u32,
    log2_ctb: u32,
    col_bd: Vec<u32>,
    row_bd: Vec<u32>,
}

impl<S: Sample> HevcDecoderImpl<S> {
    /// A decoder with `threads` workers; 0 or 1 decodes on the caller's thread.
    pub fn with_threads(threads: usize) -> Self {
        // Substream tasks block on their neighbours and references while
        // holding a worker, so run more workers than hardware threads; the
        // queue is unbounded (pictures in flight are what is bounded).
        let tasks = if threads > 1 {
            Some(Pool::new(threads * 2, usize::MAX))
        } else {
            None
        };
        // Filtering is roughly a fifth of the work and never blocks: a few
        // threads of their own keep it off the decoding tasks' critical path
        // without ever being starved by them.
        let filter_tasks = if threads > 1 {
            Some(Pool::new((threads / 4).max(1), usize::MAX))
        } else {
            None
        };
        HevcDecoderImpl {
            vps: HashMap::new(),
            sps: HashMap::new(),
            pps: HashMap::new(),
            dpb: Dpb::new(),
            cur: None,
            prev_tid0_poc: 0,
            first_in_sequence: true,
            no_rasl_output: true,
            skipping: false,
            decode_index: 0,
            warnings: Arc::new(AtomicU64::new(0)),
            dsp: HevcDsp::new(Cpu::detect_honouring_env()),
            tasks,
            filter_tasks,
            last_segment: None,
            frames: FramePool::new(),
            deblock: std::env::var_os("H26X_NO_DEBLOCK").is_none(),
            sao: std::env::var_os("H26X_NO_SAO").is_none(),
            geometry: None,
            in_flight: std::collections::VecDeque::new(),
            max_in_flight: std::env::var("H26X_INFLIGHT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(threads.clamp(2, 16)),
            output_pool: crate::picture::OutputPool::default(),
            info_pool: PicInfoPool::default(),
            plane: 0,
            other_plane: false,
            other_independent: None,
            awaiting_plane: false,
            #[cfg(feature = "gpu")]
            device: None,
            #[cfg(feature = "gpu")]
            fixed: None,
            #[cfg(test)]
            hang_hooks: hang_hook::ARMED.with(|a| a.get()),
        }
    }

    /// A decoder of colour plane `plane` (0..=2) of separate-colour-plane
    /// pictures; it ignores every slice of another plane, and plane 1 and 2
    /// decoders ignore every slice of a picture without separate planes.
    pub fn for_plane(threads: usize, plane: u32) -> Self {
        let mut d = Self::with_threads(threads);
        d.plane = plane;
        d
    }

    /// Non-fatal problems seen so far.
    pub fn warnings(&self) -> u64 {
        self.warnings.load(Ordering::Relaxed) + self.dpb.warnings
    }

    /// Feed one NAL unit (with its two header bytes, without start code).
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        let t = prof::at();
        let r = self.push_nal_inner(nal);
        prof::add(&prof::MAIN, t);
        r
    }

    fn push_nal_inner(&mut self, nal: &[u8]) -> Result<()> {
        let Some(hdr) = HevcNalHeader::parse(nal) else {
            return Err(Error::bitstream("bad NAL header"));
        };
        if hdr.layer_id != 0 {
            return Ok(());
        }
        match hdr.unit_type {
            nal_type::VPS => {
                let rbsp = unescape_rbsp(nal);
                let v = Vps::parse(&rbsp[2..])?;
                self.vps.insert(v.id, v);
            }
            nal_type::SPS => {
                let rbsp = unescape_rbsp(nal);
                let s = Sps::parse(&rbsp[2..])?;
                if trace_ps() {
                    eprintln!("{s:#?}");
                }
                #[cfg(feature = "gpu")]
                if self.device.is_some()
                    && let Some(what) = crate::gpu::hevc::unsupported_sps(&s)
                {
                    return Err(Error::unsupported(what));
                }
                self.sps.insert(s.id, s);
            }
            nal_type::PPS => {
                let rbsp = unescape_rbsp(nal);
                let p = Pps::parse(&rbsp[2..])?;
                if trace_ps() {
                    eprintln!("{p:#?}");
                }
                #[cfg(feature = "gpu")]
                if self.device.is_some()
                    && let Some(what) = crate::gpu::hevc::unsupported_pps(&p)
                {
                    return Err(Error::unsupported(what));
                }
                self.pps.insert(p.id, p);
            }
            nal_type::EOS | nal_type::EOB => {
                self.finish_picture();
                self.first_in_sequence = true;
            }
            nal_type::SEI_SUFFIX => {
                // A decoded picture hash for the picture being decoded.
                if super::hash::verify_enabled()
                    && let Some(cur) = &self.cur
                {
                    let rbsp = unescape_rbsp(nal);
                    let sps = &cur.shared.sps;
                    if let Some(mut h) = super::hash::parse_sei(&rbsp[2..], sps.chroma_format_idc) {
                        // Separate planes: the message hashes all three
                        // (D.3.20 counts components by chroma_format_idc);
                        // this decoder's monochrome picture is component
                        // `plane`, which the hash covers at BitDepthC for
                        // Cb and Cr. When that takes another sample width
                        // than the plane's own BitDepthY it cannot be
                        // compared, and is not.
                        let keep = if sps.separate_colour_plane {
                            let wide = |d: u32| d > 8;
                            let same_width = self.plane == 0
                                || wide(sps.bit_depth_chroma) == wide(sps.bit_depth_luma);
                            h = h.component(self.plane as usize);
                            same_width
                        } else {
                            true
                        };
                        if keep {
                            *cur.shared.frame.hash.lock().unwrap() = Some(h);
                        }
                    }
                }
            }
            nal_type::AUD | nal_type::SEI_PREFIX | nal_type::FD => {}
            t if nal_type::is_slice(t) => self.slice_nal(nal, hdr)?,
            _ => {}
        }
        Ok(())
    }

    /// End of stream: finish the current picture and drain the DPB.
    #[cfg_attr(
        not(feature = "gpu"),
        allow(clippy::unnecessary_wraps, reason = "only a device can fail here")
    )]
    pub fn flush(&mut self) -> Result<()> {
        self.finish_picture();
        self.dpb.flush();
        #[cfg(feature = "gpu")]
        if let Some(d) = &self.device {
            // A picture is complete once the device has it; then see
            // whether the device got through them all.
            for f in self.in_flight.drain(..) {
                f.progress.wait_complete();
            }
            d.finish()?;
        }
        #[cfg(feature = "gpu")]
        if let Some(d) = &self.fixed {
            for f in self.in_flight.drain(..) {
                f.progress.wait_complete();
            }
            d.check()?;
        }
        Ok(())
    }

    /// The next picture in output order, waiting for it to finish when
    /// `wait` (else only if it already has), and whether it is one colour
    /// plane of a separate-colour-plane picture.
    pub fn next_output(&mut self, wait: bool) -> Option<(Picture, bool)> {
        let front = self.dpb.output.front()?;
        if !wait && !front.frame.progress.is_complete() {
            return None;
        }
        #[cfg(feature = "gpu")]
        if !wait
            && let Some(d) = &front.frame.device
            && self.dpb.output.len() <= crate::gpu::BACKLOG
            && !d.arrived()
        {
            return None;
        }
        let out = self.dpb.output.pop_front()?;
        #[cfg(feature = "gpu")]
        if out.frame.device.is_some() {
            out.frame.progress.wait_complete();
            // `None` after a device failure, which `push_nal` and `flush`
            // report: there are no right pictures after it.
            let (pic, ok) = out.into_device_picture(&self.output_pool)?;
            if !ok {
                self.warnings.fetch_add(1, Ordering::Relaxed);
            }
            return Some((pic, false));
        }
        let plane = out.frame.wait_and_get().colour_plane;
        #[cfg(feature = "gpu")]
        if let Some(d) = &self.fixed {
            // As for a device.
            d.check().ok()?;
        }
        let (pic, ok) = out.into_picture(&self.output_pool);
        if !ok {
            self.warnings.fetch_add(1, Ordering::Relaxed);
        }
        Some((pic, plane))
    }

    fn slice_nal(&mut self, nal: &[u8], nh: HevcNalHeader) -> Result<()> {
        let (rbsp, removed) = unescape_rbsp_positions(nal);
        let first_flag = rbsp.get(2).is_some_and(|b| b & 0x80 != 0);
        if first_flag {
            self.finish_picture();
            self.skipping = false;
            self.awaiting_plane = true;
            self.other_plane = false;
        } else if self.cur.is_none() && !self.skipping && !self.awaiting_plane {
            self.warnings.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        if self.skipping && !first_flag {
            return Ok(());
        }
        let sps_map = &self.sps;
        let pps_map = &self.pps;
        let independent = if self.other_plane {
            self.other_independent.as_deref()
        } else {
            self.cur.as_ref().and_then(|c| c.independent.as_deref())
        };
        let (hdr, mut pps, sps) = SliceHeader::parse(
            &rbsp,
            nh,
            &|id| pps_map.get(&id).cloned(),
            &|id| sps_map.get(&id).cloned(),
            independent,
        )?;
        // Separate colour planes (8.1.3): only this decoder's plane is
        // decoded, as a monochrome picture; the first of its segments starts
        // the picture whether or not it is the picture's first segment.
        let starts = if sps.separate_colour_plane {
            if !hdr.dependent {
                self.other_plane = hdr.colour_plane_id != self.plane;
                if self.other_plane {
                    self.other_independent = Some(Arc::new(hdr.clone()));
                }
            }
            if self.other_plane {
                return Ok(());
            }
            self.awaiting_plane && hdr.segment_address == 0 && !hdr.dependent
        } else {
            if self.plane != 0 {
                return Ok(());
            }
            first_flag
        };
        if !starts && self.cur.is_none() {
            if !self.skipping {
                self.warnings.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        if starts {
            self.awaiting_plane = false;
            if let Some(what) = super::scc::unsupported(&sps, &pps) {
                return Err(Error::unsupported(what));
            }
            pps.resolve_tiles(&sps)?;
            self.start_picture(&hdr, sps, pps, nh);
            if self.skipping {
                return Ok(());
            }
        }
        let Some(cur) = self.cur.as_mut() else {
            return Ok(());
        };
        #[cfg(feature = "gpu")]
        if let Some(card) = &mut cur.fixed {
            card.slices.push(nal);
            return Ok(());
        }
        let pic = &cur.shared;
        // First slice: take the buffers (allocation happens here, on the
        // caller's thread, only when the pool has no spare frame).
        if !cur.buffers_ready {
            // SAFETY: nothing else touches the frame before progress > 0.
            let frame: &mut Frame<S> = unsafe { pic.frame_mut() };
            if frame.width == 0 {
                #[cfg(feature = "gpu")]
                let take = if pic.on_device() {
                    FramePool::take_motion_only
                } else {
                    FramePool::take
                };
                #[cfg(not(feature = "gpu"))]
                let take = FramePool::take;
                let mut f = take(
                    &self.frames,
                    pic.sps.width as usize,
                    pic.sps.height as usize,
                    pic.sps.chroma_format(),
                    pic.sps.bit_depth_luma,
                    pic.sps.bit_depth_chroma,
                );
                f.poc = pic.poc;
                f.colour_plane = pic.sps.separate_colour_plane;
                *frame = f;
            }
            if pic.pps.curr_pic_ref() {
                let m = self.frames.take(
                    pic.sps.width as usize,
                    pic.sps.height as usize,
                    pic.sps.chroma_format(),
                    pic.sps.bit_depth_luma,
                    pic.sps.bit_depth_chroma,
                );
                // SAFETY: no task of the picture runs yet.
                unsafe { *pic.ibc.get() = Some(m) };
            }
            cur.buffers_ready = true;
        }
        // Slice bookkeeping (main thread, before any task of it runs).
        let ind: Arc<SliceHeader> = if hdr.dependent {
            if let Some(i) = &cur.independent {
                i.clone()
            } else {
                self.warnings.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        } else {
            let a = Arc::new(hdr.clone());
            cur.independent = Some(a.clone());
            let idx = cur.slice_count as usize;
            cur.slice_count += 1;
            // SAFETY: the slot is written before any task reads it.
            let info: &mut PicInfo = unsafe { pic.info() };
            if idx < info.slices.len() {
                info.slices[idx] = SliceFilterParams {
                    deblocking_disabled: hdr.deblocking_disabled,
                    beta_offset: hdr.beta_offset,
                    tc_offset: hdr.tc_offset,
                    loop_filter_across_slices: hdr.loop_filter_across_slices,
                    cb_qp_offset: pic.pps.cb_qp_offset,
                    cr_qp_offset: pic.pps.cr_qp_offset,
                };
            }
            a
        };
        let slice_idx = cur.slice_count.saturating_sub(1);
        // Substream offsets in the unescaped data.
        let data_start_unesc = (hdr.data_bit_offset / 8) as usize;
        let data_start_esc = escaped_offset(data_start_unesc, &removed);
        let mut substreams: Vec<usize> = vec![data_start_unesc.min(rbsp.len())];
        for &ep in &hdr.entry_points {
            let esc = data_start_esc + ep as usize;
            substreams.push(unescaped_offset(esc, &removed).min(rbsp.len()));
        }
        let n_sub = substreams.len();
        // Where each substream starts (6.5: substream k > 0 begins at the
        // k-th tile / WPP-row boundary after the segment start).
        let mut starts: Vec<(usize, bool)> = Vec::with_capacity(n_sub);
        {
            // SAFETY: geometry tables are read-only.
            let info: &PicInfo = unsafe { pic.info() };
            let wc = info.wc;
            let n_ctbs = wc * info.hc;
            let pps = &pic.pps;
            let tile_col_start = |rs: usize| -> usize {
                let rx = rs % wc;
                let mut start = 0;
                for &b in &pps.col_bd {
                    if (b as usize) <= rx {
                        start = b as usize;
                    }
                }
                start
            };
            let seg_start_rs = (hdr.segment_address as usize).min(n_ctbs.saturating_sub(1));
            starts.push((seg_start_rs, true));
            let mut ts = info.ctb_rs_to_ts[seg_start_rs] as usize + 1;
            while starts.len() < n_sub && ts < n_ctbs {
                let rs = info.ctb_ts_to_rs[ts] as usize;
                let new_tile = info.tile_id_ts[ts] != info.tile_id_ts[ts - 1];
                let new_row = pps.entropy_coding_sync && rs % wc == tile_col_start(rs);
                if new_tile || new_row {
                    starts.push((rs, new_tile));
                }
                ts += 1;
            }
        }
        let n_sub = starts.len().min(n_sub);
        let seg = Arc::new(Segment {
            hdr,
            ind,
            rbsp: Arc::new(rbsp),
            substreams,
            starts,
            submitted: (0..n_sub).map(|_| AtomicBool::new(false)).collect(),
            spawned: AtomicUsize::new(0),
            slice_idx,
            end_state: Mutex::new(None),
            finished: AtomicBool::new(false),
            #[cfg(feature = "gpu")]
            arrival: pic.segments.lock().unwrap().len(),
        });
        pic.segments.lock().unwrap().push(seg.clone());
        // FIFO gate: everything of the previous segment must be queued before
        // anything of this one (a task only waits on earlier queue entries).
        if let Some((prev_pic, prev_seg)) = self.last_segment.take() {
            let n = prev_seg.substreams.len().min(prev_seg.starts.len());
            if prev_seg.spawned.load(Ordering::Acquire) < n {
                let mut g = prev_pic.lock.lock().unwrap();
                let mut stuck_since: Option<crate::platform::Stamp> = None;
                while prev_seg.spawned.load(Ordering::Acquire) < n {
                    // If its rows can no longer be spawned (lost data), stop
                    // waiting once the picture is finished.
                    if prev_pic.frame.progress.is_complete() {
                        break;
                    }
                    // Its rows are queued by the rows above as those decode.
                    // When every task of the picture is finished or blocked
                    // (or every worker is) and nothing any blocked task waits
                    // for can be produced, they never will be — and the
                    // picture cannot be closed from here, so its blocked tasks
                    // cannot even fail. Stop waiting: the picture completes
                    // without those rows, its blocked tasks fail once it is
                    // closed, and the failures are counted.
                    let all_blocked = prev_pic.tasks_finished.load(Ordering::Acquire)
                        + prev_pic.tasks_waiting.load(Ordering::Acquire)
                        >= prev_pic.tasks_submitted.load(Ordering::Acquire);
                    let nothing_runs = self.tasks.as_ref().is_some_and(|p| {
                        (all_blocked || p.blocked() >= p.threads()) && !p.any_wait_satisfiable()
                    });
                    if nothing_runs {
                        let since = *stuck_since.get_or_insert_with(crate::platform::Stamp::now);
                        if since.elapsed() > std::time::Duration::from_millis(200) {
                            break;
                        }
                    } else {
                        stuck_since = None;
                    }
                    let (g2, _) = prev_pic
                        .cv
                        .wait_timeout(g, std::time::Duration::from_millis(5))
                        .unwrap();
                    g = g2;
                }
            }
        }
        // Submit the first substream and every tile start now; WPP rows are
        // submitted by the row above once it is two CTBs in.
        for sub in 0..n_sub {
            if sub == 0 || seg.starts[sub].1 {
                spawn_substream(&cur.shared, &seg, sub);
            }
        }
        if self.tasks.is_none() {
            drain_inline(&cur.shared);
        }
        self.last_segment = Some((cur.shared.clone(), seg));
        Ok(())
    }

    fn start_picture(&mut self, hdr: &SliceHeader, sps: Sps, pps: Pps, nh: HevcNalHeader) {
        let t = nh.unit_type;
        let irap = nal_type::is_irap(t);
        if irap {
            self.no_rasl_output =
                nal_type::is_idr(t) || nal_type::is_bla(t) || self.first_in_sequence;
        }
        if nal_type::is_rasl(t) && self.no_rasl_output {
            self.skipping = true;
            return;
        }
        // POC (8.3.1).
        let max_poc_lsb = sps.max_poc_lsb();
        let lsb = hdr.poc_lsb as i32;
        let msb = if irap && self.no_rasl_output {
            0
        } else {
            let prev_lsb = self.prev_tid0_poc & (max_poc_lsb - 1);
            let prev_msb = self.prev_tid0_poc - prev_lsb;
            if lsb < prev_lsb && (prev_lsb - lsb) >= max_poc_lsb / 2 {
                prev_msb + max_poc_lsb
            } else if lsb > prev_lsb && (lsb - prev_lsb) > max_poc_lsb / 2 {
                prev_msb - max_poc_lsb
            } else {
                prev_msb
            }
        };
        let poc = msb + lsb;
        if nh.temporal_id == 0
            && !nal_type::is_rasl(t)
            && !nal_type::is_radl(t)
            && !nal_type::is_sub_layer_non_ref(t)
        {
            self.prev_tid0_poc = poc;
        }
        let first_pic = self.decode_index == 0;
        self.first_in_sequence = false;

        self.dpb.configure(&sps);
        let chroma = sps.chroma_format();
        let crop = sps.conf_win;
        let idr = nal_type::is_idr(t);
        let mut sets = self.dpb.apply_rps(
            hdr,
            &sps,
            poc,
            idr,
            chroma,
            sps.bit_depth_luma,
            sps.bit_depth_chroma,
            self.decode_index,
            crop,
        );
        #[cfg(feature = "gpu")]
        let fixed = self.fixed.is_some().then(|| {
            let known = |p: &&DpbPic<S>| p.is_ref && !p.generated;
            let ids = |of: &[super::dpb::RefEntry<S>]| of.iter().map(|e| e.frame.id).collect();
            ForCard {
                nal_type: t,
                set_bits: hdr.st_rps_bits,
                set_from: hdr.st_rps_from,
                references: (self.dpb.pics.iter().filter(known))
                    .map(|p| fixed::HevcReference {
                        id: p.frame.id,
                        poc: p.poc,
                        long_term: p.long_term,
                    })
                    .collect(),
                sets: [
                    ids(&sets.st_curr_before),
                    ids(&sets.st_curr_after),
                    ids(&sets.lt_curr),
                ],
                slices: fixed::Slices::default(),
            }
        });
        let two_versions = pps.two_versions_of_curr_dec_pic(&sps);
        if irap && self.no_rasl_output && !first_pic {
            let no_output = if t == nal_type::CRA {
                true
            } else {
                hdr.no_output_of_prior_pics
            };
            self.dpb.before_decode(true, no_output, two_versions);
        } else {
            self.dpb.before_decode(false, false, two_versions);
        }
        if pps.curr_pic_ref() {
            // The current picture in its own reference lists (8.3.4),
            // marked long-term while it is decoded (8.1.3). Its samples are
            // read from `PicShared::ibc`, never through this entry's frame,
            // which only stands in for it.
            sets.curr_pic = Some(super::dpb::RefEntry {
                frame: Arc::new(SharedFrame::new(Frame::empty(), poc, 0, true)),
                poc,
                long_term: true,
                cur: true,
            });
        }
        let pic_output = hdr.pic_output;

        // Back-pressure: no more than max_in_flight pictures decoding.
        while self.in_flight.len() >= self.max_in_flight {
            if let Some(f) = self.in_flight.pop_front() {
                f.progress.wait_complete();
            }
        }
        self.in_flight.retain(|f| !f.progress.is_complete());
        let id = self.dpb.alloc_id();
        #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
        let mut shared_frame = SharedFrame::with_pool(Frame::empty(), poc, id, self.frames.clone());
        #[cfg(feature = "gpu")]
        let device = self.device.as_ref().map(|engine| {
            use crate::gpu::hevc::{DeviceFrame, DevicePicture};
            let own = shared_frame.device.insert(DeviceFrame::new(engine));
            let refs = [&sets.st_curr_before, &sets.st_curr_after, &sets.lt_curr];
            let refs = refs.into_iter().flatten();
            let refs = refs.map(|e| (e.frame.id, e.frame.device.as_ref()));
            DevicePicture::new(engine, own, &sps, pic_output.then_some(crop), refs)
        });
        let shared_frame = Arc::new(shared_frame);
        self.in_flight.push_back(shared_frame.clone());
        self.dpb.insert_current(DpbPic {
            frame: shared_frame.clone(),
            poc,
            is_ref: true,
            long_term: false,
            needed_for_output: false,
            latency: 0,
            decode_index: self.decode_index,
            crop,
            generated: false,
        });
        let scaling = if sps.scaling_list_enabled {
            Some(match (&pps.scaling_list, &sps.scaling_list) {
                (Some(p), _) => p.clone(),
                (None, Some(s)) => s.clone(),
                (None, None) => ScalingList::default_lists(),
            })
        } else {
            None
        };
        let key = GeoKey {
            width: sps.width,
            height: sps.height,
            log2_ctb: sps.log2_ctb_size,
            col_bd: pps.col_bd.clone(),
            row_bd: pps.row_bd.clone(),
        };
        let geo = match &self.geometry {
            Some((k, g)) if *k == key => g.clone(),
            _ => {
                let g = Arc::new(Geometry::new(&sps, &pps));
                self.geometry = Some((key, g.clone()));
                g
            }
        };
        let info = self.info_pool.take(geo);
        let sps_wide = sps.wide_pipeline();
        let nc = info.wc * info.hc;
        let hc = info.hc;
        let wc = info.wc;
        let wpp_cols = pps.col_bd.len().saturating_sub(1).max(1);
        let pic = Arc::new(PicShared {
            frame: shared_frame,
            info: UnsafeCell::new(info),
            info_pool: self.info_pool.clone(),
            sps,
            pps,
            poc,
            sets,
            scaling,
            // The wide pipeline runs its own scalar kernels for residuals
            // and motion compensation; the loop filters it shares take the
            // scalar table too — the SIMD u16 kernels are proven at 8–12
            // bits by the rung sweep, not at 16.
            dsp: if sps_wide {
                HevcDsp::scalar()
            } else {
                self.dsp
            },
            ctb_done: (0..nc).map(|_| AtomicBool::new(false)).collect(),
            done_count: AtomicUsize::new(0),
            tasks_submitted: AtomicUsize::new(0),
            tasks_finished: AtomicUsize::new(0),
            tasks_waiting: AtomicUsize::new(0),
            parallel: self.tasks.is_some(),
            closed: AtomicBool::new(false),
            lost: AtomicBool::new(false),
            tail_done: AtomicBool::new(false),
            wpp_cols,
            wpp_ctx: (0..hc * wpp_cols).map(|_| UnsafeCell::new(None)).collect(),
            segments: Mutex::new(Vec::new()),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            row_ctbs: (0..hc).map(|_| AtomicUsize::new(0)).collect(),
            wc,
            decoded_rows: AtomicUsize::new(0),
            pool: self.tasks.clone(),
            filter_pool: self.filter_tasks.clone(),
            inline_queue: Mutex::new(std::collections::VecDeque::new()),
            filters: Mutex::new(RowFilterState {
                next_filter_row: 0,
                sao_src: None,
                sao_band: SaoBand::new(),
                finished: false,
                deblock_scratch: DeblockScratch::default(),
            }),
            filter_pending: AtomicBool::new(false),
            frames: self.frames.clone(),
            ibc: UnsafeCell::new(None),
            deblock: self.deblock,
            sao: self.sao,
            trace: TraceCfg::from_env(),
            warnings: self.warnings.clone(),
            #[cfg(feature = "gpu")]
            device,
            created: prof::at(),
            first_ctb: Mutex::new(None),
            #[cfg(test)]
            hang_hooks: self.hang_hooks,
        });
        self.cur = Some(Current {
            id,
            pic_output,
            shared: pic,
            independent: None,
            slice_count: 0,
            buffers_ready: false,
            #[cfg(feature = "gpu")]
            fixed,
        });
        self.decode_index += 1;
    }

    fn finish_picture(&mut self) {
        let Some(cur) = self.cur.take() else { return };
        #[cfg(feature = "gpu")]
        if let Some(card) = &cur.fixed {
            self.give_card(&cur.shared, card);
            self.dpb.finish_current(cur.id, cur.pic_output);
            return;
        }
        {
            let _g = cur.shared.lock.lock().unwrap();
            cur.shared.closed.store(true, Ordering::Release);
            cur.shared.cv.notify_all();
        }
        // If every task has already run, the tail is ours to trigger; hand
        // it to the pool so this thread stays light (inline mode runs it here).
        if cur.shared.all_done() && !cur.shared.tail_done.load(Ordering::Acquire) {
            match &self.tasks {
                Some(pool) => {
                    let p = cur.shared.clone();
                    pool.submit(Box::new(move || p.maybe_finish()));
                }
                None => cur.shared.maybe_finish(),
            }
        }
        self.dpb.finish_current(cur.id, cur.pic_output);
    }
}

#[cfg(feature = "gpu")]
impl<S: Sample> HevcDecoderImpl<S> {
    /// Gives a picture to the card's own decoder. Its samples are fetched by a
    /// worker.
    fn give_card(&self, pic: &Arc<PicShared<S>>, of: &ForCard) {
        let Some(fixed) = self.fixed.clone() else {
            return;
        };
        let [before, after, long_term] = &of.sets;
        let decoding = fixed.card.hevc(&fixed::HevcPicture {
            id: pic.frame.id,
            sps: &pic.sps,
            pps: &pic.pps,
            scaling: pic.scaling.as_ref(),
            irap: nal_type::is_irap(of.nal_type),
            idr: nal_type::is_idr(of.nal_type),
            reference: !nal_type::is_sub_layer_non_ref(of.nal_type),
            set_bits: of.set_bits,
            set_from: of.set_from,
            poc: pic.poc,
            references: &of.references,
            sets: [before, after, long_term],
            slices: &of.slices,
        });
        let pic = pic.clone();
        let fetch = move || {
            let sps = &pic.sps;
            let mut f = pic.frames.take(
                sps.width as usize,
                sps.height as usize,
                sps.chroma_format(),
                sps.bit_depth_luma,
                sps.bit_depth_chroma,
            );
            f.poc = pic.poc;
            let shift = 16 - sps.bit_depth_luma;
            let damaged = fixed.finish(decoding, |s| {
                for (plane, from, turns) in [
                    (&mut f.y, s.luma, (0, 1)),
                    (&mut f.cb, s.chroma, (0, 2)),
                    (&mut f.cr, s.chroma, (1, 2)),
                ] {
                    let size = (plane.width, plane.height);
                    let (origin, across) = (plane.offset(0, 0), plane.stride);
                    let to = &mut plane.data;
                    fixed::copy_rows(from, s.stride, turns, to, size, shift, |y| {
                        origin + y * across
                    });
                }
            });
            if damaged == Some(true) {
                pic.warnings.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: nobody reads it before it is finished, or writes it.
            unsafe { *pic.frame_mut() = f };
            pic.frame.progress.finish();
        };
        match &self.tasks {
            Some(pool) => pool.submit(Box::new(fetch)),
            None => fetch(),
        }
    }
}

impl<S: Sample> Drop for HevcDecoderImpl<S> {
    fn drop(&mut self) {
        self.finish_picture();
        if let Some(p) = &self.tasks {
            p.wait_idle();
        }
        if let Some(p) = &self.filter_tasks {
            p.wait_idle();
        }
        prof::report();
    }
}

// ----------------------------------------------------------------------
// The public decoder: picks the sample type from the SPS
// ----------------------------------------------------------------------

/// A native HEVC (H.265) decoder — every single-layer profile (Main through
/// the format range and screen content coding extensions), and the base
/// layer of a multi-layer stream.
///
/// Threaded at picture level (frame threading with row-progress dependency
/// tracking) and within pictures (WPP rows, tiles and slice segments as
/// wavefront tasks). The caller's thread only parses headers and manages
/// the DPB, so `push_nal` returns quickly; [`HevcDecoder::next_picture`]
/// hands back pictures in output order, waiting for each to finish, and
/// [`HevcDecoder::try_next_picture`] does not wait.
///
/// 8-bit streams decode into 8-bit planes, higher bit depths into 16-bit
/// planes: the implementation is chosen when the first SPS arrives (and
/// re-chosen, after draining, should a later SPS change the bit depth).
///
/// Pictures coded as three separate colour planes are decoded as the
/// standard describes them (8.1.3): three monochrome decodes, one per
/// `colour_plane_id`, each by its own implementation, joined into one 4:4:4
/// picture on output.
pub struct HevcDecoder {
    threads: usize,
    /// Where the samples are made, if not here.
    #[cfg(feature = "gpu")]
    device: Option<Arc<crate::gpu::hevc::Engine>>,
    /// The card's own decoder that decodes the slices, if one does.
    #[cfg(feature = "gpu")]
    fixed: Option<Arc<fixed::Fixed>>,
    inner: Option<Inner>,
    /// The decoders of colour planes 1 and 2, once an SPS with
    /// `separate_colour_plane_flag` has been seen (`inner` decodes plane 0).
    planes: Option<Box<[Inner; 2]>>,
    /// A plane-0 picture waiting for its other two planes to finish.
    held: Option<Picture>,
    /// The latest VPS / SPS / PPS NAL units per id, replayed into the plane
    /// decoders when they are created.
    param_sets: HashMap<(u8, u32), Vec<u8>>,
    /// NAL units seen before the sample type was known (VPS/SEI/...),
    /// replayed into the implementation once it exists.
    pending: Vec<Vec<u8>>,
    /// Output left over from an implementation replaced mid-stream.
    leftover: std::collections::VecDeque<Picture>,
    warnings_before: u64,
}

enum Inner {
    U8(HevcDecoderImpl<u8>),
    U16(HevcDecoderImpl<u16>),
}

macro_rules! with_inner {
    ($self:expr, $d:ident => $body:expr) => {
        match $self {
            Inner::U8($d) => $body,
            Inner::U16($d) => $body,
        }
    };
}

impl Inner {
    fn new(u8: bool, threads: usize, plane: u32) -> Inner {
        if u8 {
            Inner::U8(HevcDecoderImpl::for_plane(threads, plane))
        } else {
            Inner::U16(HevcDecoderImpl::for_plane(threads, plane))
        }
    }
}

impl Default for HevcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// The id of a parameter set NAL unit (VPS: 4 bits; SPS: after the
/// `profile_tier_level`; PPS: the first ue(v)), for keeping the latest of each.
fn param_set_key(nal: &[u8], unit_type: u8) -> Option<(u8, u32)> {
    let rbsp = unescape_rbsp(nal);
    let body = rbsp.get(2..)?;
    let id = match unit_type {
        nal_type::VPS => u32::from(body.first()? >> 4),
        nal_type::SPS => Sps::parse(body).ok()?.id,
        _ => crate::bitreader::BitReader::new(body).ue(),
    };
    Some((unit_type, id))
}

impl HevcDecoder {
    /// A decoder with one worker per hardware thread (capped), or as
    /// `H26X_THREADS` says.
    pub fn new() -> Self {
        let n = std::env::var("H26X_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(default_threads);
        Self::with_threads(n)
    }

    /// A decoder with `threads` workers; 0 or 1 decodes on the caller's thread.
    #[must_use]
    pub fn with_threads(threads: usize) -> Self {
        HevcDecoder {
            threads,
            #[cfg(feature = "gpu")]
            device: None,
            #[cfg(feature = "gpu")]
            fixed: None,
            inner: None,
            planes: None,
            held: None,
            param_sets: HashMap::new(),
            pending: Vec::new(),
            leftover: std::collections::VecDeque::new(),
            warnings_before: 0,
        }
    }

    /// A decoder that parses with `threads` workers (0 or 1: on the caller's
    /// thread) and makes the samples on `device`: the same pictures as
    /// [`Self::with_threads`], sample for sample.
    ///
    /// 8 to 12 bits, every chroma format. A stream that needs more bits,
    /// extended precision, separate colour planes, palette mode, prediction
    /// from the current picture or the adaptive colour transform is refused
    /// with [`Error::Unsupported`] at the parameter set that says so, before
    /// a picture that uses it comes out. When the device fails, `push_nal`
    /// and `flush` return [`Error::Device`] from then on, and no more
    /// pictures come out.
    #[cfg(feature = "gpu")]
    #[must_use]
    pub fn with_device(threads: usize, device: Box<dyn crate::gpu::device::Device>) -> Self {
        let mut d = Self::with_threads(threads);
        d.device = Some(crate::gpu::hevc::Engine::new(device));
        d
    }

    /// A decoder whose slices `card` decodes: the same pictures as
    /// [`Self::with_threads`], from the same calls. A stream that the card
    /// refuses gives [`Error::Unsupported`] at its SPS. Failures are told as
    /// [`Self::with_device`]'s are.
    #[cfg(feature = "gpu")]
    #[must_use]
    pub fn with_fixed_function(card: Box<dyn fixed::FixedFunction>) -> Self {
        let mut d = Self::with_threads(fixed::AHEAD);
        d.fixed = Some(fixed::Fixed::new(card));
        d
    }

    /// What the device has been asked to do so far, when there is one.
    #[cfg(feature = "gpu")]
    #[must_use]
    pub fn device_stats(&self) -> Option<crate::gpu::hevc::HevcDeviceStats> {
        self.device.as_ref().map(|d| d.stats())
    }

    /// Test-only: the first CTB, in decoding order, that the picture being
    /// fed still lacks (raster address). For a decoder without threads.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn first_missing_ctb(&self) -> Option<usize> {
        with_inner!(self.inner.as_ref()?, d => {
            let pic = &d.cur.as_ref()?.shared;
            // SAFETY: the scan tables never change.
            let order = unsafe { &pic.info().geo.ctb_ts_to_rs };
            order
                .iter()
                .map(|&rs| rs as usize)
                .find(|&rs| !pic.ctb_done[rs].load(Ordering::Acquire))
        })
    }

    /// The error of a device that has failed.
    #[cfg_attr(
        not(feature = "gpu"),
        allow(
            clippy::unused_self,
            clippy::unnecessary_wraps,
            reason = "only a device can fail here"
        )
    )]
    fn device_error(&self) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(e) = self.device.as_ref().and_then(|d| d.error()) {
            return Err(e.into());
        }
        #[cfg(feature = "gpu")]
        if let Some(d) = &self.fixed {
            d.check()?;
        }
        Ok(())
    }

    fn new_inner(&self, u8: bool, plane: u32) -> Inner {
        #[cfg_attr(not(feature = "gpu"), allow(unused_mut))]
        let mut inner = Inner::new(u8, self.threads, plane);
        #[cfg(feature = "gpu")]
        with_inner!(&mut inner, d => {
            d.device.clone_from(&self.device);
            d.fixed.clone_from(&self.fixed);
        });
        inner
    }

    /// Non-fatal problems seen so far.
    #[must_use]
    pub fn warnings(&self) -> u64 {
        let planes: u64 = self
            .planes
            .iter()
            .flat_map(|p| p.iter())
            .map(|i| with_inner!(i, d => d.warnings()))
            .sum();
        self.warnings_before
            + planes
            + self
                .inner
                .as_ref()
                .map_or(0, |i| with_inner!(i, d => d.warnings()))
    }

    /// Feed Annex-B data (any number of NAL units with start codes).
    ///
    /// # Errors
    ///
    /// [`Error::Bitstream`] if a NAL unit is malformed or refers to a parameter set
    /// that has not come, [`Error::Unsupported`] if the stream uses what this
    /// decoder does not have.
    /// `Error::Device` once a device that makes the samples has failed.
    pub fn push_annexb(&mut self, data: &[u8]) -> Result<()> {
        for nal in annexb_nals(data) {
            self.push_nal(nal)?;
        }
        Ok(())
    }

    /// Feed one NAL unit (with its two header bytes, without start code).
    ///
    /// # Errors
    ///
    /// [`Error::Bitstream`] if a NAL unit is malformed or refers to a parameter set
    /// that has not come, [`Error::Unsupported`] if the stream uses what this
    /// decoder does not have.
    /// `Error::Device` once a device that makes the samples has failed.
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        let Some(hdr) = HevcNalHeader::parse(nal) else {
            return Err(Error::bitstream("bad NAL header"));
        };
        // Multi-layer streams (MV-HEVC, SHVC: Annexes F to H): this is a
        // single-layer decoder, which decodes the base layer and discards
        // every NAL unit of a layer above it (F.8.1, the decoding of the
        // base layer by a decoder conforming to Annex A ignores
        // nuh_layer_id > 0). A stream whose base layer is external
        // (vps_base_layer_internal_flag 0: a hybrid H.264 base) has no
        // picture of its own to output.
        if hdr.layer_id != 0 {
            return Ok(());
        }
        self.device_error()?;
        let mut separate = false;
        if hdr.unit_type == nal_type::SPS && hdr.layer_id == 0 {
            let rbsp = unescape_rbsp(nal);
            let sps = Sps::parse(&rbsp[2..])?;
            #[cfg(feature = "gpu")]
            if self.device.is_some()
                && let Some(what) = crate::gpu::hevc::unsupported_sps(&sps)
            {
                return Err(Error::unsupported(what));
            }
            #[cfg(feature = "gpu")]
            if let Some(d) = &self.fixed
                && let Some(why) = d.card.refuses_hevc(&sps)
            {
                return Err(Error::unsupported(why));
            }
            separate = sps.separate_colour_plane;
            let want_u8 = sps.bit_depth_luma == 8 && sps.bit_depth_chroma == 8;
            let matches = match &self.inner {
                None => false,
                Some(Inner::U8(_)) => want_u8,
                Some(Inner::U16(_)) => !want_u8,
            };
            if !matches {
                // Drain what the previous implementation still owes, then
                // switch. (Only the very first SPS normally gets here.)
                if self.inner.is_some() {
                    self.flush()?;
                    while let Some(p) = self.next_joined(true) {
                        self.leftover.push_back(p);
                    }
                    let total = self.warnings();
                    self.inner = None;
                    self.planes = None;
                    self.warnings_before = total;
                }
                let mut inner = self.new_inner(want_u8, 0);
                for p in std::mem::take(&mut self.pending) {
                    let _ = with_inner!(&mut inner, d => d.push_nal(&p));
                }
                self.inner = Some(inner);
            }
        }
        if hdr.layer_id == 0
            && matches!(hdr.unit_type, nal_type::VPS | nal_type::SPS | nal_type::PPS)
            && let Some(k) = param_set_key(nal, hdr.unit_type)
        {
            self.param_sets.insert(k, nal.to_vec());
        }
        if separate && self.planes.is_none() {
            let is_u8 = matches!(self.inner, Some(Inner::U8(_)));
            let mut planes = Box::new([self.new_inner(is_u8, 1), self.new_inner(is_u8, 2)]);
            // Everything a plane decoder needs from before it existed is
            // the parameter sets, this SPS among them. VPSs first, then
            // SPSs, then PPSs (a PPS is parsed against nothing, but keep
            // the order the stream had to have).
            let mut sets: Vec<_> = self.param_sets.iter().collect();
            sets.sort_by_key(|(k, _)| **k);
            for p in &mut planes {
                for (_, n) in &sets {
                    let _ = with_inner!(p, d => d.push_nal(n));
                }
            }
            self.planes = Some(planes);
            // This SPS went to the plane decoders with the replay.
            return match &mut self.inner {
                Some(inner) => with_inner!(inner, d => d.push_nal(nal)),
                None => Ok(()),
            };
        }
        if let Some(planes) = &mut self.planes {
            for p in planes.iter_mut() {
                with_inner!(p, d => d.push_nal(nal))?;
            }
        }
        if let Some(inner) = &mut self.inner {
            with_inner!(inner, d => d.push_nal(nal))
        } else {
            // Parameter sets and the like before the first SPS: keep them
            // for the implementation; slices without an SPS are an error.
            if nal_type::is_slice(hdr.unit_type) {
                return Err(Error::bitstream("slice before any SPS"));
            }
            self.pending.push(nal.to_vec());
            Ok(())
        }
    }

    /// End of stream: finish the current picture and drain the DPB.
    ///
    /// # Errors
    ///
    /// `Error::Device` if a device that makes the samples has failed; never
    /// without one.
    pub fn flush(&mut self) -> Result<()> {
        if let Some(planes) = &mut self.planes {
            for p in planes.iter_mut() {
                with_inner!(p, d => d.flush())?;
            }
        }
        match &mut self.inner {
            Some(inner) => with_inner!(inner, d => d.flush()),
            None => Ok(()),
        }
    }

    /// The next picture in output order, if any (waits for it to finish).
    pub fn next_picture(&mut self) -> Option<Picture> {
        if let Some(p) = self.leftover.pop_front() {
            return Some(p);
        }
        self.next_joined(true)
    }

    /// The next picture in output order if it is already finished.
    pub fn try_next_picture(&mut self) -> Option<Picture> {
        if let Some(p) = self.leftover.pop_front() {
            return Some(p);
        }
        self.next_joined(false)
    }

    /// The next picture of the implementation(s): a picture of plane 0, and
    /// when it is one colour plane of a separate-plane picture, the matching
    /// pictures of planes 1 and 2 joined to it.
    fn next_joined(&mut self, wait: bool) -> Option<Picture> {
        let (p0, separate) = match self.held.take() {
            Some(p) => (p, true),
            None => with_inner!(self.inner.as_mut()?, d => d.next_output(wait))?,
        };
        if !separate {
            return Some(p0);
        }
        let Some(planes) = &mut self.planes else {
            return Some(p0);
        };
        // Planes 1 and 2 output in lockstep with plane 0 (the same pictures
        // through the same DPB process); without waiting, both must be
        // ready, or plane 0 is held until they are.
        if !wait {
            let ready = planes.iter().all(|p| {
                with_inner!(p, d => d.dpb.output.front().is_some_and(|o| o.frame.progress.is_complete()))
            });
            if !ready {
                self.held = Some(p0);
                return None;
            }
        }
        let p1 = with_inner!(&mut planes[0], d => d.next_output(true)).map(|(p, _)| p);
        let p2 = with_inner!(&mut planes[1], d => d.next_output(true)).map(|(p, _)| p);
        Some(join_planes(p0, p1, p2))
    }
}

/// Three monochrome pictures (colour planes 0, 1 and 2 of one picture) as
/// one 4:4:4 picture. A plane that never arrived (its slices were missing)
/// comes out mid-grey.
fn join_planes(mut p0: Picture, p1: Option<Picture>, p2: Option<Picture>) -> Picture {
    let bps = p0.bytes_per_sample();
    let len = p0.width as usize * p0.height as usize * bps;
    let mut data = std::mem::take(&mut p0.data);
    data.truncate(len);
    let grey = |data: &mut Vec<u8>| {
        let mid = 1u32 << (p0.bit_depth - 1);
        for _ in 0..len / bps {
            if bps == 1 {
                data.push(mid as u8);
            } else {
                data.extend_from_slice(&(mid as u16).to_le_bytes());
            }
        }
    };
    for p in [p1, p2] {
        match p {
            Some(p) if p.data.len() >= len => data.extend_from_slice(&p.data[..len]),
            _ => grey(&mut data),
        }
    }
    let plane = |i: usize| crate::picture::Plane {
        offset: i * len,
        width: p0.width,
        height: p0.height,
    };
    Picture {
        width: p0.width,
        height: p0.height,
        bit_depth: p0.bit_depth,
        // Every plane is coded at BitDepthY; the SPS's chroma depth still
        // decides the sample size the implementation stores (and so this
        // picture's, see `Picture::bytes_per_sample`).
        bit_depth_chroma: p0.bit_depth_chroma,
        chroma: crate::picture::ChromaFormat::Yuv444,
        data,
        planes: vec![plane(0), plane(1), plane(2)],
        poc: p0.poc,
        decode_index: p0.decode_index,
        pool: p0.pool.clone(),
    }
}

/// Test-only: widens the window between a worker pushing a substream's job
/// and the count `slice_nal`'s FIFO gate reads, so `wpp_gate_tests` meets the
/// ordering every run instead of once in a few hundred loaded runs.
///
/// The hooks act only on decoders created on a thread that set `ARMED`.
/// The test binary runs every other test beside `wpp_gate_tests`: while
/// they were process-wide, an encoder round trip whose substream at CTB 0
/// failed on the failed-substream test's injection decoded to zeros.
#[cfg(test)]
pub(crate) mod hang_hook {
    /// Microseconds `spawn_substream` sleeps before pushing a job (0 = off).
    pub static STALL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// Microseconds a second-to-last-row task's `blocking_wait` on the row
    /// above sleeps on entry — counted as waiting, its dependency free to
    /// arrive — while the last row's tasks, waiting on it, judge whether
    /// everyone is stuck (0 = off; the last rows' waits also skip their spin
    /// so that they block).
    pub static WAKE_STALL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// How many such stalls remain (each costs `WAKE_STALL_US`).
    pub static WAKE_STALL_BUDGET: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
    /// Raster address at which every substream starting there fails before
    /// decoding anything (`usize::MAX` = off): lost data, injected.
    pub static FAIL_SUBSTREAM_AT: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(usize::MAX);
    /// Every armed decoder in the process reads the same values: tests that
    /// set them run one at a time.
    pub static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    thread_local! {
        /// Set on a thread before it creates a decoder the hooks may act on
        /// (`wpp_gate_tests`' decode threads); every other decoder ignores them.
        pub static ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
}

#[cfg(test)]
mod wpp_gate_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// `WPP_C_ericsson_MAIN10_2` (JCT-VC `HEVC_v1`): wavefront rows plus the
    /// maximum number of one- and two-CTU slice segments per picture — the
    /// stream that hung `verify.sh` under load. The suites are fetched, not
    /// vendored (see tests/decode.rs), so this looks under `H26X_WORK` and
    /// the fetcher's own directory, and skips when neither has it.
    fn wpp_c() -> Option<Arc<Vec<u8>>> {
        let rel = "WPP_C_ericsson_MAIN10_2/WPP_C_ericsson_MAIN10_2.bit";
        let mut paths = Vec::new();
        if let Ok(w) = std::env::var("H26X_WORK") {
            paths.push(format!("{w}/conf/hevc/streams/{rel}"));
        }
        paths.push(format!(
            "{}/tools/conformance/hevc/streams/{rel}",
            env!("CARGO_MANIFEST_DIR")
        ));
        for p in &paths {
            if let Ok(d) = std::fs::read(p) {
                return Some(Arc::new(d));
            }
        }
        eprintln!("skipped: {rel} not found (set H26X_WORK to the directory holding conf/)");
        None
    }

    fn fold(pic: Picture, frames: &mut usize, hash: &mut u64) {
        for b in pic.into_packed() {
            *hash ^= u64::from(b);
            *hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        *frames += 1;
    }

    /// Decode on another thread: (frames, hash of every output byte,
    /// warnings), or `None` when it has not finished within `limit` — a hang,
    /// not a wait, since the stream decodes in well under a second.
    fn decode_or_hang(
        data: &Arc<Vec<u8>>,
        threads: usize,
        limit: Duration,
    ) -> Option<(usize, u64, u64)> {
        let data = data.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            hang_hook::ARMED.with(|a| a.set(true));
            let mut dec = HevcDecoder::with_threads(threads);
            let (mut frames, mut hash) = (0usize, 0xcbf2_9ce4_8422_2325u64);
            for nal in annexb_nals(&data) {
                dec.push_nal(nal).expect("conformance stream");
                while let Some(p) = dec.try_next_picture() {
                    fold(p, &mut frames, &mut hash);
                }
            }
            dec.flush().expect("flush");
            while let Some(p) = dec.next_picture() {
                fold(p, &mut frames, &mut hash);
            }
            let _ = tx.send((frames, hash, dec.warnings()));
        });
        rx.recv_timeout(limit).ok()
    }

    /// A segment's tasks must sit behind every row of the segment before it
    /// in the pool's FIFO: the gate in `slice_nal` waits for the previous
    /// segment's rows to be *counted*, and a row counted before it was
    /// pushed let the main thread queue the fifteen one-CTU segments of the
    /// next rows ahead of it — every worker then waited on a CTB whose task
    /// was last in the queue. With the stall widening that window the old
    /// order hangs on the first such picture, every run.
    #[test]
    fn a_segment_is_queued_only_behind_every_row_of_the_one_before() {
        let Some(data) = wpp_c() else { return };
        let _serial = hang_hook::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let limit = Duration::from_secs(120);
        let reference = decode_or_hang(&data, 1, limit).expect("single-threaded decode finished");
        assert_eq!((reference.0, reference.2), (48, 0));
        hang_hook::STALL_US.store(2000, Ordering::Relaxed);
        let widened = decode_or_hang(&data, 4, limit);
        hang_hook::STALL_US.store(0, Ordering::Relaxed);
        assert_eq!(
            widened,
            Some(reference),
            "hung or differed with the spawn window widened: a later segment's task ran ahead of the row it waits on"
        );
        // The bare race, at the runner's worker counts.
        for (i, threads) in [4, 12, 4, 12, 4, 12, 4, 12].into_iter().enumerate() {
            assert_eq!(
                decode_or_hang(&data, threads, limit),
                Some(reference),
                "run {i} at {threads} threads"
            );
        }
    }

    /// The lost-data verdict must not be reached while a waiter is satisfied
    /// but not yet awake. A timer cannot tell that apart from "nobody will
    /// ever produce it" — under an oversubscribed machine the sleeper stays
    /// counted as waiting for longer than any timer, and a neighbour that
    /// gave up would decode from blocks the sleeper was about to write. With
    /// wake-ups in the last rows stalled well past the 200 ms the verdict
    /// takes, the output must still match the single-threaded decode
    /// exactly, with no warning.
    #[test]
    fn a_satisfied_sleeper_is_not_mistaken_for_lost_data() {
        let Some(data) = wpp_c() else { return };
        let _serial = hang_hook::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let limit = Duration::from_secs(120);
        let reference = decode_or_hang(&data, 1, limit).expect("single-threaded decode finished");
        assert_eq!((reference.0, reference.2), (48, 0));
        hang_hook::WAKE_STALL_BUDGET.store(40, Ordering::Relaxed);
        hang_hook::WAKE_STALL_US.store(1_000_000, Ordering::Relaxed);
        let stalled = decode_or_hang(&data, 4, limit);
        hang_hook::WAKE_STALL_US.store(0, Ordering::Relaxed);
        let stalls = 40 - hang_hook::WAKE_STALL_BUDGET.swap(0, Ordering::Relaxed);
        assert!(
            stalls >= 8,
            "only {stalls} stalls happened: the hook no longer reaches the blocking waits"
        );
        assert_eq!(
            stalled,
            Some(reference),
            "a waiter gave up on a CTB its sleeping neighbour was about to decode"
        );
    }

    /// Lost data must end in errors, never in a hang: when every substream
    /// starting at CTB 0 fails before decoding, the rows it would have queued
    /// never reach the pool, so `slice_nal` must stop waiting for the segment
    /// to be fully queued (the picture is still open and could never be
    /// closed otherwise), and the waits on CTBs nobody will decode must give
    /// up once it is closed. The decode then finishes with every picture
    /// output and the failures counted.
    #[test]
    fn a_failed_substream_never_hangs_the_decoder() {
        let Some(data) = wpp_c() else { return };
        let _serial = hang_hook::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        hang_hook::FAIL_SUBSTREAM_AT.store(0, Ordering::Relaxed);
        let r = decode_or_hang(&data, 4, Duration::from_secs(120));
        hang_hook::FAIL_SUBSTREAM_AT.store(usize::MAX, Ordering::Relaxed);
        let (frames, _, warnings) = r.expect("the decoder hung on a failed substream");
        assert_eq!(frames, 48);
        assert!(
            warnings >= 48,
            "every picture's first substream failed, {warnings} warnings"
        );
    }
}
