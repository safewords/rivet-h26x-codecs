//! Intra blocks as they are coded: each after those it is predicted from.
//!
//! The blocks of a launch do not need one another, and there are often few,
//! so each is taken apart: every kernel here has a fixed number of items per
//! block, enough for the largest, and those a smaller one has no use for
//! end at once.

use super::intra::{Edge, Intra, parts_of_line, put_tile, write_line};
use super::motion::NEVER;
use super::transform::{
    Coded, Tu, add_row, forward_column, put_four, quantise_group, scan_of, settle,
};
use super::{
    CBF_CELL, HevcEncPicture, HevcEncTask, INTER, NXN, QUARTERS, TASK_LINES, TASK_SAMPLES, TASKS,
    cells_wide,
};

/// Items per block of [`hevc_enc_task_lines`]: a part of what is around one.
pub const TASK_LINE: u32 = 20;
/// Items per block of [`hevc_enc_task_try`]: 4x4 samples of a residual.
pub const TASK_TRY: u32 = 384;
/// Items per block of [`hevc_enc_task_forward`]: a column of one.
pub const TASK_FORWARD: u32 = 192;
/// Items per block of [`hevc_enc_task_quantise`]: 4x4 coefficients.
pub const TASK_QUANTISE: u32 = 384;
/// Items per block of [`hevc_enc_task_rebuild`]: eight
/// samples of a row.
pub const TASK_REBUILD: u32 = 128;

/// The modes weighed for a block.
const MODES: usize = 6;

/// The bits of a luma mode told as one of the most probable: the first, the
/// others; and as none of them.
const MODE_BITS: [f32; 3] = [2.0, 3.0, 6.0];
/// The bits of a chroma mode: luma's, another.
const CHROMA_MODE_BITS: [f32; 2] = [0.7, 3.0];

/// The luma mode at (`x`, `y`) as `candModeList` counts it (8.4.2).
#[inline(always)]
unsafe fn mode_at(p: &HevcEncPicture, x: u32, y: u32) -> u32 {
    unsafe {
        let u = &*p
            .units
            .add((y >> 3) as usize * cells_wide(p) + (x >> 3) as usize);
        let i = if u.shape == NXN {
            (y >> 1 & 2) | (x >> 2 & 1)
        } else {
            0
        };
        if u.kind == INTER {
            1
        } else {
            u32::from(*u.modes.get_unchecked(i as usize))
        }
    }
}

/// `candModeList` (8.4.2) of the luma block at (`x`, `y`).
#[inline(always)]
unsafe fn probable(p: &HevcEncPicture, x: u32, y: u32) -> [u32; 3] {
    unsafe {
        let a = if x > 0 { mode_at(p, x - 1, y) } else { 1 };
        // Never from the CTB row above.
        let b = if y & ((1 << p.pic.log2_ctb) - 1) != 0 {
            mode_at(p, x, y - 1)
        } else {
            1
        };
        if a == b {
            if a < 2 {
                [0, 1, 26]
            } else {
                [a, 2 + ((a + 29) & 31), 2 + ((a - 1) & 31)]
            }
        } else if a != 0 && b != 0 {
            [a, b, 0]
        } else if a != 1 && b != 1 {
            [a, b, 1]
        } else {
            [a, b, 26]
        }
    }
}

/// A block, in a component.
struct Work<'a> {
    task: &'a HevcEncTask,
    /// Its place among those of a launch.
    slot: usize,
    comp: usize,
    log2: u32,
}

/// The block of item `item` when there are `per` items for each, and which
/// of them this is.
#[inline(always)]
unsafe fn work(p: &HevcEncPicture, item: u32, per: u32) -> (Work<'_>, usize) {
    let (t, j) = (item / per, item % per);
    let task = unsafe { &*p.tasks.add(t as usize) };
    let work = Work {
        task,
        slot: (t % TASKS) as usize,
        comp: task.comp as usize,
        log2: task.log2,
    };
    (work, j as usize)
}

/// A residual on trial: that of one mode, and of one component.
struct Trial<'a> {
    w: Work<'a>,
    mode: u32,
    t: Tu,
}

/// The one item `j` of a block is about, when each residual has `1 << per`;
/// and which of these it is.
#[inline(always)]
unsafe fn on_trial<'a>(
    p: &HevcEncPicture,
    mut w: Work<'a>,
    j: usize,
    per: u32,
) -> Option<(Trial<'a>, usize)> {
    let (which, j) = (j >> per, j & ((1 << per) - 1));
    let k = if w.comp == 0 {
        which
    } else {
        w.comp = 1 + (which & 1);
        which >> 1
    };
    unsafe {
        let mode = w.modes(p).mode(k)?;
        let t = w.tu(p, k);
        Some((Trial { w, mode, t }, j))
    }
}

/// The modes a block may have, the likeliest first.
struct Modes {
    all: [u32; MODES],
    /// How many of them are weighed.
    count: usize,
}

impl Modes {
    /// Mode `k` of them, if it is to be weighed. One that came before is not
    /// again; and chroma's own modes that are luma's stand for 34 instead
    /// (8.4.3), which is not worth a try.
    #[inline(always)]
    fn mode(&self, k: usize) -> Option<u32> {
        if k >= self.count {
            return None;
        }
        let mode = unsafe { *self.all.get_unchecked(k) };
        let mut i = 0;
        while i < k {
            if unsafe { *self.all.get_unchecked(i) } == mode {
                return None;
            }
            i += 1;
        }
        Some(mode)
    }
}

impl Work<'_> {
    #[inline(always)]
    fn stride(&self, p: &HevcEncPicture) -> usize {
        unsafe { *p.pic.width.get_unchecked(self.comp) as usize }
    }

    /// Where the block is in a plane.
    #[inline(always)]
    fn at(&self, p: &HevcEncPicture) -> usize {
        self.task.y as usize * self.stride(p) + self.task.x as usize
    }

    /// The unit's cell, and which of its blocks this is.
    #[inline(always)]
    fn unit(&self) -> (usize, usize) {
        (
            self.task.cbf as usize / CBF_CELL,
            self.task.cbf as usize % CBF_CELL,
        )
    }

    /// Whether there is a choice of modes at all: a unit whose transform is
    /// in quarters has one mode for them.
    #[inline(always)]
    unsafe fn chooses(&self, p: &HevcEncPicture) -> bool {
        unsafe { (*p.units.add(self.unit().0)).shape != QUARTERS }
    }

    #[inline(always)]
    unsafe fn modes(&self, p: &HevcEncPicture) -> Modes {
        unsafe {
            let chooses = self.chooses(p);
            if self.comp == 0 {
                let [a, b, c] = probable(p, self.task.x, self.task.y);
                Modes {
                    all: [self.task.mode, a, b, c, 0, 1],
                    count: if chooses { 6 } else { 1 },
                }
            } else {
                let derived = u32::from((*p.units.add(self.unit().0)).modes[0]);
                Modes {
                    all: [derived, 0, 26, 10, 1, derived],
                    count: if chooses { 5 } else { 1 },
                }
            }
        }
    }

    /// The residual of mode `k` and what is made of it.
    #[inline(always)]
    unsafe fn tu(&self, p: &HevcEncPicture, k: usize) -> Tu {
        let which = if self.comp == 0 {
            k
        } else {
            2 * k + self.comp - 1
        };
        let at = self.slot * TASK_SAMPLES + (which << (2 * self.log2));
        unsafe {
            Tu {
                residual: p.task_residual.add(at),
                work: p.task_work.add(at),
                levels: p.task_levels.add(at),
                groups: p.task_groups.add(at >> 4),
                log2: self.log2,
                comp: self.comp as u32,
                dst: self.comp == 0 && self.log2 == 2,
            }
        }
    }

    /// Where the samples around the block are, in a line.
    #[inline(always)]
    unsafe fn line(&self, p: &HevcEncPicture) -> *mut u16 {
        let second = if self.comp == 2 { TASK_LINES / 2 } else { 0 };
        unsafe { p.task_lines.add(self.slot * TASK_LINES + second) }
    }

    #[inline(always)]
    fn depth(&self, p: &HevcEncPicture) -> i32 {
        unsafe { *p.pic.bit_depth.get_unchecked(self.comp) as i32 }
    }

    #[inline(always)]
    unsafe fn predict(&self, p: &HevcEncPicture, mode: u32) -> Intra {
        unsafe { Intra::new(self.line(p), self.log2, self.comp == 0, mode, self.depth(p)) }
    }

    /// The best of the modes tried, by what coding the block with each
    /// costs: its place among them, and what became of each component.
    #[inline(always)]
    unsafe fn best(&mut self, p: &HevcEncPicture) -> (usize, u32, [Coded; 2]) {
        unsafe {
            let modes = self.modes(p);
            let luma = self.comp == 0;
            let mut best = (0, modes.all[0], [Coded::NOTHING; 2]);
            let mut least = NEVER;
            let mut k = 0;
            while k < modes.count {
                if let Some(mode) = modes.mode(k) {
                    let bits = if !luma {
                        CHROMA_MODE_BITS[usize::from(k != 0)]
                    } else if mode == modes.all[1] {
                        MODE_BITS[0]
                    } else if mode == modes.all[2] || mode == modes.all[3] {
                        MODE_BITS[1]
                    } else {
                        MODE_BITS[2]
                    };
                    let a = settle(p, &self.tu(p, k));
                    let mut cost = p.lambda * bits + a.cost;
                    let mut b = Coded::NOTHING;
                    if !luma {
                        self.comp = 2;
                        b = settle(p, &self.tu(p, k));
                        self.comp = 1;
                        cost += b.cost;
                    }
                    if cost < least {
                        least = cost;
                        best = (k, mode, [a, b]);
                    }
                }
                k += 1;
            }
            best
        }
    }
}

/// Writes the lines of samples around the blocks.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load); what a block is predicted
/// from was finished by earlier launches.
pub unsafe fn hevc_enc_task_lines(p: &HevcEncPicture, item: u32) {
    unsafe {
        let (mut w, mut j) = work(p, item, TASK_LINE);
        // Of chroma the second half are Cr's.
        if w.comp != 0 && j >= TASK_LINE as usize / 2 {
            w.comp = 2;
            j -= TASK_LINE as usize / 2;
        }
        let e = Edge {
            at: p.pic.recon.get_unchecked(w.comp).add(w.at(p)),
            stride: w.stride(p),
            n: 1 << w.log2,
            left: w.task.left as usize,
            top: w.task.top as usize,
            depth: w.depth(p),
        };
        if j < parts_of_line(e.n) {
            write_line(&e, j, w.line(p));
        }
    }
}

/// The residuals of a block predicted by each of the modes it may have: the
/// one guessed, the most probable ones, and the two flat ones; or for chroma
/// its five. By now what it is predicted from is known, and which modes are
/// cheap to tell.
///
/// # Safety
/// As [`hevc_enc_task_lines`].
pub unsafe fn hevc_enc_task_try(p: &HevcEncPicture, item: u32) {
    unsafe {
        let (w, j) = work(p, item, TASK_TRY);
        let k = w.log2 - 2;
        let Some((t, j)) = on_trial(p, w, j, 2 * k) else {
            return;
        };
        let (x, y) = (4 * (j & ((1 << k) - 1)), 4 * (j >> k));
        let i = t.w.predict(p, t.mode);
        let stride = t.w.stride(p);
        let src = p
            .src
            .get_unchecked(t.w.comp)
            .add(t.w.at(p) + y * stride + x);
        let to = t.t.residual.cast_mut().add((y << t.w.log2) + x);
        put_tile(&i, src, stride, (x, y), to, 1 << t.w.log2);
    }
}

/// Transforms them, a column of coefficients an item.
///
/// # Safety
/// As [`hevc_enc_task_lines`].
pub unsafe fn hevc_enc_task_forward(p: &HevcEncPicture, item: u32) {
    unsafe {
        let (w, j) = work(p, item, TASK_FORWARD);
        let log2 = w.log2;
        if let Some((t, c)) = on_trial(p, w, j, log2) {
            forward_column(p, &t.t, c);
        }
    }
}

/// Quantises the coefficients, 4x4 an item.
///
/// # Safety
/// As [`hevc_enc_task_lines`].
pub unsafe fn hevc_enc_task_quantise(p: &HevcEncPicture, item: u32) {
    unsafe {
        let (w, j) = work(p, item, TASK_QUANTISE);
        let n = 2 * (w.log2 - 2);
        if let Some((t, g)) = on_trial(p, w, j, n) {
            let scan = scan_of(t.w.comp, t.w.log2, t.mode as u8);
            quantise_group(p, &t.t, g, scan);
        }
    }
}

/// Chooses a block's mode, by what coding it costs with each, and makes
/// eight samples of a row of it in the picture; with the first ones the coded
/// block flags and what the unit says are written.
///
/// # Safety
/// As [`hevc_enc_task_lines`].
#[allow(
    clippy::cast_ptr_alignment,
    reason = "levels are copied four at a time, from a multiple of four"
)]
pub unsafe fn hevc_enc_task_rebuild(p: &HevcEncPicture, item: u32) {
    unsafe {
        let (mut w, j) = work(p, item, TASK_REBUILD);
        let n = 1usize << w.log2;
        let (y, part) = (j & 31, j >> 5);
        // Of chroma, half are Cr's.
        let (second, part) = if w.comp == 0 {
            (0, part)
        } else {
            (part >> 1, part & 1)
        };
        if y >= n || 8 * part >= n {
            return;
        }
        let (k, mode, coded) = w.best(p);
        if j == 0 && w.chooses(p) {
            let (cell, part) = w.unit();
            let unit = p.units.add(cell);
            if w.comp == 0 {
                let cells = if n > 8 { n / 8 } else { 1 };
                let mut i = 0;
                while i < cells * cells {
                    let u = unit.add(i / cells * cells_wide(p) + i % cells);
                    *(*u).modes.get_unchecked_mut(part) = mode as u8;
                    i += 1;
                }
            } else {
                (*unit).chroma = if k == 0 { 4 } else { k as u8 - 1 };
            }
        }
        w.comp += second;
        let c = *coded.get_unchecked(second);
        if y == 0 && part == 0 {
            *p.cbf.add(w.task.cbf as usize + 4 * second) = u8::from(c.coded);
        }
        let to = p.pic.recon.get_unchecked(w.comp);
        let to = to.add(w.at(p) + y * w.stride(p));
        let from = w.predict(p, mode);
        let first = 8 * part;
        let end = if n < 8 { n } else { first + 8 };
        let t = w.tu(p, k);
        let levels = p.levels.get_unchecked(w.comp);
        let levels = levels.add(w.task.place as usize + y * n);
        let mut x = first;
        while x < end {
            put_four(to.add(x), from.row(x as i32, y as i32));
            let of = t.levels.add(y * n + x).cast::<u64>();
            *levels.add(x).cast::<u64>() = *of;
            x += 4;
        }
        if c.coded {
            add_row(p, &t, &c, y, first..end, to);
        }
    }
}
