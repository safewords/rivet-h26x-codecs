//! Runs recorded pictures on the device, in decoding order.
//!
//! Pictures are parsed on several threads at once and finish in any order;
//! a [`Ticket`], taken in decoding order, gives each its turn. Whoever
//! brings the next one runs it, and those waiting behind it. The device's
//! calls return before their work is done, so what this holds up is little
//! more than the copy of the commands.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use super::super::device::{Buf, Device, DeviceError, DeviceResult, Kernel, Read, bytes_of};
use super::kernels::{Copy2, DEBLOCK_LINES, Pic, View};
use super::record::Part;
use super::{Geometry, Recorder, table};
use crate::picture::{ChromaFormat, OutputPool, Picture, Plane};

/// Samples a copying item moves.
const CHUNK: u32 = 64;

/// Which slots are taken.
#[derive(Default)]
struct Slots {
    free: Vec<u32>,
    count: u32,
}

/// A picture's place on the device, given back when the last to need the
/// picture drops it. Everything recorded before that has an earlier ticket
/// than whatever takes the slot next, so it still finds its samples.
pub(crate) struct Slot {
    index: u32,
    slots: Arc<Mutex<Slots>>,
}

impl Slot {
    pub fn index(&self) -> u32 {
        self.index
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        lock(&self.slots).free.push(self.index);
    }
}

/// Locks `m`, whether or not a thread panicked holding it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What to do when a ticket's turn comes.
enum Work {
    /// Nothing: the picture was abandoned.
    Skip,
    Picture(Box<Recorder>, Option<Output>),
    /// Fill the rows of the field that `present` is not.
    Double(u32, Geometry, u8, Output),
}

/// Called once the work was handed to the device (or dropped).
type Done = Box<dyn FnOnce() + Send>;

/// A turn. Dropped unused, it lets the others pass.
pub(crate) struct Ticket {
    number: u64,
    driver: Arc<Driver>,
    done: Option<Done>,
}

impl Ticket {
    /// Hands in the commands of a picture, and how it will be handed out
    /// (`None` for a first field: there is more to come).
    pub fn picture(self, r: Box<Recorder>, show: Option<Output>) {
        self.submit(Work::Picture(r, show));
    }

    /// Doubles the rows of field `present` in `slot`.
    pub fn double_field(self, slot: &Slot, present: u8, show: Output) {
        self.submit(Work::Double(slot.index, show.geo, present, show));
    }

    fn submit(mut self, work: Work) {
        let done = self.done.take();
        self.driver.submit(self.number, work, done);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            self.driver.submit(self.number, Work::Skip, Some(done));
        }
    }
}

struct State {
    /// The next ticket's number.
    issued: u64,
    /// Whose turn it is.
    turn: u64,
    waiting: BTreeMap<u64, (Work, Option<Done>)>,
    /// The device, unless a thread has it.
    engine: Option<Engine>,
    /// What failed first. Nothing runs after that.
    error: Option<DeviceError>,
}

/// The device and the queue before it; one per decoder.
pub(crate) struct Driver {
    state: Mutex<State>,
    returned: Condvar,
    slots: Arc<Mutex<Slots>>,
    /// (Boxed as they travel: a recorder is a kilobyte of vectors' headers.)
    #[allow(clippy::vec_box)]
    spare: Mutex<Vec<Box<Recorder>>>,
}

/// A finished picture on its way back, packed as it is handed out. It sets
/// out right behind the launches that make it: whoever wants it then waits
/// for that much and no more, and the device has the next ones to do.
struct Shown {
    read: Read,
    as_: Output,
    planes: Vec<Plane>,
    /// Width and height.
    size: (u32, u32),
}

/// What a finished picture looks like to the caller.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Output {
    pub geo: Geometry,
    /// Luma samples cut off: left, right, top, bottom.
    pub crop: (u32, u32, u32, u32),
    /// The format handed out (4:4:4 for separate colour planes).
    pub chroma: ChromaFormat,
    pub bit_depth: u32,
    pub bit_depth_chroma: u32,
    /// Bytes per sample.
    pub bytes: u32,
}

/// How often a picture on its way back is looked for.
const WAIT: std::time::Duration = std::time::Duration::from_micros(50);

impl Driver {
    pub fn new(dev: Box<dyn Device>) -> Arc<Self> {
        let slots = Arc::new(Mutex::new(Slots::default()));
        Arc::new(Driver {
            state: Mutex::new(State {
                issued: 0,
                turn: 0,
                waiting: BTreeMap::new(),
                engine: Some(Engine {
                    dev,
                    slots: slots.clone(),
                    pics: Vec::new(),
                    shown: Vec::new(),
                    geo: None,
                    blank: None,
                    commands: Buf::default(),
                    small: Buf::default(),
                    out: Buf::default(),
                    staging: Vec::new(),
                }),
                error: None,
            }),
            returned: Condvar::new(),
            slots,
            spare: Mutex::new(Vec::new()),
        })
    }

    /// A free slot.
    pub fn slot(&self) -> Slot {
        let mut s = lock(&self.slots);
        let index = s.free.pop().unwrap_or_else(|| {
            s.count += 1;
            s.count - 1
        });
        Slot {
            index,
            slots: self.slots.clone(),
        }
    }

    /// The next turn. `done` runs when it is over, however it ends.
    pub fn ticket(self: &Arc<Self>, done: impl FnOnce() + Send + 'static) -> Ticket {
        let mut st = lock(&self.state);
        st.issued += 1;
        Ticket {
            number: st.issued - 1,
            driver: self.clone(),
            done: Some(Box::new(done)),
        }
    }

    /// A recorder to fill, used before if there is one.
    pub fn recorder(&self) -> Box<Recorder> {
        lock(&self.spare).pop().unwrap_or_default()
    }

    /// The error that stopped the device, if one did.
    pub fn check(&self) -> DeviceResult<()> {
        lock(&self.state).error.clone().map_or(Ok(()), Err)
    }

    fn submit(&self, number: u64, work: Work, done: Option<Done>) {
        let mut st = lock(&self.state);
        st.waiting.insert(number, (work, done));
        self.run_waiting(st);
    }

    /// Runs what is due, unless another thread has the device: that one
    /// looks again before it leaves.
    fn run_waiting<'a>(&'a self, mut st: MutexGuard<'a, State>) {
        while st.engine.is_some() {
            let turn = st.turn;
            let Some((work, done)) = st.waiting.remove(&turn) else {
                break;
            };
            let failed = st.error.is_some();
            let engine = st.engine.take().expect("looked");
            drop(st);
            let (engine, result) = guarded(engine, |e| {
                if failed {
                    return Ok(());
                }
                match &work {
                    Work::Skip => Ok(()),
                    Work::Picture(r, show) => {
                        e.picture(r)?;
                        show.iter().try_for_each(|o| e.show(r.slot, o))
                    }
                    Work::Double(slot, geo, present, show) => {
                        e.double_field(*slot, geo, *present)?;
                        e.show(*slot, show)
                    }
                }
            });
            if let Work::Picture(r, _) = work {
                let mut spare = lock(&self.spare);
                if spare.len() < 16 {
                    spare.push(r);
                }
            }
            st = lock(&self.state);
            st.engine = Some(engine);
            st.turn += 1;
            if let Err(e) = result {
                st.error.get_or_insert(e);
            }
            self.returned.notify_all();
            if let Some(done) = done {
                drop(st);
                done();
                st = lock(&self.state);
            }
        }
    }

    /// Runs `f` with the device, once whoever has it is done.
    fn with_engine<R>(&self, f: impl FnOnce(&mut Engine) -> DeviceResult<R>) -> DeviceResult<R> {
        let mut st = lock(&self.state);
        let engine = loop {
            if let Some(e) = &st.error {
                return Err(e.clone());
            }
            if let Some(e) = st.engine.take() {
                break e;
            }
            st = self
                .returned
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        };
        drop(st);
        let (engine, result) = guarded(engine, f);
        let mut st = lock(&self.state);
        st.engine = Some(engine);
        if let Err(e) = &result {
            st.error.get_or_insert(e.clone());
        }
        self.returned.notify_all();
        self.run_waiting(st);
        result
    }

    /// Waits for everything handed in so far, and reports what failed.
    pub fn finish(&self) -> DeviceResult<()> {
        self.with_engine(|e| e.dev.finish())
    }

    /// Whether [`Driver::output`] has nothing to wait for (or will fail).
    pub fn arrived(&self, slot: &Slot) -> bool {
        self.with_engine(|e| e.arrived(slot.index)).unwrap_or(true)
    }

    /// Copies a finished picture out. Its ticket's turn is over.
    pub fn output(
        &self,
        slot: &Slot,
        o: &Output,
        poc: i32,
        decode_index: u64,
        pool: &OutputPool,
    ) -> DeviceResult<Picture> {
        // Nobody holds the device while it is waited for: the pictures
        // being parsed go to it as they are ready.
        while !self.with_engine(|e| e.arrived(slot.index))? {
            std::thread::sleep(WAIT);
        }
        let mut p = self.with_engine(|e| e.output(slot.index, o, pool))?;
        (p.poc, p.decode_index) = (poc, decode_index);
        Ok(p)
    }
}

/// Runs `f`, turning a panic into an error so that the device comes back.
fn guarded<R>(
    mut engine: Engine,
    f: impl FnOnce(&mut Engine) -> DeviceResult<R>,
) -> (Engine, DeviceResult<R>) {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut engine)));
    let r = r.unwrap_or_else(|_| Err(DeviceError("the driver panicked".into())));
    (engine, r)
}

/// A slot's memory and what it was made for.
#[derive(Clone, Copy)]
struct Held {
    buf: Buf,
    geo: Geometry,
    depth: [u32; 2],
}

/// The device's memory and launches.
struct Engine {
    dev: Box<dyn Device>,
    slots: Arc<Mutex<Slots>>,
    /// By slot.
    pics: Vec<Option<Held>>,
    /// By slot: what is on its way back.
    shown: Vec<Option<Shown>>,
    /// The last picture's planes.
    geo: Option<Geometry>,
    /// Grey, for a reference there is none of.
    blank: Option<Held>,
    /// The current picture's parameters and commands.
    commands: Buf,
    /// The parameters of a copy.
    small: Buf,
    /// The packed output.
    out: Buf,
    staging: Vec<u8>,
}

/// `v`'s bytes at the end of `to`, aligned for any command; where.
fn append<T: Copy>(to: &mut Vec<u8>, v: &[T]) -> usize {
    to.resize(to.len().next_multiple_of(16), 0);
    let at = to.len();
    // SAFETY: the kernels' types have no padding (a test counts).
    to.extend_from_slice(unsafe { bytes_of(v) });
    at
}

impl Engine {
    /// `buf`, or a larger one in its place.
    fn grow(dev: &mut dyn Device, buf: &mut Buf, len: usize) -> DeviceResult<()> {
        if buf.len < len {
            if buf.len > 0 {
                dev.free(std::mem::take(buf));
            }
            *buf = dev.alloc(len + len / 2)?;
        }
        Ok(())
    }

    fn zeroed(&mut self, geo: &Geometry, depth: [u32; 2]) -> DeviceResult<Held> {
        let len = geo.samples as usize * 2;
        let buf = self.dev.alloc(len)?;
        // Samples no macroblock writes (a lost slice) must be some value of
        // the depth.
        self.dev.fill(buf, 0, len, 0)?;
        Ok(Held {
            buf,
            geo: *geo,
            depth,
        })
    }

    /// The buffer of `slot`, made for pictures like this one.
    fn target(&mut self, slot: u32, geo: &Geometry, depth: [u32; 2]) -> DeviceResult<Buf> {
        if self.geo != Some(*geo) {
            // Another size: what nobody holds is of no more use.
            self.geo = Some(*geo);
            let free = lock(&self.slots).free.clone();
            for i in free {
                if let Some(h) = self.pics.get_mut(i as usize).and_then(Option::take) {
                    self.dev.free(h.buf);
                }
            }
            if let Some(h) = self.blank.take() {
                self.dev.free(h.buf);
            }
        }
        let i = slot as usize;
        if self.pics.len() <= i {
            self.pics.resize(i + 1, None);
        }
        match self.pics[i] {
            Some(h) if h.geo == *geo && h.depth == depth => return Ok(h.buf),
            Some(h) => {
                self.pics[i] = None;
                self.dev.free(h.buf);
            }
            None => {}
        }
        let h = self.zeroed(geo, depth)?;
        self.pics[i] = Some(h);
        Ok(h.buf)
    }

    fn picture(&mut self, r: &Recorder) -> DeviceResult<()> {
        #[cfg(test)]
        super::tests::census(r);
        let geo = r.geo.expect("a started recorder");
        let cur = self.target(r.slot, &geo, r.depth)?;
        let mut views = Vec::with_capacity(r.views.len());
        for &(slot, parity) in &r.views {
            let held = self.pics.get(slot as usize).copied().flatten();
            let buf = match held.filter(|h| h.geo == geo) {
                Some(h) => h.buf,
                None => self.grey(&geo, r.depth)?,
            };
            views.push(View {
                data: buf.ptr as *const u16,
                parity: u32::from(parity),
                pad: 0,
            });
        }

        // The parameters, then every array, in one upload.
        let mut st = std::mem::take(&mut self.staging);
        st.clear();
        st.resize(size_of::<Pic>(), 0);
        let at = [
            append(&mut st, &views),
            append(&mut st, &r.mc),
            append(&mut st, &r.weights),
            append(&mut st, &r.residual),
            append(&mut st, &r.intra.sorted),
            append(&mut st, &r.coefs),
            append(&mut st, &r.deblock.sorted),
            append(&mut st, &r.ranges.sorted),
            append(&mut st, &r.edges),
        ];
        Self::grow(&mut *self.dev, &mut self.commands, st.len())?;
        let addr = |i: usize| self.commands.ptr + at[i] as u64;
        let chroma = r.chroma.expect("a started recorder");
        let sub = |v: u32| u32::from(v == 2);
        let (sx, sy) = chroma.subsampling();
        let luma_style = r.separate || chroma == ChromaFormat::Yuv444;
        let mb_h_c = if chroma == ChromaFormat::Yuv420 {
            8
        } else {
            16
        };
        let max = r.depth.map(|d| (1i32 << d) - 1);
        let params = [Pic {
            cur: cur.ptr as *mut u16,
            views: addr(0) as *const _,
            mc: addr(1) as *const _,
            weights: addr(2) as *const _,
            residual: addr(3) as *const _,
            intra: addr(4) as *const _,
            coefs: addr(5) as *const _,
            deblock: addr(6) as *const _,
            ranges: addr(7) as *const _,
            edges: addr(8) as *const _,
            plane_off: geo.off,
            stride: geo.width,
            width: geo.width,
            height: geo.height,
            max: [max[0], max[1], max[1]],
            mb_h: [16, mb_h_c, mb_h_c],
            parity: u32::from(r.parity),
            planes: r.planes(),
            sub_x: sub(sx),
            sub_y: sub(sy),
            luma_style: u32::from(luma_style),
            narrow: u32::from(r.narrow),
        }];
        // SAFETY: no padding, as `append`'s.
        st[..size_of::<Pic>()].copy_from_slice(unsafe { bytes_of(&params) });
        let sent = self.dev.upload(self.commands, 0, &st);
        self.staging = st;
        sent?;

        let p = Buf {
            ptr: self.commands.ptr,
            len: size_of::<Pic>(),
        };
        let mut run = |k: &Kernel, first: u32, count: u32| match count {
            0 => Ok(()),
            n => self.dev.run(k, p, first, n),
        };
        let n = r.planes();
        let mut intra = r.intra.launches();
        let mut from = Part::default();
        for &to in &r.parts {
            run(&table::h264_inter, from.mc * n, (to.mc - from.mc) * n)?;
            let count = to.residual - from.residual;
            run(&table::h264_residual, from.residual, count)?;
            for (first, count) in intra.by_ref().take((to.level - from.level) as usize) {
                run(&table::h264_intra, first, count)?;
            }
            from = to;
        }
        for (first, count) in r.deblock.launches() {
            let n = n * DEBLOCK_LINES;
            run(&table::h264_deblock_across, first * n, count * n)?;
            run(&table::h264_deblock_down, first * n, count * n)?;
        }
        for (first, count) in r.ranges.launches() {
            run(&table::h264_deblock_mbaff, first, count)?;
        }
        Ok(())
    }

    /// Mid-grey, what the decoder predicts from for want of a reference.
    fn grey(&mut self, geo: &Geometry, depth: [u32; 2]) -> DeviceResult<Buf> {
        if let Some(h) = self.blank {
            if h.depth == depth {
                return Ok(h.buf);
            }
            self.blank = None;
            self.dev.free(h.buf);
        }
        let luma = (geo.width[0] * geo.height[0]) as usize;
        let mut data = vec![1u16 << (depth[0] - 1); luma];
        data.resize(geo.samples as usize, 1 << (depth[1] - 1));
        let buf = self.dev.alloc(data.len() * 2)?;
        self.blank = Some(Held {
            buf,
            geo: *geo,
            depth,
        });
        // SAFETY: integers.
        self.dev.upload(buf, 0, unsafe { bytes_of(&data) })?;
        Ok(buf)
    }

    /// Runs a copying kernel over all of `c`.
    fn copy(&mut self, k: &Kernel, c: Copy2) -> DeviceResult<()> {
        let items = (0..3)
            .map(|p| c.width[p].div_ceil(c.chunk) * c.rows[p])
            .sum();
        Self::grow(&mut *self.dev, &mut self.small, size_of::<Copy2>())?;
        let c = [c];
        // SAFETY: no padding.
        self.dev.upload(self.small, 0, unsafe { bytes_of(&c) })?;
        self.dev.run(k, self.small, 0, items)
    }

    fn double_field(&mut self, slot: u32, geo: &Geometry, present: u8) -> DeviceResult<()> {
        let Some(h) = self.pics.get(slot as usize).copied().flatten() else {
            return Ok(());
        };
        self.copy(
            &table::h264_double_field,
            Copy2 {
                src: h.buf.ptr as *mut u16,
                out: std::ptr::null_mut(),
                src_off: geo.off,
                stride: geo.width,
                width: geo.width,
                rows: geo.height.map(|h| h / 2),
                out_off: [0; 3],
                bytes: 0,
                present: u32::from(present),
                chunk: CHUNK,
            },
        )
    }

    fn arrived(&mut self, slot: u32) -> DeviceResult<bool> {
        match self.shown.get(slot as usize).and_then(Option::as_ref) {
            Some(s) => self.dev.arrived(&s.read),
            None => Ok(true),
        }
    }

    /// Has the device pack a picture as it is handed out and begins to copy
    /// it.
    fn show(&mut self, slot: u32, o: &Output) -> DeviceResult<()> {
        let held = self.pics.get(slot as usize).copied().flatten();
        let Some(h) = held.filter(|h| h.geo == o.geo) else {
            return Err(DeviceError("the picture is not on the device".into()));
        };
        let (l, r, t, b) = o.crop;
        let (w, hgt) = (o.geo.width[0] - l - r, o.geo.height[0] - t - b);
        let (sw, sh) = o.chroma.subsampling();
        let mut c = Copy2 {
            src: h.buf.ptr as *mut u16,
            out: std::ptr::null_mut(),
            src_off: [0; 3],
            stride: o.geo.width,
            width: [0; 3],
            rows: [0; 3],
            out_off: [0; 3],
            bytes: o.bytes,
            present: 0,
            chunk: CHUNK,
        };
        let mut planes = Vec::with_capacity(3);
        let mut len = 0;
        let n = if o.chroma == ChromaFormat::Monochrome {
            1
        } else {
            3
        };
        for p in 0..n {
            let (sw, sh) = if p == 0 { (1, 1) } else { (sw, sh) };
            (c.width[p], c.rows[p]) = (w / sw, hgt / sh);
            c.src_off[p] = o.geo.off[p] + t / sh * o.geo.width[p] + l / sw;
            c.out_off[p] = len;
            planes.push(Plane {
                offset: len as usize,
                width: c.width[p],
                height: c.rows[p],
            });
            len += c.width[p] * c.rows[p] * o.bytes;
        }
        Self::grow(&mut *self.dev, &mut self.out, len as usize)?;
        c.out = self.out.ptr as *mut u8;
        self.copy(&table::h264_pack, c)?;
        let read = self.dev.read(self.out, 0, len as usize)?;
        let i = slot as usize;
        if self.shown.len() <= i {
            self.shown.resize_with(i + 1, || None);
        }
        let shown = Shown {
            read,
            as_: *o,
            planes,
            size: (w, hgt),
        };
        if let Some(old) = self.shown[i].replace(shown) {
            // Nobody came for the last picture of this slot.
            let mut data = vec![0; old.read.len];
            self.dev.take(old.read, &mut data)?;
        }
        Ok(())
    }

    /// The picture [`Engine::show`] set on its way, once it has come.
    fn output(&mut self, slot: u32, o: &Output, pool: &OutputPool) -> DeviceResult<Picture> {
        let mine = |s: &Option<Shown>| s.as_ref().is_some_and(|s| s.as_ == *o);
        if !self.shown.get(slot as usize).is_some_and(mine) {
            self.show(slot, o)?;
        }
        let s = self.shown[slot as usize].take().expect("just shown");
        let mut data = pool.take(s.read.len);
        self.dev.take(s.read, &mut data)?;
        Ok(Picture {
            pool: Some(pool.clone()),
            data,
            width: s.size.0,
            height: s.size.1,
            bit_depth: o.bit_depth,
            bit_depth_chroma: o.bit_depth_chroma,
            chroma: o.chroma,
            planes: s.planes,
            poc: 0,
            decode_index: 0,
        })
    }
}
