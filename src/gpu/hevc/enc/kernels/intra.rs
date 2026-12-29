//! Intra prediction, sample by sample; and what it would do for every block
//! of the picture, estimated with the source's samples around it in place of
//! reconstructed ones: so no block waits for another.

use super::super::hevc_dec::{ANGLE, INVERSE_ANGLE, abs, clip3};
use super::cost::{satd4, satd8};
use super::motion::NEVER;
use super::transform::{put_less, settle};
use super::trial::{quarter, quarter_at, trial, tried_mode};
use super::{
    HevcEncPicture, MODES_TRIED, NXN, QUARTERS, WHOLE, block, block_of_all, blocks, cells,
    every_block, neighbours,
};

/// The samples a block is predicted from, where they are.
#[derive(Clone, Copy)]
pub(crate) struct Edge {
    /// The block's first sample.
    pub at: *const u16,
    pub stride: usize,
    pub n: usize,
    /// How many are left of it, from its first row down.
    pub left: usize,
    /// How many are above it, from its first column on.
    pub top: usize,
    pub depth: i32,
}

impl Edge {
    /// Sample `i` of the line around the block: from the bottom of the left
    /// column (0) up to the corner (`2 * n`), then along the row above. One
    /// that is not there is the nearest that is (8.4.4.2.2), as they have no
    /// gaps.
    #[inline(always)]
    unsafe fn at(&self, i: usize) -> i32 {
        let corner = 2 * self.n;
        if self.left == 0 && self.top == 0 {
            return 1 << (self.depth - 1);
        }
        let low = if self.left > 0 {
            corner - self.left
        } else {
            corner + 1
        };
        let high = if self.top > 0 {
            corner + self.top
        } else {
            corner - 1
        };
        let i = if i < low { low } else { i };
        let i = if i > high { high } else { i };
        unsafe {
            if i < corner {
                i32::from(*self.at.add((corner - 1 - i) * self.stride).sub(1))
            } else {
                i32::from(*self.at.sub(self.stride + 1).add(i - corner))
            }
        }
    }
}

/// The samples of a line one item writes.
const CHUNK: usize = 8;

/// How many parts [`write_line`] has for a block of `n`.
#[inline(always)]
pub(crate) fn parts_of_line(n: usize) -> usize {
    n / 2 + 2
}

/// Writes part `part` of the line around a block to `out`: `4 * n + 1`
/// samples and, from `4 * n + 4` on, these smoothed (8.4.4.2.3), eight at a
/// time; and with the last part, after the first line, the mean of those next
/// to the block.
#[inline(always)]
pub(crate) unsafe fn write_line(e: &Edge, part: usize, out: *mut u16) {
    let n = e.n;
    unsafe {
        if part + 1 == parts_of_line(n) {
            let mut sum = n as i32;
            let mut i = 0;
            while i < n {
                sum += e.at(2 * n - 1 - i) + e.at(2 * n + 1 + i);
                i += 1;
            }
            *out.add(4 * n + 1) = (sum >> (2 * n as i32).trailing_zeros()) as u16;
            return;
        }
        let mut i = part * CHUNK;
        let end = i + CHUNK;
        let mut before = if i > 0 { e.at(i - 1) } else { 0 };
        let mut v = if i <= 4 * n { e.at(i) } else { 0 };
        while i < end && i <= 4 * n {
            let after = if i < 4 * n { e.at(i + 1) } else { 0 };
            *out.add(i) = v as u16;
            let smooth = if i == 0 || i == 4 * n {
                v
            } else {
                (before + 2 * v + after + 2) >> 2
            };
            *out.add(4 * n + 4 + i) = smooth as u16;
            (before, v) = (v, after);
            i += 1;
        }
    }
}

/// Whether a luma block's neighbours are smoothed for `mode` (8.4.4.2.3).
#[inline(always)]
fn smoothed(log2: u32, mode: u32) -> bool {
    let mode = mode as i32;
    let (v, h) = (abs(mode - 26), abs(mode - 10));
    let distance = if v < h { v } else { h };
    let threshold = if log2 == 3 { 7 } else { i32::from(log2 == 4) };
    log2 > 2 && mode != 1 && distance > threshold
}

/// A block's prediction by one mode from the line around it.
#[derive(Clone, Copy)]
pub(crate) struct Intra {
    /// The corner. Up from it goes along the row above the block, down along
    /// the column on its left.
    corner: *const u16,
    n: i32,
    mode: i32,
    angle: i32,
    inverse: i32,
    /// 1 when the main reference is the row above, -1 for the left column.
    way: i32,
    dc: i32,
    /// Whether the sides next to the references are smoothed (luma).
    edge: bool,
    max: i32,
}

impl Intra {
    #[inline(always)]
    pub unsafe fn new(line: *const u16, log2: u32, luma: bool, mode: u32, depth: i32) -> Self {
        let n = 1usize << log2;
        let smooth = luma && smoothed(log2, mode);
        let first = if smooth { 4 * n + 4 } else { 0 };
        let mode = mode as i32;
        unsafe {
            Intra {
                corner: line.add(first + 2 * n),
                n: 1 << log2,
                mode,
                angle: if mode > 1 {
                    i32::from(*ANGLE.as_ptr().add((mode - 2) as usize))
                } else {
                    0
                },
                inverse: if mode > 10 && mode < 26 {
                    i32::from(*INVERSE_ANGLE.as_ptr().add((mode - 11) as usize))
                } else {
                    0
                },
                way: if mode >= 18 { 1 } else { -1 },
                dc: i32::from(*line.add(4 * n + 1)),
                edge: luma && log2 < 5,
                max: (1 << depth) - 1,
            }
        }
    }

    /// Sample `i` from the corner.
    #[inline(always)]
    unsafe fn near(&self, i: i32) -> i32 {
        unsafe { i32::from(*self.corner.offset(i as isize)) }
    }

    #[inline(always)]
    unsafe fn planar(&self, x: i32, y: i32) -> i32 {
        let n = self.n;
        unsafe {
            ((n - 1 - x) * self.near(-1 - y)
                + (x + 1) * self.near(n + 1)
                + (n - 1 - y) * self.near(1 + x)
                + (y + 1) * self.near(-1 - n)
                + n)
                >> (n.trailing_zeros() + 1)
        }
    }

    #[inline(always)]
    unsafe fn mean(&self, x: i32, y: i32) -> i32 {
        let dc = self.dc;
        if !self.edge || (x > 0 && y > 0) {
            return dc;
        }
        unsafe {
            if x > 0 {
                (self.near(1 + x) + 3 * dc + 2) >> 2
            } else if y > 0 {
                (self.near(-1 - y) + 3 * dc + 2) >> 2
            } else {
                (self.near(-1) + 2 * dc + self.near(1) + 2) >> 2
            }
        }
    }

    /// The `N` samples from `u` on, along the main reference, of the row `v`
    /// away from it (8.4.4.2.6): rows of the block where that is above it,
    /// columns where it is on the left.
    #[inline(always)]
    unsafe fn angular<const N: usize>(&self, u: i32, v: i32) -> [i32; N] {
        unsafe {
            let main = |k: i32| self.near(self.way * k);
            let along = (v + 1) * self.angle;
            let (whole, part) = (along >> 5, along & 31);
            let first = u + whole + 1;
            let reference = |k: i32| {
                main(if k >= 0 {
                    k
                } else {
                    -((k * self.inverse + 128) >> 8)
                })
            };
            // Each is the next one's other neighbour.
            let mut last = reference(first);
            let mut out = [0; N];
            let mut i = 0;
            while i < N {
                let k = first + i as i32;
                // Without a part there is none, and may be no such sample.
                let next = reference(k + i32::from(part != 0));
                out[i] = if part != 0 {
                    ((32 - part) * last + part * next + 16) >> 5
                } else {
                    next
                };
                last = next;
                i += 1;
            }
            if self.angle == 0 && self.edge && u == 0 {
                let side = (main(-1 - v) - main(0)) >> 1;
                out[0] = clip3(0, self.max, out[0] + side);
            }
            out
        }
    }

    /// The `N` samples from (`x`, `y`) on.
    #[inline(always)]
    pub unsafe fn row<const N: usize>(&self, x: i32, y: i32) -> [i32; N] {
        unsafe {
            if self.mode == 0 {
                core::array::from_fn(|i| self.planar(x + i as i32, y))
            } else if self.mode == 1 {
                core::array::from_fn(|i| self.mean(x + i as i32, y))
            } else if self.way > 0 {
                self.angular(x, y)
            } else {
                core::array::from_fn(|i| self.angular::<1>(y, x + i as i32)[0])
            }
        }
    }

    /// The `N` x `N` samples from (`x`, `y`) on, `along` by `along` the main
    /// reference: the second index is `y` for the modes whose reference is on
    /// the left, and otherwise `x`.
    #[inline(always)]
    unsafe fn line<const N: usize>(&self, x: i32, y: i32, along: i32) -> [i32; N] {
        unsafe {
            if self.mode < 2 {
                return self.row(x, y + along);
            }
            // One call for both, since it is most of a kernel's code.
            let (u, v) = if self.on_the_left() { (y, x) } else { (x, y) };
            self.angular(u, v + along)
        }
    }

    #[inline(always)]
    fn on_the_left(&self) -> bool {
        self.mode > 1 && self.way < 0
    }

    /// The SATD of `of` against the prediction of the 8x8 from (`x`, `y`) on.
    #[inline(always)]
    pub unsafe fn satd8(&self, of: &Tile8, x: i32, y: i32) -> i32 {
        let of = if self.on_the_left() {
            &of.columns
        } else {
            &of.rows
        };
        satd8(|j| {
            let v = unsafe { self.line::<8>(x, y, j) };
            let s = of[j as usize];
            let less = |i: usize| s[i] - (v[i] + (v[i + 4] << 16));
            [less(0), less(1), less(2), less(3)]
        })
    }

    /// The same of a block of 4x4.
    #[inline(always)]
    pub unsafe fn satd4(&self, of: &Tile4) -> i32 {
        let of = if self.on_the_left() {
            &of.columns
        } else {
            &of.rows
        };
        satd4(|j| {
            let v = unsafe { self.line::<4>(0, 0, j) };
            let s = of[j as usize];
            let less = |i: usize| s[i] - (v[i] + (v[i + 2] << 16));
            [less(0), less(1)]
        })
    }

    /// The 4x4 samples from (`x`, `y`) on, by rows.
    #[inline(always)]
    pub unsafe fn tile(&self, x: i32, y: i32) -> [[i32; 4]; 4] {
        unsafe {
            let of = |i: i32| self.line::<4>(x, y, i);
            let v = [of(0), of(1), of(2), of(3)];
            if !self.on_the_left() {
                return v;
            }
            let of = |i: usize| [v[0][i], v[1][i], v[2][i], v[3][i]];
            [of(0), of(1), of(2), of(3)]
        }
    }
}

/// 8x8 samples of the source, by rows and by columns, two in a number as
/// [`satd8`] wants them.
pub(crate) struct Tile8 {
    rows: [[i32; 4]; 8],
    columns: [[i32; 4]; 8],
}

impl Tile8 {
    #[inline(always)]
    #[allow(
        clippy::cast_ptr_alignment,
        reason = "rows and columns are taken at multiples of four samples"
    )]
    pub unsafe fn load(at: *const u16, stride: usize) -> Tile8 {
        // Four samples at a time.
        let of =
            |y: usize, x: usize| unsafe { u64::from_le(*at.add(y * stride + 4 * x).cast::<u64>()) };
        let row = |y: usize| [of(y, 0), of(y, 1)];
        let v = [
            row(0),
            row(1),
            row(2),
            row(3),
            row(4),
            row(5),
            row(6),
            row(7),
        ];
        let one = |y: usize, x: usize| (v[y][x >> 2] >> (16 * (x & 3)) & 0xffff) as i32;
        let rows = |y: usize| {
            let of = |x: usize| one(y, x) | one(y, x + 4) << 16;
            [of(0), of(1), of(2), of(3)]
        };
        let columns = |x: usize| {
            let of = |y: usize| one(y, x) | one(y + 4, x) << 16;
            [of(0), of(1), of(2), of(3)]
        };
        Tile8 {
            rows: [
                rows(0),
                rows(1),
                rows(2),
                rows(3),
                rows(4),
                rows(5),
                rows(6),
                rows(7),
            ],
            columns: [
                columns(0),
                columns(1),
                columns(2),
                columns(3),
                columns(4),
                columns(5),
                columns(6),
                columns(7),
            ],
        }
    }
}

/// The same of 4x4, for [`satd4`].
pub(crate) struct Tile4 {
    rows: [[i32; 2]; 4],
    columns: [[i32; 2]; 4],
}

impl Tile4 {
    #[inline(always)]
    pub unsafe fn load(at: *const u16, stride: usize) -> Tile4 {
        let one = |y: usize, x: usize| unsafe { i32::from(*at.add(y * stride + x)) };
        let rows = |y: usize| [one(y, 0) | one(y, 2) << 16, one(y, 1) | one(y, 3) << 16];
        let columns = |x: usize| [one(0, x) | one(2, x) << 16, one(1, x) | one(3, x) << 16];
        Tile4 {
            rows: [rows(0), rows(1), rows(2), rows(3)],
            columns: [columns(0), columns(1), columns(2), columns(3)],
        }
    }
}

/// The bits of a luma mode: the likely ones, and the rest.
#[inline(always)]
fn mode_bits(mode: u32) -> f32 {
    if mode == 0 || mode == 1 || mode == 26 || mode == 10 {
        2.5
    } else {
        5.0
    }
}

/// The transform sizes there are.
#[inline(always)]
pub(crate) fn transform_sizes(p: &HevcEncPicture) -> u32 {
    p.pic.log2_ctb - 1
}

/// A transform block of `1 << log2`: number, position in blocks.
#[derive(Clone, Copy)]
struct Place {
    s: usize,
    log2: u32,
    index: usize,
    bx: u32,
    by: u32,
}

impl Place {
    #[inline(always)]
    fn whole(&self, p: &HevcEncPicture) -> bool {
        (self.bx + 1) << self.log2 <= p.pic.width[0]
            && (self.by + 1) << self.log2 <= p.pic.height[0]
    }

    /// Where its line is.
    #[inline(always)]
    unsafe fn line(&self, p: &HevcEncPicture) -> *mut u16 {
        let n = 8usize << self.log2;
        unsafe { (*p.lines.get_unchecked(self.s)).add(self.index * (n + 8)) }
    }

    /// Its first source sample.
    #[inline(always)]
    unsafe fn source(&self, p: &HevcEncPicture) -> *const u16 {
        let at = (self.by << self.log2) * p.pic.width[0] + (self.bx << self.log2);
        unsafe { p.src[0].add(at as usize).cast_const() }
    }
}

/// The block of `4 << s` samples that covers 8x8 samples `cell`, or, for
/// 4x4, their number `i`.
#[inline(always)]
fn place_of(p: &HevcEncPicture, s: u32, cell: u32, i: u32) -> Place {
    if s == 0 {
        let (bx, by) = quarter_at(p, cell, i);
        return Place {
            s: 0,
            log2: 2,
            index: quarter(p, cell, i),
            bx,
            by,
        };
    }
    let wide = (p.pic.width[0] >> 3).max(1);
    let b = block(p, s + 2, (cell % wide) >> (s - 1), (cell / wide) >> (s - 1));
    Place {
        s: s as usize,
        log2: s + 2,
        index: b.index,
        bx: b.bx,
        by: b.by,
    }
}

/// The items of [`hevc_enc_lines`] per 8x8 samples and transform size.
const LINE_ITEMS: u32 = 16;

/// The items of [`hevc_enc_lines`].
#[inline(always)]
#[must_use]
pub fn line_items(p: &HevcEncPicture) -> u32 {
    LINE_ITEMS * cells(p) * transform_sizes(p)
}

/// Writes the lines of source samples around the blocks of every transform
/// size.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_lines(p: &HevcEncPicture, item: u32) {
    let of = (LINE_ITEMS * cells(p)).max(1);
    let (s, item) = (item / of, item % of);
    let (cell, j) = (item / LINE_ITEMS, item % LINE_ITEMS);
    let (w, h) = (p.pic.width[0], p.pic.height[0]);
    // Four blocks of 4x4 have four parts each; of a larger one its 8x8
    // samples have some parts each, more than there are.
    let b = place_of(p, s, cell, j >> 2);
    let part = if s == 0 {
        j & 3
    } else {
        let k = s - 1;
        let m = (1 << k) - 1;
        let wide = (w >> 3).max(1);
        let at = (((cell / wide) & m) << k) + ((cell % wide) & m);
        at * LINE_ITEMS + j
    } as usize;
    let n = 1usize << b.log2;
    if part >= parts_of_line(n) || !b.whole(p) {
        return;
    }
    unsafe {
        let (left, top) = neighbours(
            p.pic.log2_ctb,
            (w as i32, h as i32),
            (b.bx << b.log2) as i32,
            (b.by << b.log2) as i32,
            n as i32,
        );
        let e = Edge {
            at: b.source(p),
            stride: w as usize,
            n,
            left: left as usize,
            top: top as usize,
            depth: p.pic.bit_depth[0] as i32,
        };
        write_line(&e, part, b.line(p));
    }
}

/// The modes weighed first: planar, DC and every fourth direction.
const FIRST: u32 = 11;
/// How many more, around the best of those.
const SECOND: u32 = 6;

/// Candidate `c` of the first round, or the second around `angle`.
#[inline(always)]
fn mode_candidate(second: bool, c: u32, angle: u32) -> Option<u32> {
    if !second {
        return Some(if c < 2 { c } else { 4 * c - 6 });
    }
    let by = [-3, -2, -1, 1, 2, 3];
    let mode = angle as i32 + by[c as usize % 6];
    if (2..=34).contains(&mode) {
        Some(mode as u32)
    } else {
        None
    }
}

/// Where in a row of [`HevcEncPicture::satd`] the 8x8 samples `cell` of
/// blocks of `4 << s` are, or 4x4 number `at` for the smallest.
#[inline(always)]
fn satd_place(p: &HevcEncPicture, s: usize, at: usize) -> usize {
    if s == 0 {
        at
    } else {
        (s + 3) * cells(p) as usize + at
    }
}

/// The length of such a row, in 8x8 samples.
pub(crate) const MODE_ROW: usize = 7;

/// The SATD of 8x8 samples of a block, of every transform size, predicted by
/// planar, DC and some directions (`p.pass` 0) or by those around the best
/// of them (1).
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_mode_tiles(p: &HevcEncPicture, item: u32) {
    let small = 4 * cells(p);
    unsafe {
        if item < small {
            let Some(b) = transform_of_all(p, item) else {
                return;
            };
            if b.whole(p) {
                let of = Tile4::load(b.source(p), p.pic.width[0] as usize);
                weigh_modes(p, &b, b.index, |i| i.satd4(&of));
            }
            return;
        }
        let of = cells(p).max(1);
        let (k, cell) = ((item - small) / of, (item - small) % of);
        let b = place_of(p, k + 1, cell, 0);
        if b.whole(p) {
            let (x, y) = within(p, k, cell);
            let w = p.pic.width[0] as usize;
            let of = Tile8::load(b.source(p).add(y as usize * w + x as usize), w);
            weigh_modes(p, &b, cell as usize, |i| i.satd8(&of, x, y));
        }
    }
}

/// Where cell `cell` begins in its block of `8 << k` samples.
#[inline(always)]
fn within(p: &HevcEncPicture, k: u32, cell: u32) -> (i32, i32) {
    let wide = (p.pic.width[0] >> 3).max(1);
    let m = (1 << k) - 1;
    (
        (8 * ((cell % wide) & m)) as i32,
        (8 * ((cell / wide) & m)) as i32,
    )
}

/// Writes what `cost` gives for each mode that round `p.pass` weighs, for
/// tile `at` of block `b`.
#[inline(always)]
unsafe fn weigh_modes(p: &HevcEncPicture, b: &Place, at: usize, cost: impl Fn(&Intra) -> i32) {
    let second = p.pass != 0;
    let depth = p.pic.bit_depth[0] as i32;
    unsafe {
        let angle = (*(*p.modes.get_unchecked(b.s)).add(b.index)).mode;
        let to = p.satd.add(satd_place(p, b.s, at));
        let count = if second { SECOND } else { FIRST };
        let mut c = 0;
        while c < count {
            if let Some(mode) = mode_candidate(second, c, angle) {
                let i = Intra::new(b.line(p), b.log2, true, mode, depth);
                let to = to.add(c as usize * MODE_ROW * cells(p) as usize);
                *to = (cost(&i) >> (depth - 8)) as u16;
            }
            c += 1;
        }
    }
}

/// The items of a kernel that has one per block of each transform size.
#[inline(always)]
#[must_use]
pub fn every_transform(p: &HevcEncPicture) -> u32 {
    4 * cells(p) + every_block(p)
}

/// Item `item` of them.
#[inline(always)]
fn transform_of_all(p: &HevcEncPicture, item: u32) -> Option<Place> {
    let small = 4 * cells(p);
    if item < small {
        let wide = blocks(p.pic.width[0], 2).max(1);
        return Some(Place {
            s: 0,
            log2: 2,
            index: item as usize,
            bx: item % wide,
            by: item / wide,
        });
    }
    let b = block_of_all(p, item - small)?;
    Some(Place {
        s: b.k + 1,
        log2: b.log2,
        index: b.index,
        bx: b.bx,
        by: b.by,
    })
}

/// Keeps the luma modes of least SATD plus bits for a block after round
/// `p.pass` of [`hevc_enc_mode_tiles`], and the best direction.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_modes(p: &HevcEncPicture, item: u32) {
    let Some(b) = transform_of_all(p, item) else {
        return;
    };
    let second = p.pass != 0;
    unsafe {
        let out = &mut *(*p.modes.get_unchecked(b.s)).add(b.index);
        if !b.whole(p) {
            out.cost = NEVER;
            return;
        }
        let row = MODE_ROW * cells(p) as usize;
        let (mut cost, mut modes) = if second {
            (out.satd, out.modes)
        } else {
            ([NEVER; MODES_TRIED], [0; MODES_TRIED])
        };
        let mut angle = (NEVER, 18);
        let count = if second { SECOND } else { FIRST };
        let mut c = 0;
        while c < count {
            if let Some(mode) = mode_candidate(second, c, out.mode) {
                let at = |cell: usize| *p.satd.add(c as usize * row + satd_place(p, b.s, cell));
                let mut sum = 0u32;
                if b.s == 0 {
                    sum = u32::from(at(b.index));
                } else {
                    block(p, b.log2, b.bx, b.by).cells(p, |i| sum += u32::from(at(i)));
                }
                let v = sum as f32 + p.lambda_satd * mode_bits(mode);
                if v < cost[0] {
                    cost = [v, cost[0], cost[1]];
                    modes = [mode, modes[0], modes[1]];
                } else if v < cost[1] {
                    cost = [cost[0], v, cost[1]];
                    modes = [modes[0], mode, modes[1]];
                } else if v < cost[2] {
                    cost[2] = v;
                    modes[2] = mode;
                }
                if mode > 1 && v < angle.0 {
                    angle = (v, mode);
                }
            }
            c += 1;
        }
        out.satd = cost;
        out.modes = modes;
        if !second {
            out.mode = angle.1;
        }
    }
}

/// The residual of 8x8 samples of a block, of every transform size, for the
/// mode that step `p.pass` tries.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_intra_residual(p: &HevcEncPicture, item: u32) {
    // 4x4 samples: a block, or a quarter of a larger one's 8x8.
    let of = (4 * cells(p)).max(1);
    let (s, item) = (item / of, item % of);
    let (b, (x, y)) = if s == 0 {
        let Some(b) = transform_of_all(p, item) else {
            return;
        };
        (b, (0, 0))
    } else {
        let (cell, q) = (item >> 2, item & 3);
        let (x, y) = within(p, s - 1, cell);
        let (x, y) = (x as u32 + 4 * (q & 1), y as u32 + 4 * (q >> 1));
        (place_of(p, s, cell, 0), (x as usize, y as usize))
    };
    if !b.whole(p) {
        return;
    }
    unsafe {
        let mode = tried_mode(p, b.s, b.index, (b.bx, b.by));
        let i = Intra::new(b.line(p), b.log2, true, mode, p.pic.bit_depth[0] as i32);
        let t = trial(p, b.s, b.index, true);
        let w = p.pic.width[0] as usize;
        let n = 1usize << b.log2;
        let src = b.source(p).add(y * w + x);
        put_tile(&i, src, w, (x, y), t.residual.cast_mut().add(y * n + x), n);
    }
}

/// The 4x4 samples at `src` less what is predicted for (`x`, `y`) on.
#[inline(always)]
pub(crate) unsafe fn put_tile(
    i: &Intra,
    src: *const u16,
    stride: usize,
    (x, y): (usize, usize),
    to: *mut i16,
    n: usize,
) {
    unsafe {
        let v = i.tile(x as i32, y as i32);
        put_less(to, src, v[0]);
        put_less(to.add(n), src.add(stride), v[1]);
        put_less(to.add(2 * n), src.add(2 * stride), v[2]);
        put_less(to.add(3 * n), src.add(3 * stride), v[3]);
    }
}

/// Takes the mode that step `p.pass` tried for a block, of every transform
/// size, if coding it costs least so far; or, in the last step, notes what
/// it costs with the mode of the block it is a quarter of.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_tried(p: &HevcEncPicture, item: u32) {
    let Some(b) = transform_of_all(p, item) else {
        return;
    };
    if !b.whole(p) {
        return;
    }
    unsafe {
        let step = p.pass as usize;
        let m = &mut *(*p.modes.get_unchecked(b.s)).add(b.index);
        let c = settle(p, &trial(p, b.s, b.index, true)).cost;
        if step >= MODES_TRIED {
            m.quarter = c;
            return;
        }
        let mode = *m.modes.get_unchecked(step);
        let c = c + p.lambda * mode_bits(mode);
        if step == 0 || c < m.cost {
            m.cost = c;
            m.mode = mode;
        }
    }
}

/// The bits of an intra unit but for its luma mode and levels, and what an
/// estimate from the source leaves out.
const UNIT_BITS: f32 = 9.0;
/// The same of its transform, or its prediction, being in quarters.
const QUARTERS_BITS: f32 = 14.0;

/// Puts together what a block, of every unit size, costs as an intra unit:
/// whole, its transform in quarters or, at 8x8, its prediction.
///
/// # Safety
/// As [`hevc_enc_load`](super::hevc_enc_load).
pub unsafe fn hevc_enc_guess(p: &HevcEncPicture, item: u32) {
    let Some(b) = block_of_all(p, item) else {
        return;
    };
    unsafe {
        // Written field by field: see `HevcEncMotion::refs`.
        let out = (*p.guess.get_unchecked(b.k)).add(b.index);
        if !b.whole(p) {
            (*out).cost = NEVER;
            return;
        }
        let m = &*(*p.modes.get_unchecked(b.k + 1)).add(b.index);
        let nxn = b.k == 0;
        let whole = m.cost + p.lambda * UNIT_BITS;
        let mut cost = p.lambda * (UNIT_BITS + QUARTERS_BITS);
        if !nxn {
            cost += p.lambda * mode_bits(m.mode);
        }
        let below = *p.modes.get_unchecked(b.k);
        let wide = blocks(p.pic.width[0], b.log2 - 1);
        let quarter = |i: u32| {
            let (x, y) = (2 * b.bx + (i & 1), 2 * b.by + (i >> 1));
            &*below.add((y * wide + x) as usize)
        };
        // Of an inter picture 4x4 blocks were not looked at: they are worth
        // little there, and make the longest chains of blocks that wait for
        // each other.
        if nxn && p.refs[0] > 0 {
            cost = NEVER;
        }
        let mut i = 0;
        while i < 4 && cost < whole {
            let q = quarter(i);
            cost += if nxn { q.cost } else { q.quarter };
            i += 1;
        }
        let split = cost < whole;
        (*out).cost = if split { cost } else { whole };
        (*out).shape = if !split {
            WHOLE
        } else if nxn {
            NXN
        } else {
            QUARTERS
        };
        (*out).chroma = 4;
        let mut i = 0;
        while i < 4 {
            let q = if split && nxn { quarter(i) } else { m };
            *(*out).modes.get_unchecked_mut(i as usize) = q.mode as u8;
            i += 1;
        }
    }
}
