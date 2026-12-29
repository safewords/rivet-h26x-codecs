//! The H.264 reconstruction kernels: inter prediction, intra prediction and
//! residuals, deblocking, and the copies around them.
//!
//! `core` only and self-contained: rivet's `cuda-kernels` crate includes this
//! file by path and compiles it to PTX, so nothing here may name another
//! part of this crate. A kernel is one work item's body; the items of a
//! launch are independent, and what orders them is the launches (see the
//! module above). Samples are `u16` at every depth. Arithmetic wraps: a
//! corrupt stream may take a value anywhere, and it must not trap a launch.
//!
//! The parameter blocks and commands are `#[repr(C)]` without padding, so
//! that their bytes can be uploaded as they are.

/// Every kernel with its parameter block, handed to `$m`.
macro_rules! h264_kernels {
    ($m:ident, $($a:tt)*) => {
        $m! {
            $($a)*;
            h264_inter(Pic),
            h264_residual(Pic),
            h264_intra(Pic),
            h264_deblock_across(Pic),
            h264_deblock_down(Pic),
            h264_deblock_mbaff(Pic),
            h264_double_field(Copy2),
            h264_pack(Copy2),
        }
    };
}
pub(crate) use h264_kernels;

// ----------------------------------------------------------------------
// Parameter blocks and commands
// ----------------------------------------------------------------------

/// One picture's launches. Planes are Y, Cb, Cr; a picture of separate
/// colour planes has three luma-shaped ones.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pic {
    /// The picture's sample buffer, which [`Blk::off`] and [`Edge::off`]
    /// count from.
    pub cur: *mut u16,
    /// The reference pictures [`Mc::refs`] name.
    pub views: *const View,
    /// Inter commands.
    pub mc: *const Mc,
    /// Weights, [`Mc::weight`] counting from 1.
    pub weights: *const Weight,
    /// Residual commands (`h264_residual`).
    pub residual: *const Blk,
    /// Intra commands (`h264_intra`), by level.
    pub intra: *const Blk,
    /// Residual values of both.
    pub coefs: *const i16,
    /// Deblocking records (`h264_deblock_across`), by level.
    pub deblock: *const DbMb,
    /// Edge ranges (`h264_deblock_mbaff`), by level.
    pub ranges: *const Range,
    /// The edges they hold.
    pub edges: *const Edge,
    /// Where each plane starts in a sample buffer, in samples.
    pub plane_off: [u32; 3],
    /// Each plane's stride in the frame, in samples.
    pub stride: [u32; 3],
    /// Each plane's width.
    pub width: [u32; 3],
    /// Each plane's height, the frame's.
    pub height: [u32; 3],
    /// Each plane's largest sample value.
    pub max: [i32; 3],
    /// A macroblock's height in each plane.
    pub mb_h: [u32; 3],
    /// Which picture this is: 0 / 1 a field, 2 a frame.
    pub parity: u32,
    /// The planes an [`Mc`] or a [`DbMb`] stands for: 3, or 1 when the
    /// picture has one or codes each on its own.
    pub planes: u32,
    /// log2 of the horizontal and vertical chroma subsampling.
    pub sub_x: u32,
    /// See `sub_x`.
    pub sub_y: u32,
    /// Chroma planes are filtered and interpolated as luma is (4:4:4).
    pub luma_style: u32,
    /// 8-bit streams: transforms in wrapping 16-bit arithmetic.
    pub narrow: u32,
}

/// A reference picture: a frame, or one field of it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    /// The frame's sample buffer.
    pub data: *const u16,
    /// 0 / 1 a field, 2 the frame.
    pub parity: u32,
    /// Zero.
    pub pad: u32,
}

/// Predict one block of at most 8x8 luma samples and its chroma.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mc {
    /// Luma position in the picture (in the field, for a field macroblock).
    pub x: u16,
    /// See `x`.
    pub y: u16,
    /// Per list, the vector (x, y).
    pub mv: [[i16; 2]; 2],
    /// Per list, the view, or [`NO_REF`].
    pub refs: [u8; 2],
    /// Luma width and height, 4 or 8 each: `w | h << 4`.
    pub size: u8,
    /// Bits 0-1: 0 / 1 a field macroblock of that parity in a frame, 2 none.
    /// Bits 2-3: the plane, in a picture of separate colour planes.
    pub flags: u8,
    /// 0 for default weighting, else an entry of [`Pic::weights`] plus one.
    pub weight: u32,
}

/// No reference in this list.
pub const NO_REF: u8 = 0xff;

/// Explicit or implicit weights, per plane and list.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Weight {
    /// `logWD`.
    pub log_wd: [i32; 3],
    /// Weights.
    pub w: [[i32; 2]; 3],
    /// Offsets, at the sample depth.
    pub o: [[i32; 2]; 3],
}

/// A block to predict (from its neighbours) and add a residual to, or only
/// the latter.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blk {
    /// The first sample of the predicted block, in [`Pic::cur`].
    pub off: u32,
    /// Samples from one of its rows to the next.
    pub stride: u32,
    /// Where the residual's values start in [`Pic::coefs`]; the value itself
    /// for [`T_DC4`] and [`T_DC8`].
    pub coef: u32,
    /// `T_*`, `WIDE`, the plane, `P_*`, the mode, and what is available.
    pub flags: u32,
}

/// No residual.
pub const T_NONE: u32 = 0;
/// Add one value to a 4x4 block.
pub const T_DC4: u32 = 1;
/// Add one value to an 8x8 block.
pub const T_DC8: u32 = 2;
/// Add the inverse transform of 16 coefficients.
pub const T_IDCT4: u32 = 3;
/// Add the inverse transform of 64 coefficients.
pub const T_IDCT8: u32 = 4;
/// Add 16 values.
pub const T_ADD4: u32 = 5;
/// Add 64 values.
pub const T_ADD8: u32 = 6;
/// Store 64 samples (`I_PCM`).
pub const T_SET8: u32 = 7;
/// An SP / SI luma block: QP, QS and whether it switches, then 16 levels.
pub const T_SP4: u32 = 8;
/// An SP / SI 4:2:0 chroma block: the same, 4 DC levels, then 4x16.
pub const T_SPC: u32 = 9;
/// The residual's values are 32 bits wide, low half first.
pub const WIDE: u32 = 1 << 4;
/// Shift of the plane (2 bits).
pub const S_PLANE: u32 = 5;
/// Shift of the prediction class (3 bits).
pub const S_PRED: u32 = 8;
/// `Intra_4x4`.
pub const P_4X4: u32 = 1;
/// `Intra_8x8`.
pub const P_8X8: u32 = 2;
/// One 4x4 block of an `Intra_16x16` macroblock.
pub const P_16X16: u32 = 3;
/// One 4x4 block of an 8x8 chroma prediction.
pub const P_C8: u32 = 4;
/// One 4x4 block of an 8x16 chroma prediction.
pub const P_C16: u32 = 5;
/// Shift of the mode (4 bits), in the numbering of the class.
pub const S_MODE: u32 = 11;
/// Samples above are available, and read.
pub const A_TOP: u32 = 1 << 15;
/// Samples to the left.
pub const A_LEFT: u32 = 1 << 16;
/// The sample above and to the left.
pub const A_TL: u32 = 1 << 17;
/// Samples above and to the right.
pub const A_TR: u32 = 1 << 18;
/// Shift of the four chroma block rows' left availability (DC only).
pub const S_ROWS: u32 = 19;
/// Shift of the 4x4 block's column in the predicted block (2 bits).
pub const S_BX: u32 = 23;
/// Shift of its row (2 bits).
pub const S_BY: u32 = 25;

/// The edges of one macroblock outside MBAFF frames.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DbMb {
    /// Macroblock position.
    pub x: u16,
    /// See `x`.
    pub y: u16,
    /// Strengths of the vertical edges, four bits per four lines.
    pub v: [u16; 4],
    /// Strengths of the horizontal edges.
    pub h: [u16; 4],
    /// The macroblock's QP in each plane.
    pub qp: [i8; 3],
    /// The left neighbour's.
    pub qp_left: [i8; 3],
    /// The upper neighbour's.
    pub qp_above: [i8; 3],
    /// `FilterOffsetA`.
    pub offset_a: i8,
    /// `FilterOffsetB`.
    pub offset_b: i8,
    /// Bit 0: the 8x8 transform (no luma edges between). Bits 1-2: the
    /// plane, in a picture of separate colour planes.
    pub flags: u8,
}

/// The edges of one plane of one macroblock of an MBAFF frame, in order.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Range {
    /// The first, in [`Pic::edges`].
    pub first: u32,
    /// How many.
    pub count: u32,
}

/// One edge: `4 * lines` lines of samples across it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    /// The first line's q0, in [`Pic::cur`].
    pub off: u32,
    /// Samples from one line to the next.
    pub along: u32,
    /// Samples from q0 to q1.
    pub across: u32,
    /// Strengths, four bits per `lines` lines.
    pub bs: u16,
    /// Lines per strength.
    pub lines: u8,
    /// The plane.
    pub plane: u8,
    /// The two sides' average QP.
    pub qp: i8,
    /// `FilterOffsetA`.
    pub offset_a: i8,
    /// `FilterOffsetB`.
    pub offset_b: i8,
    /// 1: filtered as chroma.
    pub chroma: u8,
}

/// Rows copied out of a picture, or within it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Copy2 {
    /// The picture.
    pub src: *mut u16,
    /// The packed output (`h264_pack`).
    pub out: *mut u8,
    /// Where each plane's first row starts, in samples.
    pub src_off: [u32; 3],
    /// Each plane's stride, in samples.
    pub stride: [u32; 3],
    /// Samples copied per row.
    pub width: [u32; 3],
    /// Rows per plane (0 for one that does not exist).
    pub rows: [u32; 3],
    /// Where each plane starts in the output, in bytes.
    pub out_off: [u32; 3],
    /// Bytes per output sample.
    pub bytes: u32,
    /// The field that exists (`h264_double_field`).
    pub present: u32,
    /// Samples per item.
    pub chunk: u32,
}

// ----------------------------------------------------------------------
// Small things
// ----------------------------------------------------------------------

#[inline(always)]
pub(crate) fn clip(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
pub(crate) fn abs(v: i32) -> i32 {
    if v < 0 { v.wrapping_neg() } else { v }
}

/// `(a / b, a % b)`; for 0, which is never asked, no panic: the PTX is made
/// without `core`'s code, so nothing here may keep one.
#[inline(always)]
#[allow(clippy::manual_checked_ops)]
pub(crate) fn split(a: u32, b: u32) -> (u32, u32) {
    if b == 0 { (0, 0) } else { (a / b, a % b) }
}

/// The sample at `p + i`.
#[inline(always)]
pub(crate) unsafe fn at(p: *const u16, i: isize) -> i32 {
    unsafe { i32::from(*p.offset(i)) }
}

// ----------------------------------------------------------------------
// Inter prediction (8.4.2)
// ----------------------------------------------------------------------

#[inline(always)]
pub(crate) fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

/// The luma window of an 8x8 block: 13 x 13.
const WIN: usize = 13;

/// A plane of a reference picture.
#[derive(Clone, Copy)]
struct Src {
    data: *const u16,
    stride: isize,
    width: i32,
    height: i32,
}

impl Src {
    /// The rows of `win` from `(x, y)`, clamped to the picture.
    #[inline(always)]
    unsafe fn window(&self, x: i32, y: i32, w: usize, h: usize, win: &mut [u16; WIN * WIN]) {
        let mut j = 0;
        while j < h {
            let yy = clip(y + j as i32, 0, self.height - 1) as isize;
            // SAFETY: a clamped position is inside the plane.
            let row = unsafe { self.data.offset(yy * self.stride) };
            let mut i = 0;
            while i < w {
                let xx = clip(x + i as i32, 0, self.width - 1) as isize;
                win[j * WIN + i] = unsafe { *row.offset(xx) };
                i += 1;
            }
            j += 1;
        }
    }
}

/// Luma interpolation (8.4.2.2.1) of the `w x h` block at integer position
/// `(x, y)` and quarter-sample fraction `(fx, fy)`.
#[inline(always)]
unsafe fn luma(
    src: &Src,
    (x, y): (i32, i32),
    (fx, fy): (i32, i32),
    (w, h): (usize, usize),
    max: i32,
    out: &mut [u16; 64],
) {
    let mut win = [0u16; WIN * WIN];
    // SAFETY: the caller's.
    unsafe { src.window(x - 2, y - 2, w + 5, h + 5, &mut win) };
    let g = |i: usize, j: usize| i32::from(win[(j + 2) * WIN + i + 2]);
    // The horizontal filter at block column `i`, window row `j`.
    let b1 = |i: usize, j: usize| {
        let o = j * WIN + i;
        tap6(
            i32::from(win[o]),
            i32::from(win[o + 1]),
            i32::from(win[o + 2]),
            i32::from(win[o + 3]),
            i32::from(win[o + 4]),
            i32::from(win[o + 5]),
        )
    };
    // The vertical one at window column `i`, block row `j`.
    let h1 = |i: usize, j: usize| {
        let o = j * WIN + i;
        tap6(
            i32::from(win[o]),
            i32::from(win[o + WIN]),
            i32::from(win[o + 2 * WIN]),
            i32::from(win[o + 3 * WIN]),
            i32::from(win[o + 4 * WIN]),
            i32::from(win[o + 5 * WIN]),
        )
    };
    // Where the odd fractions look: the nearer row and column.
    let (right, below) = (usize::from(fx == 3), usize::from(fy == 3));
    if (fx == 2 && fy != 0) || (fy == 2 && fx != 0) {
        // The centre sample, filtered down over the rows' intermediates;
        // averaged with a half sample beside it where the other is odd.
        let mut mid = [0i32; WIN * 8];
        let mut j = 0;
        while j < h + 5 {
            let mut i = 0;
            while i < w {
                mid[j * 8 + i] = b1(i, j);
                i += 1;
            }
            j += 1;
        }
        let mut j = 0;
        while j < h {
            let mut i = 0;
            while i < w {
                let o = j * 8 + i;
                let c = tap6(
                    mid[o],
                    mid[o + 8],
                    mid[o + 16],
                    mid[o + 24],
                    mid[o + 32],
                    mid[o + 40],
                );
                let mut v = clip((c + 512) >> 10, 0, max);
                if fy != 2 {
                    let b = clip((mid[o + (2 + below) * 8] + 16) >> 5, 0, max);
                    v = (v + b + 1) >> 1;
                } else if fx != 2 {
                    let hh = clip((h1(i + 2 + right, j) + 16) >> 5, 0, max);
                    v = (v + hh + 1) >> 1;
                }
                out[o] = v as u16;
                i += 1;
            }
            j += 1;
        }
        return;
    }
    let mut j = 0;
    while j < h {
        let mut i = 0;
        while i < w {
            let v = if fx == 0 && fy == 0 {
                g(i, j)
            } else if fy == 0 {
                let b = clip((b1(i, j + 2) + 16) >> 5, 0, max);
                if fx == 2 {
                    b
                } else {
                    (b + g(i + right, j) + 1) >> 1
                }
            } else if fx == 0 {
                let hh = clip((h1(i + 2, j) + 16) >> 5, 0, max);
                if fy == 2 {
                    hh
                } else {
                    (hh + g(i, j + below) + 1) >> 1
                }
            } else {
                let b = clip((b1(i, j + 2 + below) + 16) >> 5, 0, max);
                let hh = clip((h1(i + 2 + right, j) + 16) >> 5, 0, max);
                (b + hh + 1) >> 1
            };
            out[j * 8 + i] = v as u16;
            i += 1;
        }
        j += 1;
    }
}

/// Chroma interpolation (8.4.2.2.2), at eighths `(fx, fy)`.
#[inline(always)]
unsafe fn chroma(
    src: &Src,
    (x, y): (i32, i32),
    (fx, fy): (i32, i32),
    (w, h): (usize, usize),
    out: &mut [u16; 64],
) {
    let (a, b, c, d) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    let mut j = 0;
    while j < h {
        let y0 = clip(y + j as i32, 0, src.height - 1) as isize;
        let y1 = clip(y + j as i32 + 1, 0, src.height - 1) as isize;
        let mut i = 0;
        while i < w {
            let x0 = clip(x + i as i32, 0, src.width - 1) as isize;
            let x1 = clip(x + i as i32 + 1, 0, src.width - 1) as isize;
            // SAFETY: clamped positions are inside the plane.
            let v = unsafe {
                a * at(src.data, y0 * src.stride + x0)
                    + b * at(src.data, y0 * src.stride + x1)
                    + c * at(src.data, y1 * src.stride + x0)
                    + d * at(src.data, y1 * src.stride + x1)
            };
            out[j * 8 + i] = ((v + 32) >> 6) as u16;
            i += 1;
        }
        j += 1;
    }
}

/// Predicts one plane of one [`Mc`]: item `planes * command + plane`.
///
/// # Safety
/// `p` describes live buffers, and `item` is a command of theirs.
pub unsafe fn h264_inter(p: &Pic, item: u32) {
    let (index, sub) = split(item, p.planes);
    // SAFETY: the caller's.
    let c = unsafe { *p.mc.add(index as usize) };
    let plane = (sub + (u32::from(c.flags) >> 2 & 3)) as usize;
    if plane > 2 {
        return;
    }
    let (w, h) = (u32::from(c.size & 15), u32::from(c.size >> 4));
    let as_luma = plane == 0 || p.luma_style != 0;
    let (sx, sy) = if as_luma { (0, 0) } else { (p.sub_x, p.sub_y) };
    let (pw, ph) = ((w >> sx) as usize, (h >> sy) as usize);
    if pw > 8 || ph > 8 {
        return;
    }
    let max = p.max[plane];
    let field_mb = u32::from(c.flags & 3);
    // The parity the chroma vector offset compares the reference's with.
    let parity = if field_mb < 2 { field_mb } else { p.parity };
    let mut pred = [[0u16; 64]; 2];
    let mut list = 0;
    while list < 2 {
        if c.refs[list] != NO_REF {
            // SAFETY: the recorder made the view.
            let v = unsafe { *p.views.add(c.refs[list] as usize) };
            let stride = p.stride[plane];
            let base = p.plane_off[plane] + if v.parity == 1 { stride } else { 0 };
            let field = u32::from(v.parity < 2);
            let src = Src {
                // SAFETY: inside the reference's buffer.
                data: unsafe { v.data.add(base as usize) },
                stride: (stride << field) as isize,
                width: p.width[plane] as i32,
                height: (p.height[plane] >> field) as i32,
            };
            let (mx, my) = (i32::from(c.mv[list][0]), i32::from(c.mv[list][1]));
            if as_luma {
                let pos = (i32::from(c.x) + (mx >> 2), i32::from(c.y) + (my >> 2));
                // SAFETY: `src` is a live plane.
                unsafe { luma(&src, pos, (mx & 3, my & 3), (pw, ph), max, &mut pred[list]) };
            } else {
                let mut my = my;
                if sy == 1 && parity < 2 && v.parity < 2 && v.parity != parity {
                    // Table 8-10: fields of opposite parity are half a
                    // chroma row apart.
                    my += if parity == 1 { 2 } else { -2 };
                }
                let x = (i32::from(c.x) >> 1) + (mx >> 3);
                let (y, fy) = if sy == 1 {
                    ((i32::from(c.y) >> 1) + (my >> 3), my & 7)
                } else {
                    (i32::from(c.y) + (my >> 2), (my & 3) << 1)
                };
                // SAFETY: as above.
                unsafe { chroma(&src, (x, y), (mx & 7, fy), (pw, ph), &mut pred[list]) };
            }
        }
        list += 1;
    }
    // Where it goes: a field macroblock's rows are every other of the frame.
    let own = u32::from(p.parity < 2) + u32::from(field_mb < 2);
    let first = if own > 0 { parity } else { 0 };
    let stride = (p.stride[plane] << own) as usize;
    let off = p.plane_off[plane] as usize
        + (first * p.stride[plane]) as usize
        + (c.y as usize >> sy) * stride
        + (c.x as usize >> sx);
    // SAFETY: the block is inside the picture.
    let dst = unsafe { p.cur.add(off) };
    let both = c.refs[0] != NO_REF && c.refs[1] != NO_REF;
    let one = usize::from(c.refs[0] == NO_REF);
    let weight = if c.weight != 0 {
        // SAFETY: the recorder made the entry.
        let w = unsafe { &*p.weights.add(c.weight as usize - 1) };
        Some((w.log_wd[plane] as u32 & 15, w.w[plane], w.o[plane]))
    } else {
        None
    };
    let mut j = 0;
    while j < ph {
        let mut i = 0;
        while i < pw {
            let (a, b) = (i32::from(pred[0][j * 8 + i]), i32::from(pred[1][j * 8 + i]));
            let s = i32::from(pred[one][j * 8 + i]);
            let v = match (both, weight) {
                (false, None) => s,
                (true, None) => (a + b + 1) >> 1,
                (false, Some((log_wd, w, o))) => {
                    let v = s.wrapping_mul(w[one]);
                    let v = if log_wd >= 1 {
                        v.wrapping_add(1 << (log_wd - 1)) >> log_wd
                    } else {
                        v
                    };
                    clip(v.wrapping_add(o[one]), 0, max)
                }
                (true, Some((log_wd, w, o))) => {
                    let v = a
                        .wrapping_mul(w[0])
                        .wrapping_add(b.wrapping_mul(w[1]))
                        .wrapping_add(1 << log_wd)
                        >> (log_wd + 1);
                    clip(v.wrapping_add((o[0] + o[1] + 1) >> 1), 0, max)
                }
            };
            // SAFETY: as above.
            unsafe { *dst.add(j * stride + i) = v as u16 };
            i += 1;
        }
        j += 1;
    }
}

// ----------------------------------------------------------------------
// Residuals (8.5, 8.6)
// ----------------------------------------------------------------------

/// Value `i` of a residual that starts at `c`.
#[inline(always)]
unsafe fn coef(c: *const i16, wide: bool, i: usize) -> i32 {
    // SAFETY: the caller's.
    unsafe {
        if wide {
            i32::from(*c.add(2 * i) as u16) | (i32::from(*c.add(2 * i + 1)) << 16)
        } else {
            i32::from(*c.add(i))
        }
    }
}

/// `v` as a register of the transform holds it: 16 bits for 8-bit samples,
/// as the software kernels have it.
#[inline(always)]
pub(crate) fn reg(v: i32, narrow: bool) -> i32 {
    if narrow { i32::from(v as i16) } else { v }
}

/// One dimension of the 4x4 inverse transform.
#[inline(always)]
pub(crate) fn idct4(d: [i32; 4], n: bool) -> [i32; 4] {
    let e0 = d[0].wrapping_add(d[2]);
    let e1 = d[0].wrapping_sub(d[2]);
    let e2 = (d[1] >> 1).wrapping_sub(d[3]);
    let e3 = d[1].wrapping_add(d[3] >> 1);
    [
        reg(e0.wrapping_add(e3), n),
        reg(e1.wrapping_add(e2), n),
        reg(e1.wrapping_sub(e2), n),
        reg(e0.wrapping_sub(e3), n),
    ]
}

/// One dimension of the 8x8 inverse transform.
#[inline(always)]
pub(crate) fn idct8(d: [i32; 8], n: bool) -> [i32; 8] {
    let a0 = d[0].wrapping_add(d[4]);
    let a4 = d[0].wrapping_sub(d[4]);
    let a2 = (d[2] >> 1).wrapping_sub(d[6]);
    let a6 = d[2].wrapping_add(d[6] >> 1);
    let b0 = a0.wrapping_add(a6);
    let b2 = a4.wrapping_add(a2);
    let b4 = a4.wrapping_sub(a2);
    let b6 = a0.wrapping_sub(a6);
    let a1 = d[5]
        .wrapping_sub(d[3])
        .wrapping_sub(d[7])
        .wrapping_sub(d[7] >> 1);
    let a3 = d[1]
        .wrapping_add(d[7])
        .wrapping_sub(d[3])
        .wrapping_sub(d[3] >> 1);
    let a5 = d[7]
        .wrapping_sub(d[1])
        .wrapping_add(d[5])
        .wrapping_add(d[5] >> 1);
    let a7 = d[3]
        .wrapping_add(d[5])
        .wrapping_add(d[1])
        .wrapping_add(d[1] >> 1);
    // Shifted next, so cut to the register first.
    let (a1, a3, a5, a7) = (reg(a1, n), reg(a3, n), reg(a5, n), reg(a7, n));
    let b1 = a1.wrapping_add(a7 >> 2);
    let b7 = a7.wrapping_sub(a1 >> 2);
    let b3 = a3.wrapping_add(a5 >> 2);
    let b5 = (a3 >> 2).wrapping_sub(a5);
    [
        reg(b0.wrapping_add(b7), n),
        reg(b2.wrapping_add(b5), n),
        reg(b4.wrapping_add(b3), n),
        reg(b6.wrapping_add(b1), n),
        reg(b6.wrapping_sub(b1), n),
        reg(b4.wrapping_sub(b3), n),
        reg(b2.wrapping_sub(b5), n),
        reg(b0.wrapping_sub(b7), n),
    ]
}

/// `LevelScale(m, i, j)` of the 2003 text, by position class.
static SP_DEQUANT: [[i32; 3]; 6] = [
    [10, 13, 16],
    [11, 14, 18],
    [13, 16, 20],
    [14, 18, 23],
    [16, 20, 25],
    [18, 23, 29],
];

/// The forward scale of 8.6.1.
static SP_QUANT: [[i32; 3]; 6] = [
    [13107, 8066, 5243],
    [11916, 7490, 4660],
    [10082, 6554, 4194],
    [9362, 5825, 3647],
    [8192, 5243, 3355],
    [7282, 4559, 2893],
];

/// `A_ij` of 8.6.1.
static SP_A: [i32; 3] = [16, 20, 25];

/// One dimension of the forward 4x4 transform.
#[inline(always)]
pub(crate) fn fdct4(p: [i32; 4]) -> [i32; 4] {
    let (t0, t1, t2, t3) = (p[0] + p[3], p[1] + p[2], p[1] - p[2], p[0] - p[3]);
    [t0 + t1, (t3 << 1) + t2, t0 - t1, t3 - (t2 << 1)]
}

/// The quantisers of an SP / SI block.
#[derive(Clone, Copy)]
struct Sp {
    qp: u32,
    qs: u32,
    switching: bool,
}

impl Sp {
    /// The coefficient `v` of the prediction and the level `lev`, at
    /// position class `c`, requantised with QS; `dc` is 1 for a chroma DC,
    /// which has another bit.
    #[inline(always)]
    fn coefficient(self, v: i32, lev: i32, c: usize, dc: u32) -> i32 {
        let (sp, sr) = (self.qs / 6, (self.qs % 6) as usize);
        let quant = |v: i32| {
            let bits = 15 + dc + sp;
            let q = abs(v)
                .wrapping_mul(SP_QUANT[sr][c])
                .wrapping_add(1 << (bits - 1))
                >> bits;
            if v < 0 { q.wrapping_neg() } else { q }
        };
        let q = if self.switching {
            quant(v).wrapping_add(lev)
        } else {
            let scale = SP_DEQUANT[(self.qp % 6) as usize][c] * SP_A[c];
            quant(v.wrapping_add(lev.wrapping_mul(scale) << (self.qp / 6) >> (6 - dc)))
        };
        q.wrapping_mul(SP_DEQUANT[sr][c]) << sp
    }
}

/// The 4x4 block of `s` at `o` (rows 8 apart), through [`fdct4`] twice.
#[inline(always)]
fn sp_forward(s: &[i32; 64], o: usize) -> [i32; 16] {
    let mut t = [0i32; 16];
    let mut i = 0;
    while i < 4 {
        let r = o + i * 8;
        let f = fdct4([s[r], s[r + 1], s[r + 2], s[r + 3]]);
        let mut k = 0;
        while k < 4 {
            t[i * 4 + k] = f[k];
            k += 1;
        }
        i += 1;
    }
    let mut j = 0;
    while j < 4 {
        let f = fdct4([t[j], t[4 + j], t[8 + j], t[12 + j]]);
        let mut k = 0;
        while k < 4 {
            t[k * 4 + j] = f[k];
            k += 1;
        }
        j += 1;
    }
    t
}

/// The inverse transform of `t` as the 4x4 block of `s` at `o`.
#[inline(always)]
fn sp_inverse(t: &mut [i32; 16], s: &mut [i32; 64], o: usize, max: i32) {
    inverse4(t, false);
    let mut i = 0;
    while i < 16 {
        s[o + (i / 4) * 8 + i % 4] = clip(t[i].wrapping_add(32) >> 6, 0, max);
        i += 1;
    }
}

/// Both dimensions of the 4x4 inverse transform, without the final shift.
#[inline(always)]
pub(crate) fn inverse4(t: &mut [i32; 16], n: bool) {
    let mut i = 0;
    while i < 4 {
        let r = idct4([t[i * 4], t[i * 4 + 1], t[i * 4 + 2], t[i * 4 + 3]], n);
        let mut k = 0;
        while k < 4 {
            t[i * 4 + k] = r[k];
            k += 1;
        }
        i += 1;
    }
    let mut j = 0;
    while j < 4 {
        let r = idct4([t[j], t[4 + j], t[8 + j], t[12 + j]], n);
        let mut k = 0;
        while k < 4 {
            t[k * 4 + j] = r[k];
            k += 1;
        }
        j += 1;
    }
}

/// The side of the square a residual of kind `t` covers.
#[inline(always)]
fn side(t: u32) -> usize {
    match t {
        T_DC8 | T_IDCT8 | T_ADD8 | T_SET8 | T_SPC => 8,
        _ => 4,
    }
}

/// Applies `b`'s residual to the prediction in `s` (rows 8 apart).
#[inline(always)]
unsafe fn residual(p: &Pic, b: &Blk, max: i32, s: &mut [i32; 64]) {
    let kind = b.flags & 15;
    let wide = b.flags & WIDE != 0;
    let n = side(kind);
    let narrow = p.narrow != 0;
    // SAFETY: the caller's; a DC's value is not a position and not read.
    let c = p.coefs.wrapping_add(b.coef as usize);
    match kind {
        T_DC4 | T_DC8 => {
            let mut i = 0;
            while i < n * n {
                let k = ((i / n) * 8 + i % n) & 63;
                s[k] = clip(s[k].wrapping_add(b.coef as i32), 0, max);
                i += 1;
            }
        }
        T_ADD4 | T_ADD8 => {
            let mut i = 0;
            while i < n * n {
                let k = ((i / n) * 8 + i % n) & 63;
                s[k] = clip(s[k].wrapping_add(unsafe { coef(c, wide, i) }), 0, max);
                i += 1;
            }
        }
        T_SET8 => {
            let mut i = 0;
            while i < 64 {
                s[i] = unsafe { coef(c, false, i) };
                i += 1;
            }
        }
        T_IDCT4 => {
            let mut t = [0i32; 16];
            let mut i = 0;
            while i < 16 {
                t[i] = unsafe { coef(c, wide, i) };
                i += 1;
            }
            inverse4(&mut t, narrow);
            let mut i = 0;
            while i < 16 {
                let k = (i / 4) * 8 + i % 4;
                let r = reg(t[i].wrapping_add(32), narrow) >> 6;
                s[k] = clip(s[k].wrapping_add(r), 0, max);
                i += 1;
            }
        }
        T_IDCT8 => {
            let mut t = [0i32; 64];
            let mut i = 0;
            while i < 8 {
                let mut d = [0i32; 8];
                let mut k = 0;
                while k < 8 {
                    d[k] = unsafe { coef(c, wide, i * 8 + k) };
                    k += 1;
                }
                let r = idct8(d, narrow);
                let mut k = 0;
                while k < 8 {
                    t[i * 8 + k] = r[k];
                    k += 1;
                }
                i += 1;
            }
            let mut j = 0;
            while j < 8 {
                let mut d = [0i32; 8];
                let mut k = 0;
                while k < 8 {
                    d[k] = t[k * 8 + j];
                    k += 1;
                }
                let r = idct8(d, narrow);
                let mut k = 0;
                while k < 8 {
                    let v = reg(r[k].wrapping_add(32), narrow) >> 6;
                    let o = k * 8 + j;
                    s[o] = clip(s[o].wrapping_add(v), 0, max);
                    k += 1;
                }
                j += 1;
            }
        }
        T_SP4 | T_SPC => {
            let v = |i: usize| unsafe { coef(c, wide, i) };
            let sp = Sp {
                qp: clip(v(0), 0, 51) as u32,
                qs: clip(v(1), 0, 51) as u32,
                switching: v(2) != 0,
            };
            if kind == T_SP4 {
                let mut t = sp_forward(s, 0);
                let mut i = 0;
                while i < 16 {
                    let class = ((i / 4) & 1) + (i & 1);
                    t[i] = sp.coefficient(t[i], v(3 + i), class, 0);
                    i += 1;
                }
                sp_inverse(&mut t, s, 0, max);
                return;
            }
            let mut t = [[0i32; 16]; 4];
            let mut b = 0;
            while b < 4 {
                t[b] = sp_forward(s, (b / 2) * 32 + (b % 2) * 4);
                b += 1;
            }
            let (a0, a1, a2, a3) = (t[0][0], t[1][0], t[2][0], t[3][0]);
            let mut f = [
                a0 + a1 + a2 + a3,
                a0 - a1 + a2 - a3,
                a0 + a1 - a2 - a3,
                a0 - a1 - a2 + a3,
            ];
            let mut k = 0;
            while k < 4 {
                f[k] = sp.coefficient(f[k], v(3 + k), 0, 1);
                k += 1;
            }
            let sum = |a: i32, b: i32, c: i32, d: i32| {
                a.wrapping_add(b).wrapping_add(c).wrapping_add(d) >> 1
            };
            let neg = |v: i32| v.wrapping_neg();
            t[0][0] = sum(f[0], f[1], f[2], f[3]);
            t[1][0] = sum(f[0], neg(f[1]), f[2], neg(f[3]));
            t[2][0] = sum(f[0], f[1], neg(f[2]), neg(f[3]));
            t[3][0] = sum(f[0], neg(f[1]), neg(f[2]), f[3]);
            let mut b = 0;
            while b < 4 {
                let mut i = 1;
                while i < 16 {
                    let class = ((i / 4) & 1) + (i & 1);
                    t[b][i] = sp.coefficient(t[b][i], v(7 + b * 16 + i), class, 0);
                    i += 1;
                }
                sp_inverse(&mut t[b], s, (b / 2) * 32 + (b % 2) * 4, max);
                b += 1;
            }
        }
        _ => {}
    }
}

/// Stores the `n x n` samples of `s`.
#[inline(always)]
unsafe fn store(dst: *mut u16, stride: usize, n: usize, s: &[i32; 64]) {
    let mut i = 0;
    while i < n * n {
        // SAFETY: the caller's.
        unsafe { *dst.add((i / n) * stride + i % n) = s[((i / n) * 8 + i % n) & 63] as u16 };
        i += 1;
    }
}

/// Applies one residual to samples already predicted.
///
/// # Safety
/// `p` describes live buffers, and `item` is a residual command of theirs.
pub unsafe fn h264_residual(p: &Pic, item: u32) {
    // SAFETY: the caller's, here and below.
    unsafe {
        let b = *p.residual.add(item as usize);
        let (dst, stride) = (p.cur.add(b.off as usize), b.stride as usize);
        let kind = b.flags & 15;
        let n = side(kind);
        let mut s = [0i32; 64];
        if kind != T_SET8 {
            let mut i = 0;
            while i < n * n {
                s[((i / n) * 8 + i % n) & 63] = i32::from(*dst.add((i / n) * stride + i % n));
                i += 1;
            }
        }
        let max = p.max[(b.flags >> S_PLANE & 3) as usize % 3];
        residual(p, &b, max, &mut s);
        store(dst, stride, n, &s);
    }
}

// ----------------------------------------------------------------------
// Intra prediction (8.3)
// ----------------------------------------------------------------------

/// `Intra_4x4` and `Intra_8x8` (8.3.1.2, 8.3.2.2) for an `n x n` block, from
/// its (for 8x8, filtered) neighbours: `e[16]` is the corner, `e[(17 + x) & 63]`
/// the samples above, `e[(15 - y) & 63]` those to the left.
#[inline(always)]
pub(crate) fn predict_nxn(
    e: &[i32; 64],
    n: i32,
    mode: u32,
    avail: u32,
    mid: i32,
    s: &mut [i32; 64],
) {
    let top = |x: i32| e[(17 + x) as usize & 63];
    let left = |y: i32| e[(15 - y) as usize & 63];
    // The three-tap filter around, and the average of, places along the
    // edge, which runs from the left's last sample up over the corner.
    let f3 = |i: i32| {
        (e[(i - 1) as usize & 63] + 2 * e[i as usize & 63] + e[(i + 1) as usize & 63] + 2) >> 2
    };
    let f2 = |i: i32| (e[i as usize & 63] + e[(i + 1) as usize & 63] + 1) >> 1;
    let mut dc = mid;
    if mode == 2 {
        let (mut st, mut sl) = (0, 0);
        let mut i = 0;
        while i < n {
            st += top(i);
            sl += left(i);
            i += 1;
        }
        let log = if n == 8 { 3 } else { 2 };
        dc = match (avail & A_TOP != 0, avail & A_LEFT != 0) {
            (true, true) => (st + sl + n) >> (log + 1),
            (true, false) => (st + n / 2) >> log,
            (false, true) => (sl + n / 2) >> log,
            (false, false) => mid,
        };
    }
    let mut y = 0;
    while y < n {
        let mut x = 0;
        while x < n {
            let v = match mode {
                0 => top(x),
                1 => left(y),
                2 => dc,
                3 => {
                    if x + y == 2 * n - 2 {
                        (top(2 * n - 2) + 3 * top(2 * n - 1) + 2) >> 2
                    } else {
                        f3(17 + x + y + 1)
                    }
                }
                4 => f3(16 + x - y),
                5 => {
                    let z = 2 * x - y;
                    let i = 17 + x - (y >> 1);
                    if z >= 0 && z & 1 == 0 {
                        f2(i - 1)
                    } else if z >= -1 {
                        f3(i - 1)
                    } else {
                        f3(15 - (y - 2 * x - 2))
                    }
                }
                6 => {
                    let z = 2 * y - x;
                    let i = 15 - (y - (x >> 1));
                    if z >= 0 && z & 1 == 0 {
                        f2(i)
                    } else if z >= -1 {
                        f3(i + 1)
                    } else {
                        f3(17 + (x - 2 * y - 2))
                    }
                }
                7 => {
                    let i = 17 + x + (y >> 1);
                    if y & 1 == 0 { f2(i) } else { f3(i + 1) }
                }
                _ => {
                    let z = x + 2 * y;
                    let i = 15 - (y + (x >> 1));
                    if z > 2 * n - 3 {
                        left(n - 1)
                    } else if z == 2 * n - 3 {
                        (left(n - 2) + 3 * left(n - 1) + 2) >> 2
                    } else if z & 1 == 0 {
                        f2(i - 1)
                    } else {
                        f3(i - 1)
                    }
                }
            };
            s[(y * 8 + x) as usize & 63] = v;
            x += 1;
        }
        y += 1;
    }
}

/// The reference sample filter of `Intra_8x8` (8.3.2.2.1).
#[inline(always)]
pub(crate) fn filter_edge(e: &[i32; 64], avail: u32) -> [i32; 64] {
    let (top, left, tl) = (avail & A_TOP != 0, avail & A_LEFT != 0, avail & A_TL != 0);
    let mut f = *e;
    let mut i = 8;
    while i < 33 {
        // The ends, and the sides of a corner that is not there, repeat
        // the sample itself.
        #[allow(
            clippy::comparison_chain,
            reason = "a comparison in place of `match` on an `Ordering`, in code that is compiled for the device"
        )]
        let side_ok = if i == 16 {
            tl
        } else if i > 16 {
            top
        } else {
            left
        };
        if side_ok {
            let below = i > 8
                && match i {
                    16 => left,
                    17 => tl,
                    _ => true,
                };
            let above = i < 32
                && match i {
                    16 => top,
                    15 => tl,
                    _ => true,
                };
            let a = if below { e[i - 1] } else { e[i] };
            let b = if above { e[i + 1] } else { e[i] };
            f[i] = if i == 16 && !below && !above {
                e[16]
            } else {
                (a + 2 * e[i] + b + 2) >> 2
            };
        }
        i += 1;
    }
    f
}

/// `Intra_4x4` or `Intra_8x8` from the picture.
#[inline(always)]
unsafe fn intra_nxn(
    dst: *const u16,
    stride: isize,
    n: usize,
    flags: u32,
    mid: i32,
    s: &mut [i32; 64],
) {
    let mut e = [0i32; 64];
    // SAFETY: what the flags call available is inside the picture.
    unsafe {
        if flags & A_TOP != 0 {
            let mut x = 0;
            while x < n {
                e[(17 + x) & 63] = at(dst, x as isize - stride);
                x += 1;
            }
            while x < 2 * n {
                e[(17 + x) & 63] = if flags & A_TR != 0 {
                    at(dst, x as isize - stride)
                } else {
                    e[(16 + n) & 63]
                };
                x += 1;
            }
        }
        if flags & A_LEFT != 0 {
            let mut y = 0;
            while y < n {
                e[(15 - y) & 63] = at(dst, y as isize * stride - 1);
                y += 1;
            }
        }
        if flags & A_TL != 0 {
            e[16] = at(dst, -stride - 1);
        }
    }
    if n == 8 {
        e = filter_edge(&e, flags);
    }
    predict_nxn(&e, n as i32, flags >> S_MODE & 15, flags, mid, s);
}

/// The 4x4 block `(bx, by)` of an `Intra_16x16` (8.3.3) or chroma (8.3.4)
/// prediction `w` wide and `h` high.
#[inline(always)]
pub(crate) unsafe fn intra_big(
    dst: *const u16,
    stride: isize,
    flags: u32,
    max: i32,
    s: &mut [i32; 64],
) {
    let class = flags >> S_PRED & 7;
    let mode = flags >> S_MODE & 15;
    let (bx, by) = ((flags >> S_BX & 3) as isize, (flags >> S_BY & 3) as isize);
    let is_luma = class == P_16X16;
    let w = if is_luma { 16isize } else { 8 };
    let h = if class == P_C8 { 8isize } else { 16 };
    let mid = (max + 1) >> 1;
    // Modes in luma's numbering: vertical, horizontal, DC, plane.
    let mode = if is_luma {
        mode
    } else {
        match mode {
            0 => 2,
            1 => 1,
            2 => 0,
            _ => 3,
        }
    };
    // SAFETY: what the flags call available is inside the picture.
    let top = |x: isize| unsafe { at(dst, x - stride) };
    let left = |y: isize| unsafe { at(dst, y * stride - 1) };
    let mut fill = [0i32; 4];
    let (mut a, mut b, mut c) = (0, 0, 0);
    match mode {
        0 => {
            let mut x = 0;
            while x < 4 {
                fill[x] = top(bx * 4 + x as isize);
                x += 1;
            }
        }
        1 => {
            let mut y = 0;
            while y < 4 {
                fill[y] = left(by * 4 + y as isize);
                y += 1;
            }
        }
        2 => {
            // The rows and columns averaged: all sixteen for luma, the
            // block's own four for chroma.
            let (n, log, x0, y0) = if is_luma {
                (16, 4, 0, 0)
            } else {
                (4, 2, bx * 4, by * 4)
            };
            let mut t = flags & A_TOP != 0;
            let mut l = if is_luma {
                flags & A_LEFT != 0
            } else {
                flags >> (S_ROWS + by as u32) & 1 != 0
            };
            if !is_luma && t && l {
                // Off the diagonal a chroma block prefers one side.
                if bx > 0 && by == 0 {
                    l = false;
                } else if bx == 0 && by > 0 {
                    t = false;
                }
            }
            let mut sum = 0;
            let mut i = 0;
            while i < n {
                if t {
                    sum += top(x0 + i);
                }
                if l {
                    sum += left(y0 + i);
                }
                i += 1;
            }
            a = match (t, l) {
                (true, true) => (sum + n as i32) >> (log + 1),
                (false, false) => mid,
                _ => (sum + n as i32 / 2) >> log,
            };
        }
        _ => {
            // From the corner (-1) on, both ways.
            let side = |v: isize, along_top: bool| {
                if along_top {
                    top(v)
                } else if v < 0 {
                    top(-1)
                } else {
                    left(v)
                }
            };
            let gradient = |n: isize, along_top: bool| {
                let mut sum = 0;
                let mut i = 0;
                while i < n / 2 {
                    let d = side(n / 2 + i, along_top) - side(n / 2 - 2 - i, along_top);
                    sum += (i as i32 + 1) * d;
                    i += 1;
                }
                sum
            };
            let scale = |n: isize, g: i32| {
                if n == 16 {
                    (5 * g + 32) >> 6
                } else {
                    (34 * g + 32) >> 6
                }
            };
            b = scale(w, gradient(w, true));
            c = scale(h, gradient(h, false));
            a = 16 * (left(h - 1) + top(w - 1));
        }
    }
    let mut i = 0;
    while i < 16 {
        let (x, y) = (i % 4, i / 4);
        s[y * 8 + x] = match mode {
            0 => fill[x],
            1 => fill[y],
            2 => a,
            _ => {
                let px = (bx * 4) as i32 + x as i32 - (w as i32 / 2 - 1);
                let py = (by * 4) as i32 + y as i32 - (h as i32 / 2 - 1);
                clip((a + b * px + c * py + 16) >> 5, 0, max)
            }
        };
        i += 1;
    }
}

/// Predicts one block from its neighbours and applies its residual. The
/// items of a launch are the blocks whose neighbours earlier ones finished.
///
/// # Safety
/// `p` describes live buffers, and `item` is an intra command of theirs.
pub unsafe fn h264_intra(p: &Pic, item: u32) {
    // SAFETY: the caller's, here and below.
    unsafe {
        let b = *p.intra.add(item as usize);
        let (origin, stride) = (p.cur.add(b.off as usize), b.stride as usize);
        let max = p.max[(b.flags >> S_PLANE & 3) as usize % 3];
        let mut s = [0i32; 64];
        let (mut dst, mut n) = (origin, 4);
        match b.flags >> S_PRED & 7 {
            0 => {
                // Only a residual, of a macroblock predicted a level ago.
                n = side(b.flags & 15);
                let mut i = 0;
                while i < n * n {
                    s[((i / n) * 8 + i % n) & 63] = i32::from(*dst.add((i / n) * stride + i % n));
                    i += 1;
                }
            }
            c @ (P_4X4 | P_8X8) => {
                n = if c == P_8X8 { 8 } else { 4 };
                intra_nxn(origin, stride as isize, n, b.flags, (max + 1) >> 1, &mut s);
            }
            _ => {
                intra_big(origin, stride as isize, b.flags, max, &mut s);
                let (bx, by) = (b.flags >> S_BX & 3, b.flags >> S_BY & 3);
                dst = origin.add(by as usize * 4 * stride + bx as usize * 4);
            }
        }
        residual(p, &b, max, &mut s);
        store(dst, stride, n, &s);
    }
}

// ----------------------------------------------------------------------
// Deblocking (8.7)
// ----------------------------------------------------------------------

/// Table 8-16's alpha, by indexA.
static ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20,
    22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
];

/// Table 8-16's beta, by indexB.
static BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];

/// Table 8-17's tC0, by indexA and bS - 1.
static TC0: [[u8; 3]; 52] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 1, 2],
    [1, 2, 3],
    [1, 2, 3],
    [2, 2, 3],
    [2, 2, 4],
    [2, 3, 4],
    [2, 3, 4],
    [3, 3, 5],
    [3, 4, 6],
    [3, 4, 6],
    [4, 5, 7],
    [4, 5, 8],
    [4, 6, 9],
    [5, 7, 10],
    [6, 8, 11],
    [6, 8, 13],
    [7, 10, 14],
    [8, 11, 16],
    [9, 12, 18],
    [10, 13, 20],
    [11, 15, 23],
    [13, 17, 25],
];

/// How one edge is filtered.
#[derive(Clone, Copy)]
struct Filter {
    alpha: i32,
    beta: i32,
    tc0: [i32; 3],
    max: i32,
    chroma: bool,
}

impl Filter {
    /// The thresholds of 8.7.2.2 for the average QP `qp`.
    #[inline(always)]
    fn new(qp: i32, offset_a: i8, offset_b: i8, max: i32, chroma: bool) -> Filter {
        let a = clip(qp + i32::from(offset_a), 0, 51) as usize;
        let b = clip(qp + i32::from(offset_b), 0, 51) as usize;
        // 2^(BitDepth - 8).
        let scale = (max + 1) >> 8;
        Filter {
            alpha: i32::from(ALPHA[a]) * scale,
            beta: i32::from(BETA[b]) * scale,
            tc0: [
                i32::from(TC0[a][0]) * scale,
                i32::from(TC0[a][1]) * scale,
                i32::from(TC0[a][2]) * scale,
            ],
            max,
            chroma,
        }
    }

    /// Filters `4 * lines` lines from `q0` on, `along` samples apart, with
    /// a strength of four bits for each `lines` of them.
    #[inline(always)]
    unsafe fn edge(&self, q0: *mut u16, along: isize, across: isize, bs: u32, lines: isize) {
        let mut i = 0;
        while i < 4 * lines {
            let s = bs >> (4 * (i / lines)) & 15;
            if s != 0 {
                // SAFETY: the caller's.
                unsafe { self.line(q0.offset(i * along), across, s) };
            }
            i += 1;
        }
    }

    /// One line of samples across an edge of strength `bs` (8.7.2.3, 8.7.2.4).
    #[inline(always)]
    unsafe fn line(&self, q: *mut u16, step: isize, bs: u32) {
        // SAFETY: the caller's: two samples a side, four for luma.
        unsafe {
            let set = |i: isize, v: i32| *q.offset(i * step) = v as u16;
            let get = |i: isize| at(q, i * step);
            let (p0, p1, q0, q1) = (get(-1), get(-2), get(0), get(1));
            let (alpha, beta, max) = (self.alpha, self.beta, self.max);
            if !(abs(p0 - q0) < alpha && abs(p1 - p0) < beta && abs(q1 - q0) < beta) {
                return;
            }
            if self.chroma {
                if bs < 4 {
                    let tc = self.tc0[bs as usize - 1] + 1;
                    let d = clip((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
                    set(-1, clip(p0 + d, 0, max));
                    set(0, clip(q0 - d, 0, max));
                } else {
                    set(-1, (2 * p1 + p0 + q1 + 2) >> 2);
                    set(0, (2 * q1 + q0 + p1 + 2) >> 2);
                }
                return;
            }
            let (p2, q2) = (get(-3), get(2));
            let (ap, aq) = (abs(p2 - p0) < beta, abs(q2 - q0) < beta);
            if bs < 4 {
                let tc0 = self.tc0[bs as usize - 1];
                let tc = tc0 + i32::from(ap) + i32::from(aq);
                let d = clip((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
                set(-1, clip(p0 + d, 0, max));
                set(0, clip(q0 - d, 0, max));
                let m = (p0 + q0 + 1) >> 1;
                if ap {
                    set(-2, p1 + clip((p2 + m - (p1 << 1)) >> 1, -tc0, tc0));
                }
                if aq {
                    set(1, q1 + clip((q2 + m - (q1 << 1)) >> 1, -tc0, tc0));
                }
                return;
            }
            let strong = abs(p0 - q0) < (alpha >> 2) + 2;
            if ap && strong {
                let p3 = get(-4);
                set(-1, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                set(-2, (p2 + p1 + p0 + q0 + 2) >> 2);
                set(-3, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
            } else {
                set(-1, (2 * p1 + p0 + q1 + 2) >> 2);
            }
            if aq && strong {
                let q3 = get(3);
                set(0, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                set(1, (p0 + q0 + q1 + q2 + 2) >> 2);
                set(2, (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
            } else {
                set(0, (2 * q1 + q0 + p1 + 2) >> 2);
            }
        }
    }
}

/// The items a plane of a macroblock is for each of the two launches that
/// deblock it: one for each line across its edges.
pub const DEBLOCK_LINES: u32 = 16;

/// Filters one line of samples of one plane of one macroblock outside MBAFF
/// frames across the vertical edges, left to right. Item
/// `(planes * record + plane) * DEBLOCK_LINES + line`.
///
/// # Safety
/// `p` describes live buffers, and `item` is one of a deblocking record of
/// theirs whose left, upper and upper right neighbours are filtered.
pub unsafe fn h264_deblock_across(p: &Pic, item: u32) {
    // SAFETY: the caller's.
    unsafe { deblock_line(p, item, false) }
}

/// The same for a column of samples and the horizontal edges, downwards.
///
/// # Safety
/// As [`h264_deblock_across`], which has filtered this macroblock.
pub unsafe fn h264_deblock_down(p: &Pic, item: u32) {
    // SAFETY: the caller's.
    unsafe { deblock_line(p, item, true) }
}

/// See [`h264_deblock_across`] and [`h264_deblock_down`].
#[inline(always)]
unsafe fn deblock_line(p: &Pic, item: u32, down: bool) {
    let line = (item % DEBLOCK_LINES) as isize;
    let (index, sub) = split(item / DEBLOCK_LINES, p.planes);
    // SAFETY: the caller's.
    let m = unsafe { *p.deblock.add(index as usize) };
    let plane = (sub + (u32::from(m.flags) >> 1 & 3)) as usize;
    if plane > 2 {
        return;
    }
    let chroma = plane != 0 && p.luma_style == 0;
    let field = u32::from(p.parity < 2);
    let stride = (p.stride[plane] << field) as isize;
    let (mb_w, mb_h) = (if chroma { 8 } else { 16 }, p.mb_h[plane] as isize);
    // Along the edges, and across them.
    let (length, along, across) = if down {
        (mb_w, 1, stride)
    } else {
        (mb_h, stride, 1)
    };
    if line >= length {
        return;
    }
    let off = p.plane_off[plane] as isize
        + if p.parity == 1 { stride / 2 } else { 0 }
        + m.y as isize * mb_h * stride
        + m.x as isize * mb_w
        + line * along;
    let qp = i32::from(m.qp[plane]);
    let other = i32::from(if down { m.qp_above } else { m.qp_left }[plane]);
    let odd = m.flags & 1 == 0;
    // The horizontal edges of 4:2:2's tall chroma: all four, as far apart as
    // luma's.
    let tall = chroma && down && p.sub_y == 0;
    // A strength for each quarter of an edge.
    let quarter = 4 * (4 * line / length);
    let mut e = 0;
    while e < 4 {
        let bs = u32::from(if down { m.h[e] } else { m.v[e] }) >> quarter & 15;
        // Chroma has the even edges, at half the distance.
        let has = e & 1 == 0 || if chroma { tall } else { odd };
        if bs != 0 && has {
            let f = Filter::new(
                if e == 0 { (other + qp + 1) >> 1 } else { qp },
                m.offset_a,
                m.offset_b,
                p.max[plane],
                chroma,
            );
            let at = e as isize * if chroma && !tall { 2 } else { 4 };
            // SAFETY: inside the macroblock and its neighbour.
            unsafe { f.line(p.cur.offset(off + at * across), across, bs) };
        }
        e += 1;
    }
}

/// Filters one [`Range`] of edges, in order: one plane of one macroblock of
/// an MBAFF frame.
///
/// # Safety
/// As [`h264_deblock_down`], the neighbours being macroblock pairs.
pub unsafe fn h264_deblock_mbaff(p: &Pic, item: u32) {
    // SAFETY: the caller's, here and below.
    unsafe {
        let r = *p.ranges.add(item as usize);
        let mut i = 0;
        while i < r.count {
            let e = *p.edges.add((r.first + i) as usize);
            let max = p.max[e.plane as usize % 3];
            Filter::new(i32::from(e.qp), e.offset_a, e.offset_b, max, e.chroma != 0).edge(
                p.cur.add(e.off as usize),
                e.along as isize,
                e.across as isize,
                u32::from(e.bs),
                e.lines as isize,
            );
            i += 1;
        }
    }
}

// ----------------------------------------------------------------------
// Copies
// ----------------------------------------------------------------------

/// The plane, row and first column of `item`, `chunk` samples of a row.
#[inline(always)]
fn locate(p: &Copy2, item: u32) -> Option<(usize, u32, u32)> {
    let mut item = item;
    let mut k = 0;
    while k < 3 {
        let per_row = split(p.width[k] + p.chunk - 1, p.chunk).0;
        let n = per_row * p.rows[k];
        if item < n {
            let (row, chunk) = split(item, per_row);
            return Some((k, row, chunk * p.chunk));
        }
        item -= n;
        k += 1;
    }
    None
}

/// Fills a missing field's rows with the other's.
///
/// # Safety
/// `p` describes a live picture.
pub unsafe fn h264_double_field(p: &Copy2, item: u32) {
    let Some((k, row, x0)) = locate(p, item) else {
        return;
    };
    // `rows` counts the missing field's.
    let (from, to) = if p.present == 0 {
        (2 * row, 2 * row + 1)
    } else {
        (2 * row + 1, 2 * row)
    };
    let base = p.src_off[k];
    let mut x = x0;
    while x < p.width[k] && x < x0 + p.chunk {
        // SAFETY: the caller's.
        unsafe {
            *p.src.add((base + to * p.stride[k] + x) as usize) =
                *p.src.add((base + from * p.stride[k] + x) as usize);
        };
        x += 1;
    }
}

/// Copies the visible picture out, a byte per sample or two.
///
/// # Safety
/// `p` describes a live picture and output.
#[allow(
    clippy::cast_ptr_alignment,
    reason = "whole words are read and written only where both addresses are checked to be aligned"
)]
pub unsafe fn h264_pack(p: &Copy2, item: u32) {
    let Some((k, row, x0)) = locate(p, item) else {
        return;
    };
    let mut x = x0;
    let end = if p.width[k] < x0 + p.chunk {
        p.width[k]
    } else {
        x0 + p.chunk
    };
    // SAFETY: the caller's.
    unsafe {
        let src = p.src.add((p.src_off[k] + row * p.stride[k]) as usize);
        let to = p.out.add((p.out_off[k] + row * p.width[k]) as usize);
        if p.bytes == 1
            && (src.add(x as usize) as usize).is_multiple_of(8)
            && (to.add(x as usize) as usize).is_multiple_of(4)
        {
            while x + 4 <= end {
                // Four samples at a time: their low bytes.
                let v = *src.add(x as usize).cast::<u64>() & 0x00FF_00FF_00FF_00FF;
                let v = v | v >> 8;
                let v = (v as u32 & 0xFFFF) | ((v >> 32) as u32) << 16;
                *to.add(x as usize).cast::<u32>() = v;
                x += 4;
            }
        }
        let wide = p.out.add(p.out_off[k] as usize).cast::<u16>();
        let wide = wide.wrapping_add((row * p.width[k]) as usize);
        if p.bytes == 2
            && (src.add(x as usize) as usize).is_multiple_of(8)
            && (wide.wrapping_add(x as usize) as usize).is_multiple_of(8)
        {
            while x + 4 <= end {
                let v = *src.add(x as usize).cast::<u64>();
                *wide.wrapping_add(x as usize).cast::<u64>() = v;
                x += 4;
            }
        }
    }
    while x < end {
        // SAFETY: the caller's.
        unsafe {
            let v = *p.src.add((p.src_off[k] + row * p.stride[k] + x) as usize);
            let o = p.out_off[k] as usize + ((row * p.width[k] + x) * p.bytes) as usize;
            *p.out.add(o) = v as u8;
            if p.bytes == 2 {
                *p.out.add(o + 1) = (v >> 8) as u8;
            }
        }
        x += 1;
    }
}
