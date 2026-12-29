//! What the CTU decoder writes down instead of touching samples.

use super::kernels::{
    BOUNDARY, CORNER, CROSS, HevcBlock, HevcInter, HevcIntra, HevcWeight, NO_BLOCK, NO_REF,
    NOTHING, PCM, SMOOTH, STRONG,
};
use crate::hevc::inter::Weighting;

/// Sample layout of a surface: planes one after the other, `u16`, unpadded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Per component; 0 for the chroma of 4:0:0.
    pub width: [u32; 3],
    pub height: [u32; 3],
    pub depth: [u32; 3],
    /// log2 of the chroma subsampling.
    pub shift: [u32; 2],
}

impl Layout {
    pub fn new(sps: &crate::hevc::sps::Sps) -> Layout {
        let mono = sps.chroma_array_type() == 0;
        let (sw, sh) = if mono { (1, 1) } else { sps.sub_wh() };
        let (cw, ch) = if mono {
            (0, 0)
        } else {
            (
                sps.width.div_ceil(sw as u32),
                sps.height.div_ceil(sh as u32),
            )
        };
        let (bl, bc) = (sps.bit_depth_luma, sps.bit_depth_chroma);
        Layout {
            width: [sps.width, cw, cw],
            height: [sps.height, ch, ch],
            depth: [bl, bc, bc],
            shift: [sw.trailing_zeros(), sh.trailing_zeros()],
        }
    }

    pub fn components(&self) -> u32 {
        if self.width[1] == 0 { 1 } else { 3 }
    }

    /// The samples of component `c`.
    pub fn plane(&self, c: usize) -> usize {
        self.width[c] as usize * self.height[c] as usize
    }

    /// Where component `c` starts, in samples.
    pub fn start(&self, c: usize) -> usize {
        (0..c).map(|c| self.plane(c)).sum()
    }

    /// The size of a surface in bytes.
    pub fn bytes(&self) -> usize {
        2 * self.start(3)
    }
}

/// How far the lists had come when a CTB began.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mark {
    /// `CtbAddrInTs`.
    pub ts: u32,
    pub inter: usize,
    pub plain: usize,
    pub cross: usize,
    pub intra: usize,
}

/// The commands of one substream, in decoding order. Block, coefficient and
/// weight numbers count from this substream's own first.
#[derive(Default)]
pub(crate) struct Recorder {
    /// Which slice segment and substream (in arrival order) this is.
    pub(super) order: (usize, usize),
    pub(super) shift: [u32; 2],
    pub(super) components: u32,
    /// Per list, per `ref_idx`: the picture's reference table entry.
    refs: [Vec<u8>; 2],
    pub(super) ctbs: Vec<Mark>,
    pub(super) inter: Vec<HevcInter>,
    pub(super) weights: Vec<HevcWeight>,
    /// The weights already written, by the reference indices they are for.
    weights_of: Vec<([i8; 2], u32)>,
    pub(super) blocks: Vec<HevcBlock>,
    pub(super) coeffs: Vec<i16>,
    /// Blocks no intra prediction comes before: inter residuals and PCM.
    pub(super) plain: Vec<u32>,
    /// The same with a share of luma's residual.
    pub(super) cross: Vec<u32>,
    pub(super) intra: Vec<HevcIntra>,
    /// The current transform unit's luma block, while its residual may be
    /// borrowed.
    luma: Option<u32>,
}

/// One transform block's coefficients as the CTU decoder has them.
#[derive(Clone, Copy)]
pub(crate) struct Coefficients<'a> {
    /// `n` x `n`, scaled, only the first `cols` x `rows` nonzero.
    pub values: &'a [i16],
    pub cols: usize,
    pub rows: usize,
    pub kind: u8,
    pub flags: u8,
}

impl Recorder {
    pub fn start(&mut self, order: (usize, usize), layout: &Layout, refs: [Vec<u8>; 2]) {
        self.order = order;
        self.shift = layout.shift;
        self.components = layout.components();
        self.refs = refs;
        self.ctbs.clear();
        self.inter.clear();
        self.weights.clear();
        self.weights_of.clear();
        self.blocks.clear();
        self.coeffs.clear();
        self.plain.clear();
        self.cross.clear();
        self.intra.clear();
        self.luma = None;
    }

    pub(super) fn mark(&self, ts: u32) -> Mark {
        Mark {
            ts,
            inter: self.inter.len(),
            plain: self.plain.len(),
            cross: self.cross.len(),
            intra: self.intra.len(),
        }
    }

    /// The commands from here on are CTB `ts`'s.
    pub fn begin_ctb(&mut self, ts: usize) {
        let m = self.mark(ts as u32);
        self.ctbs.push(m);
    }

    /// Residuals from here on borrow from no luma block recorded before.
    pub fn begin_transform_unit(&mut self) {
        self.luma = None;
    }

    /// Luma block sizes and positions are in luma samples.
    #[allow(clippy::too_many_arguments)]
    pub fn inter(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        ref_idx: [i8; 2],
        mv: [crate::hevc::frame::Mv; 2],
        weighting: impl FnOnce() -> [Weighting; 3],
    ) {
        let table = |list: usize| -> u8 {
            usize::try_from(ref_idx[list])
                .ok()
                .and_then(|i| self.refs[list].get(i).copied())
                .unwrap_or(NO_REF)
        };
        let refs = [table(0), table(1)];
        if refs == [NO_REF; 2] {
            return;
        }
        let weight = if let Some((_, w)) = self.weights_of.iter().find(|(k, _)| *k == ref_idx) {
            *w
        } else {
            let w = self.push_weights(weighting());
            self.weights_of.push((ref_idx, w));
            w
        };
        for dy in (0..h).step_by(16) {
            for dx in (0..w).step_by(16) {
                self.inter.push(HevcInter {
                    x: (x + dx) as u16,
                    y: (y + dy) as u16,
                    w: (w - dx).min(16) as u8,
                    h: (h - dy).min(16) as u8,
                    refs,
                    mv: mv.map(|m| [m.x, m.y]),
                    weight,
                });
            }
        }
    }

    fn push_weights(&mut self, w: [Weighting; 3]) -> u32 {
        let mut out = HevcWeight {
            log2_wd: [0; 3],
            weight: [[0; 2]; 3],
            offset: [[0; 2]; 3],
        };
        for (c, w) in w.into_iter().enumerate() {
            // All three components are explicit or none is.
            let Weighting::Explicit { log2_wd, w, o } = w else {
                return 0;
            };
            out.log2_wd[c] = log2_wd;
            out.weight[c] = w;
            out.offset[c] = o;
        }
        self.weights.push(out);
        self.weights.len() as u32
    }

    /// `left` and `top` say which neighbours are available, per 4 luma
    /// samples (see [`HevcIntra`]).
    #[allow(clippy::too_many_arguments)]
    pub fn intra(
        &mut self,
        comp: usize,
        x: usize,
        y: usize,
        n: usize,
        mode: u32,
        left: u32,
        top: u32,
        flags: u8,
    ) {
        let mut c = HevcIntra {
            x: x as u16,
            y: y as u16,
            left,
            top,
            block: NO_BLOCK,
            log2: n.trailing_zeros() as u8,
            comp: comp as u8,
            mode: mode as u8,
            flags,
        };
        trim(&mut c, if comp == 0 { [0; 2] } else { self.shift });
        self.intra.push(c);
    }

    /// The residual of one transform block. `intra` blocks follow their
    /// prediction ([`Self::intra`]); `keep_luma`: chroma may borrow this
    /// one; `res_scale`: this one borrows from luma's.
    #[allow(clippy::too_many_arguments)]
    pub fn residual(
        &mut self,
        comp: usize,
        x: usize,
        y: usize,
        log2: u32,
        c: Coefficients<'_>,
        intra: bool,
        keep_luma: bool,
        res_scale: i32,
    ) {
        let n = 1usize << log2;
        let first = self.coeffs.len() as u32;
        for row in c.values.chunks_exact(n).take(c.rows) {
            self.coeffs.extend_from_slice(&row[..c.cols]);
        }
        let luma = if res_scale != 0 { self.luma } else { None };
        let i = self.blocks.len() as u32;
        self.blocks.push(HevcBlock {
            coeffs: first,
            luma: luma.unwrap_or(NO_BLOCK),
            x: x as u16,
            y: y as u16,
            log2: log2 as u8,
            comp: comp as u8,
            kind: c.kind,
            flags: c.flags,
            cols: c.cols as u8,
            rows: c.rows as u8,
            res_scale: res_scale as i8,
            spare: 0,
        });
        if keep_luma {
            self.luma = Some(i);
        }
        let last = if intra { self.intra.last_mut() } else { None };
        match last {
            Some(p) => {
                p.block = i;
                if luma.is_some() {
                    p.flags |= CROSS;
                }
            }
            None if luma.is_some() => self.cross.push(i),
            None => self.plain.push(i),
        }
    }

    /// A chroma block without coefficients that takes a share of the luma
    /// residual.
    pub fn luma_share(
        &mut self,
        comp: usize,
        x: usize,
        y: usize,
        log2: u32,
        intra: bool,
        res_scale: i32,
    ) {
        if self.luma.is_none() {
            return;
        }
        let none = Coefficients {
            values: &[],
            cols: 0,
            rows: 0,
            kind: NOTHING,
            flags: 0,
        };
        self.residual(comp, x, y, log2, none, intra, false, res_scale);
    }

    /// The samples of a PCM coding unit's component, `w` x `h`, as square
    /// blocks (4:2:2 chroma is two of them).
    pub fn pcm(&mut self, comp: usize, x: usize, y: usize, w: usize, h: usize, samples: &[i16]) {
        for (k, square) in samples.chunks_exact(w * w).take(h / w).enumerate() {
            let c = Coefficients {
                values: square,
                cols: w,
                rows: w,
                kind: PCM,
                flags: 0,
            };
            self.residual(comp, x, y + k * w, w.trailing_zeros(), c, false, false, 0);
        }
    }
}

/// Bits `lo..hi`.
fn bits(lo: u32, hi: u32) -> u128 {
    if hi <= lo {
        return 0;
    }
    (u128::MAX >> (128 - (hi - lo))) << lo
}

/// Drops from `c` the neighbours its prediction does not use, so that it
/// waits only for the blocks it needs: a mode reads part of the reference
/// samples, and an unavailable one stands for the nearest available one
/// before it (8.4.4.2.2).
pub(super) fn trim(c: &mut HevcIntra, shift: [u32; 2]) {
    let n = 1i32 << c.log2;
    let mode = i32::from(c.mode);
    let distance = (mode - 26).abs().min((mode - 10).abs());
    let smooth =
        c.flags & SMOOTH != 0 && mode != 1 && n != 4 && distance > [7, 1, 0][(c.log2 - 3) as usize];
    if smooth && c.flags & STRONG != 0 && n == 32 {
        // Whether to use the strong filter depends on both ends.
        return;
    }
    let boundary = c.flags & BOUNDARY != 0 && n < 32;
    // How many samples from the corner on are read, on the main side (the
    // left for the horizontal modes) and on the other.
    #[allow(
        clippy::comparison_chain,
        reason = "the three signs of an angle, as 8.4.4.2.6 has them"
    )]
    let angular = |angle: i32| -> (i32, i32, bool) {
        if angle > 0 {
            ((n + ((n * angle) >> 5) + 1).min(2 * n), 0, false)
        } else if angle == 0 {
            (n, if boundary { n } else { 0 }, boundary)
        } else {
            let last = (n * angle) >> 5;
            let side = if last < -1 {
                let inverse = INVERSE[(mode - 11) as usize];
                ((last * inverse + 128) >> 8).clamp(0, n)
            } else {
                0
            };
            (n, side, true)
        }
    };
    let (mut left, mut top, mut corner) = match mode {
        0 => (n + 1, n + 1, false),
        1 => (n, n, false),
        2..=17 => angular(ANGLES[(mode - 2) as usize]),
        _ => {
            let (t, l, c) = angular(ANGLES[(mode - 2) as usize]);
            (l, t, c)
        }
    };
    if smooth {
        // Each smoothed sample reads the ones beside it.
        if corner {
            (left, top) = (left.max(1), top.max(1));
        }
        corner = true;
        if left > 0 {
            left = (left + 1).min(2 * n);
        }
        if top > 0 {
            top = (top + 1).min(2 * n);
        }
    }
    // One bit per unit of 4 luma samples, from the bottom of the left
    // column (bit 0) over the corner (bit `nl`) to the end of the top row.
    let (ul, ut) = (4u32 >> shift[1], 4u32 >> shift[0]);
    let nl = 2 * n as u32 / ul;
    let have = u128::from(c.left.reverse_bits() >> (32 - nl))
        | (u128::from(c.flags & CORNER) << nl)
        | (u128::from(c.top) << (nl + 1));
    let left = (left as u32).div_ceil(ul);
    let top = (top as u32).div_ceil(ut);
    let ranges = [(nl - left, nl + u32::from(corner)), (nl + 1, nl + 1 + top)];
    let mut keep = 0u128;
    for (lo, hi) in ranges {
        if lo == hi {
            continue;
        }
        keep |= have & bits(lo, hi);
        if have & (1 << lo) == 0 {
            let before = have & bits(0, lo);
            if before != 0 {
                keep |= 1 << before.ilog2();
            } else if have != 0 {
                keep |= 1 << have.trailing_zeros();
            }
        }
    }
    c.left = (keep as u32 & bits(0, nl) as u32).reverse_bits() >> (32 - nl);
    c.top = (keep >> (nl + 1)) as u32;
    c.flags = (c.flags & !CORNER) | ((keep >> nl) & 1) as u8;
}

/// `intraPredAngle` of modes 2 to 34 (Table 8-5).
const ANGLES: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// `invAngle` of modes 11 to 25 (Table 8-6).
const INVERSE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096,
];
