//! What things cost: distances between blocks, and estimates of bits.

use super::super::hevc_dec::abs;
use super::{HevcEncMotion, HevcEncVector};

/// Four values through two stages of a Hadamard transform.
#[inline(always)]
fn four(v: [i32; 4]) -> [i32; 4] {
    let (a, b, c, d) = (v[0] + v[2], v[1] + v[3], v[0] - v[2], v[1] - v[3]);
    [a + b, a - b, c + d, c - d]
}

/// Twice the larger magnitude of the two numbers of 16 bits in `v`: what the
/// last stage of a transform, their sum and their difference, comes to.
#[inline(always)]
fn ends(v: i32) -> i32 {
    let low = i32::from(v as i16);
    let (a, b) = (abs(low), abs((v - low) >> 16));
    2 * if a > b { a } else { b }
}

/// The sum of the magnitudes of the two numbers of 16 bits in `v`.
#[inline(always)]
pub(crate) fn sizes(v: i32) -> i32 {
    let low = i32::from(v as i16);
    abs(low) + abs((v - low) >> 16)
}

/// The sum of absolute differences of the 8x8 Hadamard transform of the
/// differences `row(y)` gives in pairs, 0 and 4, 1 and 5 and so on, on the
/// scale of a plain sum of absolute differences (roughly).
///
/// Two differences of at most 11 bits go through each addition, and nothing
/// through an array that is not indexed by constants: it all stays in
/// registers. Rows and columns may change places: the result is the same.
#[inline(always)]
pub(crate) fn satd8(row: impl Fn(i32) -> [i32; 4]) -> i32 {
    let row = |y: i32| four(row(y));
    let r = [
        row(0),
        row(1),
        row(2),
        row(3),
        row(4),
        row(5),
        row(6),
        row(7),
    ];
    let column = |x: usize| {
        let a = four([r[0][x], r[1][x], r[2][x], r[3][x]]);
        let b = four([r[4][x], r[5][x], r[6][x], r[7][x]]);
        let pair = |i: usize| ends(a[i] + b[i]) + ends(a[i] - b[i]);
        pair(0) + pair(1) + pair(2) + pair(3)
    };
    (column(0) + column(1) + column(2) + column(3) + 2) >> 2
}

/// The same for 4x4, 0 paired with 2 and 1 with 3.
#[inline(always)]
pub(crate) fn satd4(row: impl Fn(i32) -> [i32; 2]) -> i32 {
    let row = |y: i32| {
        let [a, b] = row(y);
        [a + b, a - b]
    };
    let r = [row(0), row(1), row(2), row(3)];
    let column = |x: usize| {
        let v = four([r[0][x], r[1][x], r[2][x], r[3][x]]);
        ends(v[0]) + ends(v[1]) + ends(v[2]) + ends(v[3])
    };
    (column(0) + column(1) + 1) >> 1
}

/// The position of the highest set bit of `v`, which is not 0.
#[inline(always)]
#[allow(
    clippy::manual_ilog2,
    reason = "the PTX is made without `core`, and `ilog2` has a panic for 0"
)]
pub(crate) fn log2_floor(v: u32) -> u32 {
    31 - (v | 1).leading_zeros()
}

/// The bits of one component of a vector difference (7.3.8.9): the flags,
/// the Exp-Golomb remainder and the sign.
#[inline(always)]
fn component_bits(d: i32) -> i32 {
    let a = abs(d);
    if a == 0 {
        1
    } else if a == 1 {
        3
    } else {
        3 + 2 * log2_floor(a as u32) as i32
    }
}

/// The bits of `v` coded as a difference from `from`.
#[inline(always)]
pub(crate) fn vector_bits(v: HevcEncVector, from: HevcEncVector) -> i32 {
    component_bits(i32::from(v.x) - i32::from(from.x))
        + component_bits(i32::from(v.y) - i32::from(from.y))
}

/// Whether two blocks move alike, so that one may merge with the other.
#[inline(always)]
pub(crate) fn same_motion(a: &HevcEncMotion, b: &HevcEncMotion) -> bool {
    a.refs[0] == b.refs[0]
        && a.refs[1] == b.refs[1]
        && a.mv[0].x == b.mv[0].x
        && a.mv[0].y == b.mv[0].y
        && a.mv[1].x == b.mv[1].x
        && a.mv[1].y == b.mv[1].y
}

/// Per log2 of a transform block's size, less 2: the bits of a coefficient
/// that is zero in a group that has others, and of one that is plus or minus
/// one. These and the ones below are fitted (`docs/gpu-hevc-encode.md`) to
/// what the CABAC writer spends.
const ZERO_BITS: [f32; 4] = [0.05, 0.35, 0.44, 0.53];
/// See [`ZERO_BITS`].
const ONE_BITS: [f32; 4] = [2.1, 2.6, 2.9, 2.9];
/// The bits of a group of 4x4 flagged as holding nothing, or something.
pub(crate) const GROUP_BITS: [f32; 2] = [0.05, 0.75];
/// The bits of the last coefficient's column (or row), per power of two.
pub(crate) const LAST_BITS: f32 = 2.9;

/// The bits of a coefficient level.
#[inline(always)]
pub(crate) fn level_bits(a: i32, log2: u32) -> f32 {
    let k = (log2 - 2) as usize & 3;
    if a == 0 {
        return ZERO_BITS[k];
    }
    ONE_BITS[k]
        + if a == 1 {
            0.0
        } else if a == 2 {
            1.6
        } else {
            1.2 + 1.3 * log2_floor((a - 1) as u32) as f32
        }
}
