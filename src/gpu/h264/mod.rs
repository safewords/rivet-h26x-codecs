//! H.264 reconstruction on a [`Device`](super::device::Device).
//!
//! The decoder parses and derives as it always does, on the CPU, picture by
//! picture and several pictures at once. Where it would touch samples it
//! hands the macroblock to a `record::Recorder` instead, which writes down
//! what to do: blocks to predict from which reference, residuals to add,
//! intra blocks and the level each can run at, edges to filter and theirs.
//! A finished picture goes to the `driver::Driver`, which runs pictures
//! in decoding order: one upload, then a launch for the inter blocks, one
//! for the residuals of blocks nothing depends on, one per intra level and
//! one per deblocking level. `docs/gpu-h264.md` has the whole of it.

mod driver;
mod edges;
pub(crate) mod enc;
pub(crate) mod kernels;
mod record;
#[cfg(test)]
mod tests;

pub(crate) use driver::{Driver, Output, Slot, Ticket};
pub(crate) use record::Recorder;

use super::device::Kernel;
use crate::picture::ChromaFormat;

/// The kernels as the host runs them, by name.
macro_rules! host_kernels {
    ($module:ident; $($name:ident($params:ident)),* $(,)?) => {
        $(
            #[allow(non_upper_case_globals)]
            pub(crate) static $name: Kernel = {
                unsafe fn host(params: *const u8, item: u32) {
                    // SAFETY: a launch passes this kernel's own block.
                    unsafe {
                        #[allow(clippy::cast_ptr_alignment, reason = "the parameter block is the kernel's own, passed by its address")]
                        $module::$name(&*params.cast::<$module::$params>(), item)
                    }
                }
                Kernel { name: stringify!($name), host }
            };
        )*
    };
}

pub(crate) use host_kernels;

/// The launchable kernels.
pub(crate) mod table {
    use super::{Kernel, kernels};
    kernels::h264_kernels!(host_kernels, kernels);
}

/// How a picture's planes lie in its sample buffer: one after the other,
/// without borders. Offsets, strides and sizes in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geometry {
    /// Where each plane starts.
    pub off: [u32; 3],
    /// Each plane's stride, which is its width.
    pub width: [u32; 3],
    /// Each plane's height.
    pub height: [u32; 3],
    /// All of them together.
    pub samples: u32,
}

impl Geometry {
    /// For `mbw x mbh` macroblocks; separate colour planes are three luma
    /// planes. `None` for a size the commands' fields cannot hold.
    pub fn new(mbw: usize, mbh: usize, chroma: ChromaFormat, separate: bool) -> Option<Self> {
        let (w, h) = (mbw * 16, mbh * 16);
        if w > 1 << 15 || h > 1 << 15 {
            return None;
        }
        let (cw, ch) = match chroma {
            _ if separate => (w, h),
            ChromaFormat::Monochrome => (0, 0),
            _ => {
                let (sw, sh) = chroma.subsampling();
                (w / sw as usize, h / sh as usize)
            }
        };
        let (y, c) = ((w * h) as u32, (cw * ch) as u32);
        Some(Geometry {
            off: [0, y, y + c],
            width: [w as u32, cw as u32, cw as u32],
            height: [h as u32, ch as u32, ch as u32],
            samples: y.checked_add(2 * c)?,
        })
    }
}
