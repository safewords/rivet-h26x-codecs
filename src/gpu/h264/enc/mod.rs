//! H.264 encoding on a [`Device`](crate::gpu::device::Device): everything
//! that touches samples. `docs/gpu-h264-encode.md` has the design.
//!
//! [`Engine::encode`] makes one picture's launches: load the source, search,
//! decide, transform, reconstruct, filter, and pack what the entropy coder
//! needs. `encode::h264::device` is the other half: picture types, headers,
//! and the syntax, from the packed records.

mod engine;
pub(crate) mod kernels;
#[cfg(test)]
mod tests;

pub use engine::DeviceStats;
pub(crate) use engine::{Engine, Flying, Frame, Picture, Setup, Source};

use super::kernels as h264_dec;
use crate::gpu::device::Kernel;

/// The launchable kernels.
mod table {
    use super::{Kernel, kernels};
    use crate::gpu::h264::host_kernels;
    use kernels::batch;
    kernels::h264_enc_kernels!(host_kernels, batch);
}
