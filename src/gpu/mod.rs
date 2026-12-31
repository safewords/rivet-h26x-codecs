//! Reconstruction on a GPU: the syntax is decoded on the CPU, and what it
//! says to do to the samples is recorded and run as kernels on a
//! [`device::Device`].

pub mod fixed;
pub mod h264;
pub mod hevc;

/// The device: `rivet-gpu`'s, at the path it had when each codec had its own.
pub use ::gpu::device;

/// Pictures a decoder keeps for a caller that takes only those it need not
/// wait for. With more, it waits: they are the device's memory.
pub(crate) const BACKLOG: usize = 16;

/// With `H26X_KEEP=dir`, writes a test's stream there as `name`, each NAL unit
/// after its length in four bytes, little endian. rivet's `cuda_many` test
/// decodes such files on a card.
#[cfg(test)]
fn keep(name: &str, nals: &[Vec<u8>]) {
    let Some(dir) = std::env::var_os("H26X_KEEP") else {
        return;
    };
    let mut out = Vec::new();
    for n in nals {
        out.extend((n.len() as u32).to_le_bytes());
        out.extend(n);
    }
    std::fs::write(std::path::Path::new(&dir).join(name), out).expect("H26X_KEEP");
}
