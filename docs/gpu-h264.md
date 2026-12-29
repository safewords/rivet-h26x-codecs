# H.264 reconstruction on a GPU

With the feature `gpu`, `H264Decoder::with_device(threads, device)` decodes
H.264 with the syntax on the CPU and every sample on a device, an NVIDIA card's
CUDA cores in rivet. It takes and returns exactly what the software decoder
does: `push_nal`, `try_next_picture`, `next_picture`, `flush`, and pictures in
ordinary memory. It is meant for the streams a card's own decoder refuses,
4:2:2, 4:4:4 and more than 8 bits above all.

The code is in `src/gpu/h264`:

| File | What it does |
|---|---|
| `kernels.rs` | The kernels and the commands they read. `core` only, no other part of the crate, so that rivet can compile the same file to PTX |
| `record.rs` | Turns each parsed macroblock into commands |
| `edges.rs` | Turns boundary strengths into deblocking commands, and orders them |
| `driver.rs` | Runs pictures on the device in decoding order; owns its memory |

A device is the trait `gpu::device::Device`. `HostDevice` is one made of CPU
threads. It runs a launch's items in a scrambled order, so that two items that
wrongly depend on each other give a wrong picture in the tests.

## Who does what

The CPU does the entropy decoding, dequantisation, the second-level (DC)
transforms, motion vector derivation, reference lists, the boundary strengths
and the output order: all the software decoder's own code. Where that decoder
would call `reconstruct` for a macroblock, this one calls the recorder.
Pictures are still parsed on several threads. Temporal and co-located direct
modes wait for the other picture's motion, never for samples, so parsing never
waits for the device.

The device does the prediction, the inverse transforms and the deblocking.

## A picture's launches

A picture is one upload, holding the parameters and all command arrays, and
then these launches:

1. `h264_inter`: every inter block, at most 8x8 luma samples, one item for each
   plane. References are read with clamped coordinates, so they have no border.
2. `h264_residual`: the residuals of inter blocks, and I_PCM samples.
3. `h264_intra`, once per level: intra blocks, each predicted and given its
   residual in one item.
4. `h264_deblock_across`, then `h264_deblock_down`, once per level: the
   vertical and the horizontal edges, one item being one line across a
   macroblock's edges. An MBAFF frame has `h264_deblock_mbaff` instead, one item
   a macroblock.

A picture going out takes one more launch (`h264_pack`, which crops and packs)
and one download, both begun as soon as the picture's own launches are. Pictures
that are not output are never downloaded. `try_next_picture` hands a picture out
once its copy has arrived and otherwise lets the caller send more of the stream;
with 16 waiting it does wait, so that a fast parser cannot fill the device's
memory. A field
without its pair takes one launch of `h264_double_field`.

**Intra levels.** A block's level is one more than the highest level among the
samples it reads. Inter and I_PCM samples are level 0. A block counts only the
neighbours its mode uses: vertical prediction does not wait for the left.

**Deblocking levels.** The standard filters macroblocks in raster order, each
on what the ones before it left. A macroblock's left edge changes the three
right-most columns of its left neighbour, and its top edge the three lowest
rows of its upper one. So a macroblock with a left edge comes after its left
neighbour. One with a top edge comes after its upper neighbour, and after the
upper right one if that has a left edge, because that edge changes the corner
this top edge reads. In an MBAFF frame the same holds for macroblock pairs, and
the bottom macroblock comes after the top one.

Launches for each picture, from this crate's encoder (4:2:0, 10-bit):

| Stream | I pictures | P and B pictures |
|---|---|---|
| 1920x1080 | 1342 to 1387 | 512 to 1041 |
| 1280x720, field pictures (each field) | 701 | 246 to 259 |
| 720x576, MBAFF | 480 | 160 to 178 |

Deblocking a whole 1080p picture takes 508 of these.
`cargo test --release --features gpu --lib launches_per_picture -- --ignored --nocapture`
prints them.

**A macroblock decoded twice** (only a damaged stream does it) starts a new
part of the picture: its launches 1 to 3 come after the first part's.

## Memory

Samples are 16 bits at every depth, planes one after another without borders: a
4:2:0 1080p picture is 6 MB, a 4:4:4 one 12 MB. There is one buffer for each
picture that is a reference, waits for output or is being parsed; each is
reused when the last to need it lets go. Besides these there are one buffer for
the commands, one for the packed output, a small one, and a grey picture if a
stream lacks a reference.

The largest stack frame in the PTX is 1024 bytes (`h264_inter`); `h264_intra`
has 768 and `h264_residual` 512.

## What it decodes

All the software decoder does: CAVLC and CABAC, 8 to 14 bits (luma and chroma
apart too), 4:0:0 to 4:4:4, separate colour planes, field pictures and MBAFF,
weighted prediction, scaling matrices, lossless, several slices, slice groups,
arbitrary slice order, SP and SI slices, data partitioning. What that decoder
refuses is refused here in the same way, and so is a picture more than 32768
luma samples wide or high.

When a device fails, the next `push_nal` or `flush` returns `Error::Device`,
and no more pictures come out. If it fails after the flush, while the last
pictures are copied out, they end early and another `flush` returns the error.

The two decoders differ in two known cases:

- **Interlaced pictures with separate colour planes.** The software decoder
  filters and pads the second and third plane as if they were progressive, and
  gets them wrong. This one gets them right.
- **Samples nothing decodes.** Where a slice is lost, both leave whatever the
  buffer held before, which is not the same thing in the two.

One more error is in the shared parser, so both have it: with separate colour
planes, an explicit weight table is read as if it had chroma weights.

## How it was checked

On NVIDIA cards (GTX 1080, RTX 2060 SUPER, RTX 5060), through rivet's
`cuda_decode`, `cuda_many` and `cuda_quality` tests: every picture of random
streams of this crate's encoder, of film, and of the noise below (kept with
`H26X_KEEP=dir`) equals the software decoder's. Everything else here ran on
`HostDevice`.

`cargo test --release --features gpu --lib gpu::h264` compares every picture
with the software decoder's, sample for sample, with 1 and 4 parsing threads:

- the streams in `tests/data`;
- streams of this crate's encoder: every chroma format at 8, 9, 10, 12 and 14
  bits, all interlaced codings, weights, lossless, odd sizes;
- streams with correct headers and random slice data (`tests/babble.rs`). These
  decode to macroblocks of every type and reach what the encoder never writes.
  `H26X_BABBLE=10` makes ten times as many, `H26X_SEED` others.

Separate colour planes are also compared with the monochrome streams they were
made from. Single kernels are compared with the software's functions for every
intra mode, availability, sample position, transform and boundary strength, at
five depths. Failing devices and damaged streams must neither hang nor panic.

`zz_census` counts the commands and modes the tests used:
`cargo test --release --features gpu --lib gpu::h264 -- --include-ignored --test-threads 1 --nocapture`.

`H26XDEC_HOST_DEVICE=4 tools/conformance/h264/run_conf.sh`, with an `h26xdec` built
with `--features gpu`, runs the conformance suites through this decoder. That
has not been done: the suites are not in the repository.
