# H.265 reconstruction on a GPU

`HevcDecoder::with_device(threads, device)` (feature `gpu`) decodes H.265 with
the bitstream work on the CPU and all the sample work on a device's general
cores: no fixed-function video decoder is involved. The pictures are the
software decoder's, sample for sample.

The same kernels run in two places: compiled to PTX for an NVIDIA card, and as
ordinary functions on `HostDevice`, a device made of CPU threads.

`HostDevice` is for checking, not for speed. How fast cards are is in rivet's
`docs/codec-decode.md`.

## Who does what

| CPU | Device |
|---|---|
| parameter sets, slice headers, reference picture sets | inter prediction, weighting |
| CABAC, all syntax | inverse transforms, transform skip, RDPCM, bypass |
| motion vector prediction and merging | cross-component prediction |
| coefficient scaling (scaling lists) | intra prediction |
| deciding which edges to deblock, and how strongly | deblocking, SAO |
| output order | cropping and packing for output |

While a slice is parsed, a recorder (`src/gpu/hevc/record.rs`) writes a command
where the software decoder would have made samples. There is one recorder per
substream (slice segment, tile or WPP row), so parsing stays as parallel as it
was. When a picture's last substream has ended, `build.rs` joins the records in
decoding order into one buffer, which is uploaded once.

## The launches of a picture

Every launch has the same parameter block. They differ in the kernel and in
the range of items, one item being one block or segment.

1. `hevc_inter_luma`, `hevc_inter_chroma`: every inter block, at most 16x16
   luma samples each. Reference samples outside the picture are read at the
   nearest position inside.
2. The residuals of every block, intra ones too, into planes of their own:
   `hevc_blocks` for those without a transform, `hevc_columns` and `hevc_rows`
   for the rest, one item being four lines of a block; `hevc_cross` for the
   chroma ones that take a share of luma's residual (4:4:4). Inter blocks get
   theirs added here.
3. `hevc_intra` once per level: one item predicts a 4x4 part of a block, reading
   only the neighbours that part needs, and adds the residual.
4. `hevc_deblock` twice: every vertical edge, then every horizontal one.
5. `hevc_sao` once, over the whole picture, into a second surface.

A picture put out takes one `hevc_pack` launch and one download, both begun as
soon as the picture's own launches are. A picture that is not put out is never
downloaded.

### Levels

An intra block reads neighbours that must be finished. Its level is one more
than the highest level among the 4x4 squares its mode reads; inter samples are
level 0. Blocks of a level do not depend on each other and run together. Two
things keep the levels few: luma and chroma have maps of their own, and
neighbours a mode never looks at do not count.

An intra picture takes as many launches as its longest chain of blocks. In two
synthetic 1920x1080 clips of 12 pictures the I picture had 626 and 658 levels
(629 and 661 launches); the other 11 averaged about 15 launches each. **The many
short launches of I pictures are the largest part of a card's time**, which is
why an item is only a 4x4 part of a block: a launch lasts as long as its slowest
item.

## Memory

- Samples are 16 bits at every depth. Planes follow each other without padding.
- A picture is one surface; one with SAO uses a second while it is made.
  Surfaces go back to a free list when the last frame that refers to them goes.
- One upload buffer, one buffer for packed output, one small parameter buffer.
  Each grows when needed and is used again for the next picture. This relies on
  the device doing its calls in order.
- The largest stack frames in the PTX are the inter kernels' 1760 bytes.

## Threads

Pictures are given to the device in decoding order, by whichever thread
finishes the next one. A later picture can be parsed as soon as the motion
vectors it needs from an earlier one are there: samples are never waited for.
A picture counts as complete once its launches have been queued, so with an
asynchronous device parsing runs ahead of the reconstruction. Asking for a
picture with `next_picture` waits for its download. `try_next_picture` returns
one whose download has arrived, and waits only when 16 are ready: the device's
memory is not a place to queue a film.

## What is refused

`push_nal` returns `Error::Unsupported` at the parameter set, before any
picture that uses it:

- more than 12 bits, or extended precision processing
- separate colour planes
- palette mode, prediction from the current picture, the adaptive colour
  transform (screen content coding)
- a picture side above 65528 samples

Layers above the base layer are ignored, as in the software decoder.

## When something goes wrong

- **Lost or damaged data:** the picture is filled with mid-grey before its
  launches, and a lost reference is a mid-grey picture. Warnings and errors are
  the software decoder's. The samples of the damaged pictures are not
  necessarily the same as its.
- **The device fails:** `push_nal` and `flush` return `Error::Device` from then
  on, and no more pictures come out.

`HevcDecoder::device_stats` says what the device was asked to do.

## How it was checked

On NVIDIA cards (GTX 1080, RTX 2060 SUPER, RTX 5060), through rivet's
`cuda_decode`, `cuda_many` and `cuda_quality` tests: every picture of random
streams of this crate's encoder, of film, and of the streams of noise below
(kept with `H26X_KEEP=dir`) equals the software decoder's.

On `HostDevice`:

`cargo test --release --features gpu gpu::hevc`:

- **Kernels against the software functions, random input:** intra prediction
  (35 modes, 4 sizes, neighbours missing), residuals of every kind and size,
  inter prediction (fractional phases, blocks far outside the picture,
  weights), deblocking; 8 to 12 bits.
- **Streams from this crate's encoder:** every chroma format, 8 to 12 bits,
  odd sizes, B pictures, weighted prediction, lossless.
- **Streams of noise:** parameter sets with random tools, slice data of random
  bits. Any bits decode to some legal syntax, so this reaches what the encoder
  never writes: PCM, transform skip, RDPCM, rotation, cross-component
  prediction, constrained intra, tiles, WPP, slices, dependent slices, all
  partitions. `H26X_NOISE=20000` sets the number of streams; that run compared
  13,938 usable streams, each on three combinations of threads.
- **Trouble:** slices dropped, cut and repeated; a device that fails at any of
  its calls.

SAO has no test of its own: the noise streams cover it (both types, unequal
depths, slices and tiles that must not be crossed).

Not covered: scaling lists other than the default ones, long-term references,
reference list modification, and slices in pictures that also have tiles or
WPP. All four are the parser's business, which both decoders share. **No
conformance suite has been run through this path.** To do that:

```sh
cargo build --release --features gpu --example h26xdec
HOST_DEVICE=4 DEC=/path/to/h26xdec tools/conformance/hevc/run_conf.sh
```

`HOST_DEVICE` is the number of threads of the host device. `h26xdec` itself
reads it from `H26XDEC_HOST_DEVICE`.
