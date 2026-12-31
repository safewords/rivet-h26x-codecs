# H.265 encoding on a GPU

`H265Encoder::with_device(cfg, device)` (feature `gpu`) encodes H.265 with all
the sample work on a device's general cores and the bitstream on the CPU: no
fixed-function video encoder is involved. The calls and the output are
`H265Encoder::new`'s; `device_stats` says what the device was asked to do.

The kernels run in two places: compiled to PTX for an NVIDIA card, and as
ordinary functions on `HostDevice`, a device made of CPU threads.

Three cards have run them, a GeForce GTX 1080 (Pascal), an RTX 2060 SUPER
(Turing) and an RTX 5060 (Blackwell): all make what `HostDevice` makes, byte for byte, and
"On a card" below says how fast.

## Who does what

| CPU | Device |
|---|---|
| GOP planning, references, rate control | padding the source, its pyramid |
| QP and Lagrangian of a picture | motion search, against reconstructed pictures |
| the order of the intra blocks | every decision: sizes, inter, intra, modes |
| merge index or vector difference, whichever says the device's motion cheapest | prediction, transform, quantisation, reconstruction |
| SAO merging | deblocking and SAO, their parameters too |
| CABAC, headers | the levels, packed |

The CPU never changes a decision. It finds the shortest legal way to say it,
with the software encoder's own writers (`write_tree`, `write_cu_*`).

## The launches of a picture

Files are `src/gpu/hevc/enc/`: `gpu.rs` makes the launches, `syntax.rs` writes,
`kernels/` has the kernels. CTBs are 32 (16 when a side is below 64),
units 32, 16 and 8.

A card is fast with many small items that all do the same, so nothing looks at
a whole block. What a candidate costs is found per 8x8 samples (a *tile*) and
written to a table; a second launch adds a block's tiles up and picks. A
transform is one item per column and then one per 4x4 levels. Neighbouring
items write neighbouring samples, eight at a time where they can.

1. `load`, `shrink` x3: the source, and its luma at 1/2, 1/4 and 1/8.
2. `coarse_rows`, `coarse` (everything within 128 samples, 64x64 cells at
   1/8), `refine`, `refine_rows`, `refine` (down to 16x16 cells; the last also
   tries everything within 16 samples), all references at once.
3. Per unit size, largest first: `start` and `window` (whole samples by SAD),
   `fraction` x2 (halves, quarters by SATD), `choose` after each.
4. `both`, `combine` (list 0, list 1 or the two), `smooth_tiles` and `smooth`
   x2 (chequerboards: a block weighs its neighbours' motion too),
   `skip_tiles`, `skip`; then the best is coded for trial: `inter_residual`,
   `trial_forward`, `trial_quantise`, `try_inter`.
5. `lines`, then twice `mode_tiles` and `modes`: planar, DC and every fourth
   direction, then those around the best. `intra_residual`, `trial_forward`,
   `trial_quantise` and `tried` code the three likeliest modes for trial, of an
   inter picture just the first, and quarters of larger blocks. 4x4 blocks are
   only for intra pictures. `guess`.
6. `decide` per size (this unit or the four below it), `spread`; three
   launches x4 let units take over a merge candidate's motion where that is
   cheaper (`propose_tiles`, `propose`, `adopt`).
7. `predict_luma`, `predict_chroma`, `residual`, `forward`, `quantise`,
   `shape` (one transform or four), `rebuild`.
8. The intra blocks, five launches per level of dependencies (below).
9. `deblock` x2, `tally`, `measure` and `sao`.
10. `count`, `place`, `total`, `pack`: the levels that are not zero, CTB after
    CTB, for one copy to the CPU.
11. Of a reference: `rows_between`, `between`, its luma at all 16 quarter
    sample positions, in 8 bits. The search reads those, and so does the
    prediction of 8 bit pictures from one reference inside it, where they are
    what a decoder makes.

The decoder's functions do the other interpolation, both filters and SAO. The
transforms and intra prediction are written again for small items; the tests
hold them to the decoder.

The parameters of all these launches differ in two numbers. All variants are
uploaded once per picture (`STEPS`).

### Intra

The estimate before the decisions predicts from the *source*'s neighbours, so
blocks do not wait for each other. That is good enough to choose sizes. The
mode is chosen again when the block is coded, among the estimate, the three
most probable modes, planar and DC, now with the real neighbours and the real
price of each mode; chroma's among its five.

A block waits for every neighbour decoded before it, as any mode may come out.
The blocks of a level go through `task_lines` (the samples around them),
`task_try` (the residual of every mode), `task_forward`, `task_quantise` and
`task_rebuild` (the cheapest is made in the picture), up to 512 blocks per
launch.

### Bits

What a level costs is modelled from its magnitude and its block's size
(`kernels/cost.rs`). The numbers are a least squares fit to 45,891 transform
blocks as the CABAC estimator prices them. Quantisation weighs the two nearest
levels and zero by them, and whole 4x4 groups. Signs are hidden always.

## Behind each other

Reconstruction does not wait for entropy coding, and the CPU seldom for the
device. A picture's turn is: launch the rest of the picture before it, whose
decisions have come by now, then all up to its own decisions, and return. The
caller's next picture is uploaded while the device decides. Up to
`Config::threads` threads write pictures meanwhile. A picture's bytes come at
most 4 pictures later than from the software encoder, 2 under a bitrate. That
number does not depend on the threads, so neither do the bytes: rate control
learns a picture's size always the same number of pictures late. Until then it
takes the picture to spend what its model says, and moves the quantiser from
the last picture it has the size of, by half of what the model asks
(`RateController::pick_qp_late`, which the H.264 encoder uses too).

There are no WPP entry points: the crate's writer has none, and whole pictures
are already written side by side.

## What is honoured, what is not

Works: 4:2:0 at 8, 9 and 10 bits, sides from 16 to 16384, I, P and B pictures
in every GOP shape of the scheduler, up to 4 references per list, constant QP,
average bitrate, SAO on or off, `force_idr`, colour and HDR metadata.

`Error::Unsupported` from `with_device`, naming the setting:

- `chroma` other than 4:2:0; `bit_depth` outside 8 to 10
- `RateControl::Lossless`; `cpb_ms` and `cbr` (they need pictures coded twice)
- `lookahead` under a bitrate; `aq_strength`
- `weighted_pred`, `b_weighting`; `interlace`
- a side below 16 or above 16384

Taken, but without effect, being settings of the software search:
`max_cu_depth`, `inter_parts` and a preset's tools. A preset keeps its GOP,
references, QP offsets and temporal vector prediction. `tree_lookahead` is
taken as 0: I pictures get the preset's fixed offset.

Reconstructions are kept only after `keep_reconstructions(true)`, each being a
copy out of the device.

Once the device has failed, that call and every later one gives
`Error::Device`. So does a device that gives back what no kernel makes: units
that do not tile the picture, a mode or reference that is not there, a vector
longer than the search goes, SAO parameters out of range, levels that do not
fill their CTB's words exactly or whose hidden signs are wrong
(`check.rs`). The units are checked before the intra blocks, which are ordered
and uploaded by them, so altered copies cannot become launches outside the
buffers. Altered copies that still make sense give a stream, with other
pictures in it.

## Measured

### On a card

*Big Buck Bunny*, 1280x720 and 1920x1080, 8 bits, the default settings, a
constant QP, `tests/card_quality.rs` of `rivet-codec`; pictures per second of
the whole encoder, nothing else using the card.

| | 1280x720, QP 27, 121 pictures | 1920x1080, QP 27, 60 pictures |
|---|---|---|
| GTX 1080 | 43.1 to 43.4 in three runs | 23.9 |
| RTX 5060 | 41 to 58 in six runs, 81 when its host was quieter | 27.0; 52 then |

BD-rate against the first version of these kernels, which looked at whole
blocks and made 1.4 (GTX 1080) and 3.5 (RTX 5060) pictures per second at
1280x720, by luma PSNR and by SSIM, QP 22 to 37:

| | PSNR | SSIM |
|---|---|---|
| 1280x720, 40 pictures from 120 | +1.2% | +0.8% |
| 1280x720, 24 pictures from 0 | +2.2% | +2.0% |
| 1920x1080, 24 pictures from 120 | +0.5% | +0.5% |

Against the software encoder, on the first of these: -2.8% by PSNR to the
draft tier, +8.7% to the standard one.

What an RTX 5060 is at per 1280x720 picture (40 pictures at QP 27, each launch
waited for, less what an empty one takes): 7.7 ms in 345 launches, of them
1.9 ms for the intra blocks (50 levels on average: an I picture has about 700,
the others 2 to 173), 2.0 ms for the motion search, 0.6 ms for
`mode_tiles`. A GTX 1080 takes 21.7 ms.

So the GTX 1080 is limited by its kernels, and the RTX 5060 by the CPU beside
it, a rented machine whose other tenants kept its memory busy; hence the
spread. Per picture that CPU took 20 ms: 5 to 11 to copy the picture's 1.4 MB
for the upload (0.4 ms on the other machine when its memory was quiet), 4 to 6
to make 300 launches, 2 to fetch the units, and some for each of the other
steps. With that copy split over four threads, which is not in the tree, three
runs taken by turns with three of those above gave 53, 79 and 53 pictures per
second for their 41, 43 and 58.

A card's driver compiles the kernels when they are first used, and keeps the
result: 4 s for the GTX 1080, about 20 s for the RTX 5060.

### Against the software encoder

BD-rate of luma PSNR at QP 22, 27, 32, 37, PSNR taken from this crate's
software decoder; positive is the device needing more bits. Clips of 49
pictures, 640x360: *a*, a slow scene (720p animation, halved); *b*, another
with more motion (cropped); *c*, procedural: grainy fractal texture under a
turning, zooming, panning camera with two objects over it. **These are from
before the kernels were cut into small items**, which cost what "On a card"
says; they were not measured again.

| | a | b | c | mean |
|---|---|---|---|---|
| all intra | +4.6% | +1.6% | -0.1% | +2.1% |
| I P P P | +0.9% | -0.0% | +3.9% | +1.6% |
| 2 B pictures | -0.2% | -3.4% | +6.0% | +0.8% |
| preset veryfast (fastest) | -1.9% | -7.8% | -9.8% | -6.5% |
| preset medium (default) | +5.8% | +0.9% | -7.4% | -0.3% |

The first three are without a preset's tools on the software side, SAO on.
Chroma PSNR gives -13% to +3% for them, -24% to +2% against veryfast and -23%
to +12% against medium. Three short clips: the direction is safe, the decimals
are not.

Average bitrate (from before, too), medium, 49 pictures at 24 per second, six runs (0.4 and
1.5 Mbit/s): 0.915 to 1.059 of the target, 5.0% off on average; the software
encoder 0.924 to 1.019. Counting on the planned size and moving the quantiser
as if nothing were late, as this encoder did first, gave 0.945 to 1.068, 4.2%
off, but 0.41 dB less at the rate it achieved (against the same clip's curve of
constant quantisers). With 0.25, 0.8 and 3 Mbit/s too, 15 runs: 6.9% off
against 7.3%, and 0.33 dB more. The worst is the procedural clip at
0.25 Mbit/s, 1.45 of the target either way.

### Work per 1280x720 picture

121 pictures of the clip at QP 27: 307 launches of 6.4 million items on
average, 1.42 MB up and 0.41 MB back. Of what comes back, 0.29 MB are the units
(20 bytes per 8x8 samples), the rest levels: as much is copied as the largest
picture of the same kind (intra or not) had so far and a quarter more, in one
go with the rest.

Writing a 1920x1080 picture took one CPU thread (Apple M-series, a busy
machine):

| | I | veryfast | medium |
|---|---|---|---|
| QP 22, device's pictures written | 6.3 ms | 2.6 ms | 2.6 ms |
| QP 22, software encoder in all | 405 ms | 125 ms | 211 ms |
| QP 32, written | 3.6 ms | 1.3 ms | 1.5 ms |
| QP 32, software encoder in all | 301 ms | 95 ms | 128 ms |

Not in the first of each pair: copying the source, and finding the order of
the intra blocks. Nor is the check of what the device gave back, which came later: on another
clip it added 4% to 22% to the writing, 4 ms at most.

### Stack

The largest frames in the PTX: `predict_luma` and `predict_chroma` 1780 bytes
(the decoder's own inter prediction), `measure` 504, `mode_tiles` 352,
`coarse_rows` 292, `tally` 256; all others 160 at most.

## How it was checked

`cargo test --release --features gpu gpu::hevc::enc`:

- **The decoder makes what the device made**, sample for sample, without a
  warning: 7 sizes from 16x16 up, odd ones too; 5 GOP shapes; 8, 9 and 10 bits;
  QP 0 to 51 in threes; flat, noise, moving, scene cuts, screen-like; seeded
  random configurations (`H26X_ENC_SEEDS=400` was run, 40 is the default).
- **The bytes do not depend on threads**, the encoder's or the device's, at a
  constant QP and under a bitrate.
- **A device that fails at any one of its calls** gives an error, and only
  errors after it.
- **A device whose copies come back altered** (`H26X_ENC_ALTERED=3000` was run
  in release, 300 is the default): a stream or
  `Error::Device`, no panic, not even one caught. Every launch is looked at
  before it is made: the intra blocks lie inside all that they index, and no
  other launch is longer than an unaltered one's. Without the check of the
  units, or that of the levels, this test fails.
- **A second reference is searched in its own pyramid**: two scenes by turns,
  each 48 and 32 samples on whenever it is back.
- **It codes about as well as the software encoder**: size and error within
  15% on 15 combinations. Bugs in the search and the decisions decode
  perfectly; this is what sees them.
- **Packed arithmetic is the plain kind**: SATD and SAD of two differences per
  number, and eight samples per number, against their definitions.
- **An intra mode costs what its prediction does**: all 35, every size, 8 and
  10 bits, sample by sample.
- Refusals by name, forced IDR pictures, a bitrate met, no padding in what is
  uploaded.

On both cards, with `rivet-codec`'s tests: the card's bytes are the host
device's (`card_encode`, 322x182 at 8 bits and 176x144 at 10), and every buffer
is the same after every launch (`card_trace`: 96x80, 176x144 and 322x182, 2 to
9 pictures; 10 bits at 176x144).

`h26xenc` takes `H26XENC_HOST_DEVICE=n` (feature `gpu`) to encode H.265 on a
host device of `n` threads.
