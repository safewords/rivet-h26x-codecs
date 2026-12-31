# H.264 encoding on a GPU

With the feature `gpu`, `H264Encoder::with_device(config, device)` encodes
H.264 with every sample on a device, an NVIDIA card's CUDA cores in rivet, and
the syntax on the CPU. `push`, `flush`, `force_idr`, the configuration and the
access units are those of `H264Encoder::new`. It has run on three cards: see
[Speed](#speed) and [How it was checked](#how-it-was-checked).

```rust
let device = Box::new(h26x::gpu::device::HostDevice::new(4)); // or rivet's
let mut enc = h26x::encode::h264::H264Encoder::with_device(config, device)?;
let units = enc.push(&frame)?;   // and flush() at the end
enc.device_stats();              // launches, items, bytes each way
```

`reconstructions()` stays empty unless `keep_reconstructions(true)` was called
first, because it costs a copy of every picture.

| File | What it does |
|---|---|
| `src/gpu/h264/enc/kernels.rs`, `kernels/` | The kernels. `core` only; they use the decoder's (`../kernels.rs`) |
| `src/gpu/h264/enc/engine.rs` | Memory, and the launches of a few pictures at a time |
| `src/encode/h264/device.rs` | Picture types, headers, rate control, the writing threads |
| `src/encode/h264_pic/device.rs` | Walks the device's records in place of the software's decisions |

## Who does what

The CPU decides picture types, references and quantisers, writes the headers,
predicts the vectors it codes, and runs the software encoder's own CAVLC and
CABAC writers. Those writers walk a picture macroblock by macroblock and ask
for each one's decision; with a device the answer comes from its records.

The device returns 8 bytes a macroblock (kind, modes, coded block patterns,
quantiser) and a payload that has only what the kind needs: vectors, and the
levels of coded blocks as a mask of the nonzero ones and their values.

## Rounds

What limits a card is not samples but chains: an intra macroblock waits for the
ones beside it, a filtered edge for the ones before it, and a level of either
is a launch with a handful of macroblocks. A launch costs 6 to 25 us however
little it does. So up to four pictures share their launches. Each kernel of the
encoder takes a `Launch`: the parameter blocks of the pictures, and where the
items of each start among the launch's.

Pictures that share a round may not depend on each other. With three B
pictures in a pyramid a round is, once running, a P picture, the middle B
picture before it and the two others before that. The engine plans 8 pictures
ahead in coding order (`AHEAD`) and takes from the front whichever have had
their references launched. Without B pictures there is nothing to share, except
between I pictures. Above 9000 macroblocks a round has two pictures, above
40000 one, for the memory it takes (about 11 kB a macroblock and picture).

With a bitrate a round is one picture: the rate controller would have to plan
the quantisers of 8 pictures without hearing of any. Hearing six pictures late
already missed the target by more than 7% on a test clip.

A picture's reconstruction never waits for its entropy coding. Rounds are
finished in the order they were launched, at the same point of every run
however fast anything was, so the stream depends neither on `threads` nor on
the device's timing. A test codes the same clips with rounds of one and wants
the same bytes.

## A picture's launches

Everything a round needs is uploaded at once, its launches' descriptions
too, and the CPU waits for it once, in the middle. A P or B picture:

1. `load` the source, which was uploaded when it was pushed; three half-size
   copies (`halve`).
2. Motion: `coarse` search at an eighth of the size, an item a row of vectors;
   two `refine` stages; whole samples for all nine rectangles of a macroblock
   (`full`); half, then quarter samples (`sub`, an item a quarter of a
   rectangle, and `sub_best`); in B pictures both lists together (`bi`).
3. `guess`, what intra would cost; `decide`, twice, the partition and vectors,
   the second time with the first's neighbours for predictors.
4. `price` transforms each macroblock with that motion. `choose` then compares
   it with the motion that costs nothing, `P_Skip`'s or spatial direct's.
5. Prediction (the decoder's `h264_inter`), `luma` and `chroma` levels,
   `settle` (what is a skip; which residuals are not worth coding), `add`.
6. Boundary `strengths`. The CPU reads one byte a macroblock here and puts the
   intra macroblocks and the edges in levels. This is the one wait.
7. Intra macroblocks, all at once: `draft` codes each block predicted from the
   source, so that there are neighbours with about the right noise; `try4`,
   `try8` and `try_chroma` weigh the modes against those, `pick` adds them up.
   One round of coding with neighbours as they are, in four colours, replaces
   the draft, and they are weighed again.
8. Intra macroblocks in earnest, two launches a level. `trial` has eight
   threads a macroblock: the best 4x4 modes, the best 8x8 ones, each of the
   four 16x16 modes, and the two chroma planes, coded to the end into a tile
   of their own. `commit` copies the cheapest.
9. The records; the loop filter, two launches a level (the decoder's
   `h264_deblock_across` and `_down`), unless nothing predicts from the
   picture; the reference's half samples.

An I picture has 1, 7, 8 and 9, in 2 x rows + columns levels.

Two rules made the motion search fast. A thread that reads its 8 samples as one
aligned word costs a card what a thread that reads one of them does, and
threads that look at different macroblocks each cost a turn of the cache, so
every row is read once for all the vectors that need it.

**Skip.** A macroblock is only free if its vector is exactly the one predicted
from its neighbours' final vectors, which depend on theirs. `choose` runs in
four colours, (x + 2y) mod 4: no neighbour a prediction reads has the same
colour, so within a launch nobody reads what another writes. After the four, a
macroblock may have become free or stopped being so, so the round is repeated
8 times. Whether a macroblock really is a skip is decided afterwards, from the
finished motion (`settle`), and nothing relies on `choose` having converged.

**Quantisation** rounds each level to the nearest, down or to nothing by its
squared error and an estimate of its bits, and ends a block where that is
cheapest. It is not a trellis.

**Adaptive quantisation** is `encode::aq` on the device. A macroblock that codes
nothing has the quantiser of the one coded before it, which the loop filter
needs; `carry` finds those in three launches.

**What comes back is checked.** The marks decide the item counts and the
macroblock addresses of later launches, so they are checked before any is made:
no edge at the picture's own, all of an intra macroblock's others. The lengths
in the heads are held to the size of the buffer before anything is copied. Heads
and payloads are checked against what the kernels can write by the thread that
writes the slice, before it starts (0.2 to 1.2 ms of the CPU times below). Wrong records end the encoder with
`Error::Device`; records that are wrong but possible (another level, another
vector) cannot be told apart and give a valid slice of a wrong picture.

## What it takes

4:2:0, 4:2:2, 4:4:4 and monochrome, 8 to 14 bits; any size the software encoder
takes, up to 32768 a side; CAVLC and CABAC; the 8x8 transform; I, P and B
pictures with the pyramid; constant quantiser and average bitrate; adaptive
quantisation.

Refused when it is made, with `Error::Unsupported` naming the setting:
`interlace`, lossless, `weighted_pred`, explicit or implicit `b_weighting`,
`cpb_ms` (a buffer may ask for a picture to be coded again) and
`tree_lookahead`. A device's failure is `Error::Device`, then and from every
later call.

Accepted without meaning anything: `preset`, `subparts` and `legacy_decisions`,
which steer the software's search, and `max_refs`: pictures are predicted from
the nearest one each way. There are no partitions below 8x8, and no
intra macroblock with I_PCM.

**Rate control.** The pictures on their way are taken to spend what the model
says. The quantiser moves from the last picture accounted for by half of what
the model asks. With the software's rule each picture under way repeated the
same correction, and the quantiser swung by 20 steps. On the test clips (120
pictures, 150 to 600 kbit/s) the rate is within 3% of the target.

## Compression

BD-rate (luma PSNR, quantisers 22, 27, 32, 37) against the software encoder
with the same configuration: 8x8 transform, CABAC, constant quantiser, and
`bframes: 0` or 3 with the pyramid. Negative is fewer bits than the software.
"+tree" is the software with `tree_lookahead` (15 for veryfast, 40 for
medium), which the device does not have.

352x288, 25 pictures, percent:

| Clip | B pictures | veryfast | medium (default) | veryfast +tree | medium +tree |
|---|---|---|---|---|---|
| Moving | 0 | -22.6 | -17.4 | -26.7 | -21.7 |
| Cuts | 0 | -14.5 | -11.2 | -10.9 | -7.1 |
| Camera | 0 | -19.9 | -14.4 | -21.9 | -17.4 |
| Grass | 0 | -1.7 | -0.5 | -2.4 | -1.0 |
| Screen | 0 | -17.0 | +5.1 | +2.5 | +3.1 |
| Moving | 3 | -19.1 | -9.7 | -11.0 | +0.6 |
| Cuts | 3 | -9.2 | -5.7 | -6.3 | -3.0 |
| Camera | 3 | -14.4 | -3.7 | -18.2 | -6.8 |
| Grass | 3 | -49.2 | -29.7 | -4.9 | +16.2 |
| Screen | 3 | -29.6 | -5.6 | -8.3 | -5.5 |
| **Mean** | | -19.7 | -9.3 | -10.8 | -4.3 |

1280x720, 9 pictures, percent:

| Clip | B pictures | veryfast | medium (default) | veryfast +tree | medium +tree |
|---|---|---|---|---|---|
| Moving | 0 | -16.8 | -12.1 | -20.2 | -15.5 |
| Cuts | 0 | -12.5 | -9.1 | -10.7 | -7.2 |
| Camera | 0 | -14.0 | -7.4 | -14.8 | -8.7 |
| Grass | 0 | -1.3 | +0.2 | -1.3 | -0.2 |
| Screen | 0 | +2.9 | +6.6 | +3.1 | +6.1 |
| Moving | 3 | -7.7 | -1.9 | -7.9 | -4.8 |
| Cuts | 3 | -7.3 | -3.9 | -6.8 | -4.3 |
| Camera | 3 | -6.9 | +2.6 | -14.7 | -4.3 |
| Grass | 3 | -16.4 | -17.3 | -4.6 | +10.6 |
| Screen | 3 | +1.1 | +6.8 | -0.7 | +3.6 |
| **Mean** | | -7.9 | -3.5 | -7.9 | -2.5 |

The clips are drawn by the tests: textures under a moving camera or with moving
objects, scene cuts, contrasty fine texture, and text on a screen. The prices
and the lambda scales in the kernels were tuned on these five kinds of clip at
352x288, one drawing of them, so the numbers are flattered; another drawing
gives the same to within 3 points for most (`H264_ENC_BD_SEED=77`). The `veryfast`
mean is pulled down by one clip (Grass with B pictures). Against the software on real
footage it has not been measured here. Subpartitions, more references and `tree` are
what the software has and the device does not. The weakest cases are screen
content, and fine texture with B pictures against `medium` with `tree`.

`H264_ENC_BD=full cargo test --release --features gpu --lib bd_rate_against -- --ignored --nocapture`
prints this and every point; `H264_ENC_BD_SIZE=720p` for the second table.

## Work for a 1080p picture

| | I | P, QP 22 | P, QP 32 | P/B, QP 22 | P/B, QP 32 |
|---|---|---|---|---|---|
| Launches | 1044 | 501 | 143 | 124 | 94 |
| of these, filter levels (two launches each) | 254 | 217 | 37 | 42 | 27 |
| Items, thousands | 4618 | 1494 | 925 | 1301 | 1389 |
| Uploaded, MB | 3.18 | 3.21 | 3.19 | 3.19 | 3.19 |
| Downloaded, kB | 3021 (QP 22), 1444 (QP 32) | 661 | 125 | 275 | 114 |
| CPU, ms | | 10.5 | 3.7 | 6.9 | 3.7 |
| Software encoder (`veryfast`), ms | | 54 | 25 | 49 | 24 |

Averages over a clip of 9 pictures of the moving texture; the CPU's and the
software's times include its I picture.

`cargo test --release --features gpu --lib work_per_1080p -- --ignored --nocapture`
prints these. CPU time is everything outside the device, writing included, on
one thread of an Apple M-series machine that was doing other work too. The
upload is the picture itself. With B pictures a launch serves several, so there
are fewer for each.

The PTX has 38 kernels, no unresolved symbol and no panic. The largest stack
frame is `h264_enc_trial`'s 1168 bytes.

## Speed

Pictures a second of a rendered film (Big Buck Bunny) through rivet, encoder
alone, constant quantiser, three B pictures, the card not shared:

| | GTX 1080 | RTX 5060 |
|---|---|---|
| 1280x720, 240 pictures, QP 27 | 62 | 54 to 57 |
| the same, QP 32 | 64 | 52 to 77 |
| 1280x720, 40 pictures, QP 22 / 27 / 32 / 37 | 48 / 50 / 53 / 55 | 42 / 33 / 48 / 45 |
| 1920x1080, 120 pictures, QP 27 | 41 | 26 |
| 1920x1080, 20 pictures, QP 22 / 27 / 32 / 37 | 28 / 30 / 32 / 32 | 17 / 26 / 24 / 23 |

The short runs pay for the start: some 40 blocks of page-locked memory.

The two are limited by different things. The GTX 1080 is busy all the time and
the CPU waits for it. The kernels, in milliseconds a picture (40 pictures, QP
27, each launch waited for): `trial` 8.1, `sub` 1.7, `full` 1.2, `decide` 1.1,
`choose` 1.1, the prediction 1.0, `commit` 0.9, the loop filter 1.1, the rest
2.6. An intra level costs what one thread takes for its longest way to code a
macroblock, so more of a card does not make it shorter.

The RTX 5060 that was measured waits for its CPU, a shared one with a load
near 60: `trial` takes 4.5 ms there and all else about 6, most of that the
waiting for each launch. Of 2.45 s for 121 pictures the copies of the
sources into page-locked memory took 1.3, the launches 0.3, and waiting for
the card 0.3. Copying 1.4 MB between two ordinary buffers took 0.2 to 6 ms on
that machine, and 0.13 to 0.25 on the other. Splitting the copy between four
threads did not help.
## How it was checked

On a GeForce GTX 1080 and an RTX 5060, through rivet's tests: `card_encode`
(the card's packets are those of the kernels on the CPU, 8 and 10 bits),
`card_trace` (every buffer is the same after every one of 803 launches, and at
10 bits), and 40 random configurations in `card_many`.

Everything else ran on `HostDevice`, CPU threads that take a launch's items in
a scrambled order.

`cargo test --release --features gpu --lib gpu::h264::enc`:

- every stream is decoded by the crate's software decoder and must equal the
  device's reconstruction, sample for sample: all kinds of clip at quantisers
  from 4 to 48, and random configurations (size, format, depth, GOP, entropy
  coding, rate, adaptive quantisation, threads). `H264_ENC_SEEDS=4000` and
  `H264_ENC_FIRST=50000` run more of them and others;
- the same bytes with 1 to 16 writing and 1 to 8 device threads, and with
  rounds of one picture;
- a device that fails at each of its calls in turn: an error, the units before
  it intact, no hang;
- a device whose marks, heads or payloads come back altered: a stream or
  `Error::Device`, no panic, and no launch or write outside the buffers (each
  has a guard behind it);
- average bitrate within 7% of the target; a forced IDR where it was asked for;
- the BD-rate of eight small clips against the software's `veryfast` stays
  where it was, because a broken search still makes a valid stream;
- the tables, and the adaptive quantisers against `encode::aq`.

Sixteen bugs were planted, at least one in each stage (a wrong picture edge, a
wrong neighbour, swapped lists, a wrong 4:2:2 DC quantiser, a dropped chroma
residual, a wrong strength, a lost quantiser, a short payload, a search that
forgets its result). Each failed at least one test; for one, `choose` left out,
the bounds on the BD-rate had to be tightened first.
