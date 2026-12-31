//! A card's own decoder, behind these ones: it takes a picture's slices as they
//! are, where a [`Device`](super::device::Device) takes kernels to run.
//!
//! What is left here is what such a decoder is told and does not find out for
//! itself: the parameter sets, the slice headers, which pictures are references
//! ([`H264Picture`], [`HevcPicture`]), and the order in which they are shown.
//! [`H264Decoder::with_fixed_function`](crate::h264::H264Decoder::with_fixed_function)
//! and [`HevcDecoder::with_fixed_function`](crate::hevc::HevcDecoder::with_fixed_function)
//! put one in. `rivet-vulkan-video` is one.

use std::sync::{Arc, Mutex};

use super::device::{DeviceError, DeviceResult};
use crate::sample::Sample;
use crate::{h264, hevc};

/// The most pictures that are decoded and not yet taken from the card.
pub(crate) const AHEAD: usize = 4;

/// A picture's slices, each with a start code (`00 00 01`) before it.
#[derive(Debug, Clone, Default)]
pub struct Slices {
    /// The slices, one after the other, as they were in the stream.
    pub data: Vec<u8>,
    /// Where each begins in `data`, at its start code.
    pub at: Vec<u32>,
}

impl Slices {
    pub(crate) fn push(&mut self, nal: &[u8]) {
        self.at.push(self.data.len() as u32);
        self.data.extend([0, 0, 1]);
        self.data.extend(nal);
    }
}

/// A reference picture of an H.264 picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264Reference {
    /// Its [`H264Picture::id`].
    pub id: u64,
    /// `FrameNum`, or `LongTermFrameIdx`.
    pub frame_num: u32,
    /// Which of the two.
    pub long_term: bool,
    /// The picture order counts of its top and its bottom field.
    pub poc: [i32; 2],
}

/// An H.264 frame to decode.
pub struct H264Picture<'a> {
    /// What later pictures call it. Never used twice.
    pub id: u64,
    /// The sequence parameter set.
    pub sps: &'a h264::Sps,
    /// The picture parameter set of the first slice.
    pub pps: &'a h264::Pps,
    /// The first slice's header.
    pub header: &'a h264::SliceHeader,
    /// Whether no slice refers to another picture.
    pub intra: bool,
    /// `PicOrderCnt` of its top and its bottom field.
    pub poc: [i32; 2],
    /// Every picture that is marked as a reference. The others will never be
    /// asked for again.
    pub references: &'a [H264Reference],
    /// The scaling lists in force, if there are any.
    pub scaling: Option<&'a h264::ScalingLists>,
    /// The slices.
    pub slices: &'a Slices,
}

/// A reference picture of an HEVC picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HevcReference {
    /// Its [`HevcPicture::id`].
    pub id: u64,
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// Marked "used for long-term reference".
    pub long_term: bool,
}

/// An HEVC picture to decode.
pub struct HevcPicture<'a> {
    /// What later pictures call it. Never used twice.
    pub id: u64,
    /// The sequence parameter set.
    pub sps: &'a hevc::Sps,
    /// The picture parameter set.
    pub pps: &'a hevc::Pps,
    /// The scaling lists in force, if there are any.
    pub scaling: Option<&'a hevc::ScalingList>,
    /// Whether every picture after it in decoding order can do without those
    /// before it (an IRAP picture), and whether it is an IDR picture.
    pub irap: bool,
    /// See `irap`.
    pub idr: bool,
    /// Whether a picture of its own temporal layer may refer to it.
    pub reference: bool,
    /// The bits of `st_ref_pic_set` in its slice headers; 0 if they name one of
    /// the sequence parameter set's.
    pub set_bits: u32,
    /// `NumDeltaPocs[RefRpsIdx]` of that set: 0 if it was not predicted.
    pub set_from: u32,
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// Every picture that is marked as a reference. The others will never be
    /// asked for again.
    pub references: &'a [HevcReference],
    /// `RefPicSetStCurrBefore`, `RefPicSetStCurrAfter` and `RefPicSetLtCurr`,
    /// by their ids.
    pub sets: [&'a [u64]; 3],
    /// The slices.
    pub slices: &'a Slices,
}

/// Decoded samples: a plane of luma, and one of Cb and Cr in turns at half the
/// size both ways. A sample of more than 8 bits is 16 bits, little endian, with
/// its value at the top.
#[derive(Debug, Clone, Copy)]
pub struct Samples<'a> {
    /// Luma.
    pub luma: &'a [u8],
    /// Chroma.
    pub chroma: &'a [u8],
    /// Bytes from one row to the next, in both.
    pub stride: usize,
    /// Whether the card found the stream damaged here.
    pub damaged: bool,
}

/// A picture that the card is at work on.
pub trait Decoding: Send {
    /// Waits for it, and shows its samples to `take`.
    ///
    /// # Errors
    ///
    /// If the card failed.
    fn finish(self: Box<Self>, take: &mut dyn FnMut(Samples<'_>)) -> DeviceResult<()>;
}

/// A card's own decoder.
pub trait FixedFunction: Send + Sync {
    /// Why it cannot decode streams with this parameter set, if it cannot.
    fn refuses_h264(&self, sps: &h264::Sps) -> Option<String>;

    /// Why it cannot decode streams with this parameter set, if it cannot.
    fn refuses_hevc(&self, sps: &hevc::Sps) -> Option<String>;

    /// Begins a picture. They come in decoding order.
    ///
    /// # Errors
    ///
    /// If the card failed.
    fn h264(&self, picture: &H264Picture<'_>) -> DeviceResult<Box<dyn Decoding>>;

    /// Begins a picture. They come in decoding order.
    ///
    /// # Errors
    ///
    /// If the card failed.
    fn hevc(&self, picture: &HevcPicture<'_>) -> DeviceResult<Box<dyn Decoding>>;
}

/// The card's decoder with its first failure, which everything after it reports.
pub(crate) struct Fixed {
    pub card: Box<dyn FixedFunction>,
    failed: Mutex<Option<DeviceError>>,
}

impl Fixed {
    pub fn new(card: Box<dyn FixedFunction>) -> Arc<Self> {
        Arc::new(Self {
            card,
            failed: Mutex::new(None),
        })
    }

    pub fn check(&self) -> DeviceResult<()> {
        match &*self.failed.lock().unwrap() {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    pub fn fail(&self, e: DeviceError) {
        self.failed.lock().unwrap().get_or_insert(e);
    }

    /// Waits for a picture. Whether it is one: `Some(true)` if it is damaged.
    pub fn finish(
        &self,
        picture: DeviceResult<Box<dyn Decoding>>,
        mut take: impl FnMut(&Samples<'_>),
    ) -> Option<bool> {
        let mut damaged = false;
        let done = picture.and_then(|p| {
            p.finish(&mut |s| {
                damaged = s.damaged;
                take(&s);
            })
        });
        done.map_err(|e| self.fail(e)).ok().map(|()| damaged)
    }
}

/// Copies the rows of a plane. `at` finds a row's start in `to`; there are
/// `turns` planes in turns in `from`, and this is number `turn`.
pub(crate) fn copy_rows<S: Sample>(
    from: &[u8],
    stride: usize,
    (turn, turns): (usize, usize),
    to: &mut [S],
    (width, height): (usize, usize),
    shift: u32,
    at: impl Fn(usize) -> usize,
) {
    for y in 0..height {
        let row = &from[y * stride..][..width * turns * S::BYTES];
        let o = at(y);
        let out = &mut to[o..o + width];
        if S::BYTES == 1 {
            for (o, v) in out.iter_mut().zip(row[turn..].iter().step_by(turns)) {
                *o = S::from_i32(i32::from(*v));
            }
        } else {
            let words = row.as_chunks::<2>().0.iter().skip(turn).step_by(turns);
            for (o, v) in out.iter_mut().zip(words) {
                *o = S::from_i32(i32::from(u16::from_le_bytes(*v) >> shift));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{Config, RateControl, h264::H264Encoder, h265::H265Encoder};
    use crate::h264::H264Decoder;
    use crate::hevc::HevcDecoder;
    use crate::{Error, Picture};

    /// A card that knows the pictures already, in decoding order: 4:2:0, with
    /// nothing cropped.
    #[derive(Default)]
    struct Knows {
        pictures: Vec<Picture>,
        /// The ids it was given.
        given: Arc<Mutex<Vec<u64>>>,
        refuses: bool,
        /// The picture that fails, counted from 0.
        fails: Option<usize>,
        damaged: bool,
    }

    struct Known {
        rows: [Vec<u8>; 2],
        stride: usize,
        damaged: bool,
    }

    impl Decoding for Known {
        fn finish(self: Box<Self>, take: &mut dyn FnMut(Samples<'_>)) -> DeviceResult<()> {
            take(Samples {
                luma: &self.rows[0],
                chroma: &self.rows[1],
                stride: self.stride,
                damaged: self.damaged,
            });
            Ok(())
        }
    }

    impl Knows {
        fn give(
            &self,
            id: u64,
            references: impl Iterator<Item = u64>,
            slices: &Slices,
        ) -> DeviceResult<Box<dyn Decoding>> {
            for &at in &slices.at {
                assert_eq!(slices.data[at as usize..][..3], [0, 0, 1]);
            }
            let mut given = self.given.lock().unwrap();
            for r in references {
                assert!(given.contains(&r), "a reference that was never given");
            }
            assert!(!given.contains(&id), "an id twice");
            let n = given.len();
            given.push(id);
            if self.fails == Some(n) {
                return Err(DeviceError("a test".into()));
            }
            let p = &self.pictures[n];
            let bytes = p.bit_depth.div_ceil(8) as usize;
            let (w, h) = (p.width as usize, p.height as usize);
            // Rows are longer than the picture, and 10 bits are at the top.
            let stride = w * bytes + 32;
            let put = |out: &mut [u8], at: usize| {
                if bytes == 1 {
                    out[0] = p.data[at];
                } else {
                    let v = u16::from_le_bytes([p.data[at * 2], p.data[at * 2 + 1]]);
                    let v = v << (16 - p.bit_depth);
                    out[..2].copy_from_slice(&v.to_le_bytes());
                }
            };
            let mut rows = [vec![0; stride * h], vec![0; stride * h / 2]];
            for y in 0..h {
                for x in 0..w {
                    put(&mut rows[0][y * stride + x * bytes..], y * w + x);
                }
            }
            for y in 0..h / 2 {
                for x in 0..w {
                    let plane = w * h + x % 2 * (w * h / 4);
                    let at = plane + y * (w / 2) + x / 2;
                    put(&mut rows[1][y * stride + x * bytes..], at);
                }
            }
            Ok(Box::new(Known {
                rows,
                stride,
                damaged: self.damaged,
            }))
        }

        fn why(&self) -> Option<String> {
            self.refuses.then(|| "not this one".into())
        }
    }

    impl FixedFunction for Knows {
        fn refuses_h264(&self, _: &h264::Sps) -> Option<String> {
            self.why()
        }

        fn refuses_hevc(&self, _: &hevc::Sps) -> Option<String> {
            self.why()
        }

        fn h264(&self, p: &H264Picture<'_>) -> DeviceResult<Box<dyn Decoding>> {
            assert!(p.intra || !p.references.is_empty());
            self.give(p.id, p.references.iter().map(|r| r.id), p.slices)
        }

        fn hevc(&self, p: &HevcPicture<'_>) -> DeviceResult<Box<dyn Decoding>> {
            for id in p.sets.iter().copied().flatten() {
                assert!(p.references.iter().any(|r| r.id == *id));
            }
            assert!(p.idr || p.set_bits > 0, "the encoder writes them all");
            self.give(p.id, p.references.iter().map(|r| r.id), p.slices)
        }
    }

    fn stream(hevc: bool, bit_depth: u32) -> Vec<Vec<u8>> {
        let config = Config {
            width: 128,
            height: 96,
            bit_depth,
            gop: 8,
            bframes: 2,
            rate: RateControl::ConstantQp(30),
            ..Config::default()
        };
        let mut data = Vec::new();
        for t in 0..13usize {
            let mut p = Vec::new();
            for i in 0..128 * 96 * 3 / 2 {
                let v = ((i % 128 + 3 * t) ^ (i / 128 * 5)) as u32 & 127;
                if bit_depth == 8 {
                    p.push(v as u8);
                } else {
                    p.extend((v as u16 * 7).to_le_bytes());
                }
            }
            data.push(p);
        }
        let mut out = Vec::new();
        macro_rules! encode {
            ($encoder:ty) => {{
                let mut e = <$encoder>::new(config).unwrap();
                for p in &data {
                    out.extend(e.push(p).unwrap());
                }
                out.extend(e.flush().unwrap());
            }};
        }
        if hevc {
            encode!(H265Encoder);
        } else {
            encode!(H264Encoder);
        }
        let nals = out.iter().flat_map(|a| crate::nal::annexb_nals(&a.data));
        nals.map(<[u8]>::to_vec).collect()
    }

    /// The pictures of a stream, as `card` makes them or as the CPU does.
    fn decode(hevc: bool, nals: &[Vec<u8>], card: Option<Knows>) -> crate::Result<Vec<Picture>> {
        let mut out = Vec::new();
        macro_rules! run {
            ($decoder:ident) => {{
                let mut d = match card {
                    Some(card) => $decoder::with_fixed_function(Box::new(card)),
                    None => $decoder::with_threads(2),
                };
                for n in nals {
                    d.push_nal(n)?;
                    while let Some(p) = d.try_next_picture() {
                        out.push(p);
                    }
                }
                d.flush()?;
                while let Some(p) = d.next_picture() {
                    out.push(p);
                }
            }};
        }
        if hevc {
            run!(HevcDecoder);
        } else {
            run!(H264Decoder);
        }
        Ok(out)
    }

    const KINDS: [(bool, u32); 3] = [(false, 8), (true, 8), (true, 10)];

    fn known(hevc: bool, nals: &[Vec<u8>]) -> (Vec<Picture>, Knows) {
        let shown = decode(hevc, nals, None).unwrap();
        let mut pictures = shown.clone();
        pictures.sort_by_key(|p| p.decode_index);
        let card = Knows {
            pictures,
            ..Knows::default()
        };
        (shown, card)
    }

    #[test]
    fn a_cards_pictures_come_out_in_order() {
        for (hevc, depth) in KINDS {
            let nals = stream(hevc, depth);
            let (shown, card) = known(hevc, &nals);
            let given = card.given.clone();
            let ours = decode(hevc, &nals, Some(card)).unwrap();
            assert_eq!(given.lock().unwrap().len(), 13);
            assert_eq!(ours.len(), shown.len());
            for (i, (a, b)) in ours.iter().zip(&shown).enumerate() {
                assert_eq!((a.poc, a.bit_depth), (b.poc, b.bit_depth), "picture {i}");
                assert!(a.data == b.data, "picture {i} of hevc {hevc}, {depth}-bit");
            }
        }
    }

    #[test]
    fn a_stream_that_the_card_refuses_is_not_begun() {
        for (hevc, depth) in KINDS {
            let nals = stream(hevc, depth);
            let (_, card) = known(hevc, &nals);
            let given = card.given.clone();
            let card = Knows {
                refuses: true,
                ..card
            };
            let done = decode(hevc, &nals, Some(card));
            assert!(
                matches!(&done, Err(Error::Unsupported(why)) if why.contains("not this one")),
                "{:?}",
                done.err()
            );
            assert!(given.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn a_card_that_fails_is_an_error() {
        for (hevc, depth) in KINDS {
            let nals = stream(hevc, depth);
            for at in [0, 5, 12] {
                let (_, card) = known(hevc, &nals);
                let card = Knows {
                    fails: Some(at),
                    ..card
                };
                let done = decode(hevc, &nals, Some(card));
                assert!(matches!(done, Err(Error::Device(_))), "picture {at}");
            }
        }
    }
}
