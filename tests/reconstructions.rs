//! `keep_reconstructions(false)` holds nothing and changes no byte.

use h26x::encode::h264::H264Encoder;
use h26x::encode::h265::H265Encoder;
use h26x::encode::{Access, Config, RateControl};

const FRAMES: usize = 24;

fn frames(wide: bool) -> Vec<Vec<u8>> {
    (0..FRAMES)
        .map(|i| {
            let mut f = Vec::new();
            for at in 0..64 * 64 * 3 / 2 {
                let v = (at % 64 * 3 + at / 64 * 2 + i * 5) as u8;
                f.push(v);
                if wide {
                    f.push(v & 3);
                }
            }
            f
        })
        .collect()
}

fn configs() -> impl Iterator<Item = Config> {
    let rates = [
        RateControl::ConstantQp(28),
        RateControl::Bitrate { bps: 200_000 },
    ];
    rates.into_iter().flat_map(|rate| {
        [8, 10].map(|bit_depth| Config {
            width: 64,
            height: 64,
            gop: 10,
            bframes: 2,
            pyramid: true,
            threads: 2,
            bit_depth,
            rate,
            ..Config::default()
        })
    })
}

fn data(units: Vec<Access>) -> Vec<Vec<u8>> {
    units.into_iter().map(|a| a.data).collect()
}

macro_rules! check {
    ($name:ident, $encoder:ident, $keep:expr) => {
        #[test]
        fn $name() {
            for cfg in configs() {
                let run = |keep: Option<bool>| {
                    let mut e = $encoder::new(cfg.clone()).unwrap();
                    if let Some(keep) = keep {
                        $keep(&mut e, keep);
                    }
                    let mut units = Vec::new();
                    for f in frames(cfg.bit_depth > 8) {
                        units.extend(e.push(&f).unwrap());
                    }
                    units.extend(e.flush().unwrap());
                    (data(units), e.reconstructions().len())
                };
                let (bytes, kept) = run(None);
                assert_eq!((bytes.len(), kept), (FRAMES, FRAMES));
                assert!(run(Some(false)) == (bytes, 0), "{:?}", cfg.rate);
            }
        }
    };
}

check!(
    h264_keeps_none_when_told,
    H264Encoder,
    |e: &mut H264Encoder, k| e.keep_reconstructions(k).unwrap()
);
check!(
    h265_keeps_none_when_told,
    H265Encoder,
    |e: &mut H265Encoder, k| e.keep_reconstructions(k)
);
