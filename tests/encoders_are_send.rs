//! An encoder may be made on one thread and used on another, with every
//! feature: rivet's worker pools do.

fn is_send<T: Send>() {}

#[test]
fn encoders_are_send() {
    is_send::<h26x::encode::h264::H264Encoder>();
    is_send::<h26x::encode::h265::H265Encoder>();
}
