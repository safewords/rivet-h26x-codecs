//! The H.264 decoder: NAL dispatch, access-unit boundaries, POC and
//! reference marking on the caller's thread; slice decoding (CAVLC or
//! CABAC), row-pipelined deblocking and progress publication on a worker
//! per picture (frame threading, see [`crate::threading`]).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use crate::bitreader::BitReader;
use crate::cabac::Cabac;
use crate::dsp::h264::H264Dsp;
use crate::nal::{H264NalHeader, annexb_nals, unescape_rbsp};
use crate::picture::{ChromaFormat, Picture};
use crate::threading::{Pool, default_threads};
use crate::{Error, Result};

use super::cabac_mb::{
    CabacState, decode_end_of_slice, decode_mb_field, decode_mb_skip, parse_mb_cabac,
};
use super::cavlc::parse_mb_cavlc_parts;
use super::deblock::{DeblockParams, deblock_mb_rows};
#[allow(unused_imports)]
use super::dpb::MISSING_REF;
use super::dpb::{
    DecodedPic, Dpb, PendingOutput, PocState, RefEntry, RefMark, build_ref_lists, compute_poc,
};
use super::fmo::SliceGroupMap;
use super::frame::{Frame, FramePool, PARITY_FRAME, SharedFrame};
use super::mb::chroma_qp;
use super::mb::{InfoPool, MbKind, MbLayer, MbNeighbours, PicInfo, SliceCtx};
use super::pps::Pps;
use super::recon::{DeriveScratch, QpState, ReconScratch, SliceRefs, derive, reconstruct};
use super::slice::{Mmco, SliceHeader, SliceType};
use super::sps::{ScalingLists, Sps};
use super::transform::Dequant;
use crate::sample::Sample;

#[cfg(feature = "gpu")]
use crate::gpu::{fixed, h264 as gpu};

/// One slice handed to the picture's decoder, with its references resolved.
struct SliceJob<S: Sample> {
    hdr: SliceHeader,
    rbsp: Vec<u8>,
    pps: Arc<Pps>,
    dequant: Arc<Dequant>,
    /// The stream was made by x264 before build 151 (its user-data SEI
    /// says so): its 4:4:4 CABAC 8x8 `coded_block_flag` contexts followed a
    /// bug, reproduced on decode like libavcodec does.
    x264_old_444: bool,
    /// RefPicList0/1 (grey stand-ins already substituted).
    refs: [Vec<RefEntry<S>>; 2],
    /// `RefPicList1[0]` for direct prediction.
    col: Option<RefEntry<S>>,
    /// The picture's slice-group map when the PPS has more than one slice
    /// group (FMO): the slice walks `next` instead of `addr + 1`.
    fmo: Option<Arc<SliceGroupMap>>,
    /// A partitioned slice (7.3.2.9): partitions B and C, each its RBSP
    /// and the bit where its slice data starts; absent when the slice had
    /// none of that category. `rbsp` is then partition A.
    partitions: Option<Box<[Option<(Vec<u8>, u64)>; 2]>>,
}

/// A slice data partition A waiting for the B and C partitions that may
/// follow it (each immediately: 7.4.1.2.3).
struct PendingPartitions {
    nal: H264NalHeader,
    a: Vec<u8>,
    /// Partitions B and C as they arrived (RBSPs, NAL header byte included).
    bc: [Option<Vec<u8>>; 2],
}

/// The state of one picture's decoding: lives on the worker (or inline).
struct PictureDecoder<S: Sample> {
    frame: Arc<SharedFrame<S>>,
    /// Which picture this is: [`PARITY_FRAME`], or a field's parity.
    parity: u8,
    /// A field picture decodes into this half-height frame; its rows are
    /// interleaved into `frame` as they are published, its motion copied
    /// into `frame`'s frame-row layout as rows complete.
    field: Option<Frame<S>>,
    frames: FramePool<S>,
    info: Option<PicInfo>,
    /// The Cb / Cr colour planes' macroblock info when the picture is coded
    /// as separate colour planes (each plane is its own monochrome decode).
    plane_infos: [Option<PicInfo>; 2],
    separate_planes: bool,
    infos: InfoPool,
    sps: Sps,
    poc: i32,
    slices: Vec<DeblockParams>,
    /// Decoded macroblocks per MB row (a row is complete at `mb_width`).
    row_mbs: Vec<u16>,
    /// The next MB row whose completion has not been acted on.
    next_filter_row: usize,
    deblock: bool,
    warnings: Arc<AtomicU64>,
    dsp: H264Dsp<S>,
    /// Where the macroblocks go instead of into samples, on a device.
    #[cfg(feature = "gpu")]
    gpu: Option<OnDevice>,
}

/// A picture's commands, and its turn on the device.
#[cfg(feature = "gpu")]
struct OnDevice {
    commands: Box<gpu::Recorder>,
    ticket: gpu::Ticket,
    /// How the frame is handed out, if this finishes it.
    show: Option<gpu::Output>,
}

/// How `frame` is handed out from a device, `None` for a size no device
/// takes.
#[cfg(feature = "gpu")]
fn shown_as<S: Sample>(frame: &SharedFrame<S>, crop: (u32, u32, u32, u32)) -> Option<gpu::Output> {
    // SAFETY: only the shape is read, which was set before the frame was
    // shared.
    let f = unsafe { frame.get() };
    let separate = f.colour_planes.is_some();
    Some(gpu::Output {
        geo: gpu::Geometry::new(f.mb_width, f.mb_height, f.chroma, separate)?,
        crop,
        chroma: if separate {
            ChromaFormat::Yuv444
        } else {
            f.chroma
        },
        bit_depth: f.bit_depth,
        bit_depth_chroma: if separate {
            f.bit_depth
        } else {
            f.chroma_bit_depth()
        },
        bytes: S::BYTES as u32,
    })
}

impl<S: Sample> PictureDecoder<S> {
    /// Whether a device makes the samples.
    #[inline]
    #[cfg_attr(
        not(feature = "gpu"),
        allow(clippy::unused_self, reason = "only a device is asked")
    )]
    fn on_device(&self) -> bool {
        #[cfg(feature = "gpu")]
        return self.gpu.is_some();
        #[cfg(not(feature = "gpu"))]
        false
    }

    fn ensure_buffers(&mut self) {
        if self.info.is_none() {
            let mbw = self.sps.pic_width_in_mbs as usize;
            let mbh = self.sps.frame_height_in_mbs() as usize
                / if self.parity == PARITY_FRAME { 1 } else { 2 };
            self.info = Some(self.infos.take(mbw, mbh));
            if self.separate_planes {
                self.plane_infos = [
                    Some(self.infos.take(mbw, mbh)),
                    Some(self.infos.take(mbw, mbh)),
                ];
            }
        }
    }

    fn decode_slice(&mut self, job: SliceJob<S>) -> Result<()> {
        self.ensure_buffers();
        let on_device = self.on_device();
        let SliceJob {
            hdr,
            rbsp,
            pps,
            dequant,
            refs: ref_lists,
            col,
            x264_old_444,
            fmo,
            partitions,
        } = job;
        // SAFETY: this PictureDecoder is the picture's only writer; other
        // threads read only rows below the published progress. The Arc does
        // not move while `self` is borrowed.
        let shared: &SharedFrame<S> = unsafe { &*(Arc::as_ptr(&self.frame)) };
        let PictureDecoder {
            info,
            plane_infos,
            separate_planes,
            sps,
            poc,
            slices,
            row_mbs,
            next_filter_row,
            deblock,
            warnings,
            dsp,
            field,
            parity,
            #[cfg(feature = "gpu")]
            gpu,
            ..
        } = self;
        let parity = *parity;
        // A field picture works in its own half-height frame.
        let cur_main: &mut Frame<S> = match field {
            Some(f) => f,
            None => unsafe { shared.get_mut() },
        };
        let separate = *separate_planes;
        let mbaff = hdr.mbaff(sps);
        // The colour plane this slice decodes (8.1: separate colour planes
        // are three monochrome decodes; the plane picks its frame, its
        // macroblock info and its references' plane).
        let plane = if separate {
            hdr.colour_plane_id as usize
        } else {
            0
        };
        let n_planes = if separate { 3 } else { 1 };
        let cur_poc = *poc;

        // SAFETY: reference reads wait on progress.
        let mut refs = SliceRefs {
            frames: [
                ref_lists[0]
                    .iter()
                    .map(|e| unsafe { e.frame.get() }.plane_frame(plane))
                    .collect(),
                ref_lists[1]
                    .iter()
                    .map(|e| unsafe { e.frame.get() }.plane_frame(plane))
                    .collect(),
            ],
            shared: [
                ref_lists[0].iter().map(|e| &*e.frame).collect(),
                ref_lists[1].iter().map(|e| &*e.frame).collect(),
            ],
            col_shared: col.as_ref().map(|e| &*e.frame),
            col_parity: col.as_ref().map_or(PARITY_FRAME, |e| e.parity),
            pocs: [
                ref_lists[0].iter().map(|e| e.poc).collect(),
                ref_lists[1].iter().map(|e| e.poc).collect(),
            ],
            long_term: [
                ref_lists[0].iter().map(|e| e.long_term).collect(),
                ref_lists[1].iter().map(|e| e.long_term).collect(),
            ],
            ids: [
                ref_lists[0].iter().map(|e| e.frame.id as u16).collect(),
                ref_lists[1].iter().map(|e| e.frame.id as u16).collect(),
            ],
            parity: [
                ref_lists[0].iter().map(|e| e.parity).collect(),
                ref_lists[1].iter().map(|e| e.parity).collect(),
            ],
            col: col
                .as_ref()
                .map(|e| unsafe { e.frame.get() }.plane_frame(plane)),
            col_long_term: col.as_ref().is_some_and(|e| e.long_term),
            explicit: hdr.pred_weights.as_ref(),
            implicit: None,
            cur_poc,
            cur_field_poc: unsafe { shared.get() }.field_poc,
            cur_parity: parity,
            dsp: *dsp,
            bit_depth: sps.bit_depth_luma,
            bit_depth_chroma: sps.chroma_bit_depth(),
        };
        if hdr.slice_type.is_b() && pps.weighted_bipred_idc == 2 {
            refs.build_implicit();
        }

        let slice_num = slices.len() as u16;
        let sp_slice = matches!(hdr.slice_type, SliceType::Sp | SliceType::Si);
        slices.push(DeblockParams {
            disable_idc: hdr.disable_deblocking_filter_idc,
            offset_a: hdr.filter_offset_a,
            offset_b: hdr.filter_offset_b,
            sp_si: sp_slice,
        });
        let ctx = SliceCtx {
            slice_type: hdr.slice_type,
            slice_num,
            num_ref_idx: hdr.num_ref_idx_active,
            direct_spatial: hdr.direct_spatial_mv_pred,
            transform_8x8_mode: pps.transform_8x8_mode,
            constrained_intra_pred: pps.constrained_intra_pred,
            direct_8x8_inference: sps.direct_8x8_inference,
            // ChromaArrayType: 0 for a colour plane coded on its own.
            chroma_format_idc: if separate { 0 } else { sps.chroma_format_idc },
            cabac: pps.cabac,
            bit_depth: sps.bit_depth_luma,
            transform_bypass: sps.transform_bypass,
            scaling_plane: plane,
            x264_old_444,
            field_pic: hdr.field_pic,
            mbaff,
            sp: sp_slice,
            sp_switch: hdr.sp_for_switch || hdr.slice_type == SliceType::Si,
            sp_qs: hdr.slice_qs,
            sp_qsc: [
                chroma_qp(hdr.slice_qs, pps.chroma_qp_index_offset, 0),
                chroma_qp(hdr.slice_qs, pps.second_chroma_qp_index_offset, 0),
            ],
        };
        let mut qps = QpState {
            prev_qp: hdr.slice_qp,
            chroma_offset: [
                pps.chroma_qp_index_offset,
                pps.second_chroma_qp_index_offset,
            ],
        };
        let mut dscratch = DeriveScratch::default();
        let mut rscratch = ReconScratch::<S>::default();
        let total_mbs = cur_main.mb_width * cur_main.mb_height;
        let mbw = cur_main.mb_width;
        // `addr` counts macroblocks in decoding order: raster, or in an MBAFF
        // frame pair by pair (`2 * pair + bottom`); `store` maps it to the
        // storage address (frame row raster).
        let store = |a: usize| -> usize {
            if mbaff {
                let pair = a / 2;
                (2 * (pair / mbw) + (a & 1)) * mbw + pair % mbw
            } else {
                a
            }
        };
        let mut addr = hdr.first_mb_in_slice as usize * if mbaff { 2 } else { 1 };
        if addr >= total_mbs {
            return Err(Error::bitstream("first_mb_in_slice beyond the picture"));
        }
        // NextMbAddress (8.2.2.8): the next macroblock of the slice group,
        // which without slice groups is simply the next macroblock.
        let next_mb = |a: usize| -> usize {
            match &fmo {
                None => a + 1,
                Some(m) => m.next[a] as usize,
            }
        };
        let data_start = (hdr.data_bit_offset / 8) as usize;
        let mut filters = RowFilters {
            row_mbs,
            next_filter_row,
            deblock: *deblock,
            on_device,
            shared,
            slices,
            dsp,
            parity,
            unit_rows: if mbaff { 2 } else { 1 },
        };
        let dq: &Dequant = &dequant;
        // MBAFF: the pair's mb_field_decoding_flag (decoded, or inferred from
        // the left / above pair when the pair carries none — 7.4.4).
        let mut pair_field = false;
        let infer_field =
            |info: &PicInfo, sa: usize| -> bool { infer_mb_field(info, sa, slice_num) };
        // Neighbours of the macroblock at storage address `sa`.
        // Luma-like planes and 4:2:0 / 4:2:2 chroma block rows whose
        // neighbouring nonzero counts the entropy decoders read.
        let (nz_planes, nz_chroma_rows) = match ctx.chroma_format_idc {
            1 => (1, 2),
            2 => (1, 4),
            3 => (3, 0),
            _ => (1, 0),
        };
        // (A function rather than a closure so the ~200-byte result is
        // built in place instead of copied out of a non-inlined closure.)
        #[inline(always)]
        #[allow(
            clippy::items_after_statements,
            reason = "it belongs beside the loop that calls it"
        )]
        fn derive_neighbours(
            nb: &mut MbNeighbours,
            info: &PicInfo,
            sa: usize,
            field: bool,
            mbaff: bool,
            slice_num: u16,
            planes: usize,
            chroma_rows: usize,
        ) {
            if mbaff {
                nb.derive_mbaff_into(info, sa, slice_num, field);
            } else {
                nb.derive_into(info, sa, slice_num);
            }
            nb.gather_nz(info, planes, chroma_rows);
        }
        macro_rules! neighbours {
            ($nb:ident, $info:expr, $sa:expr, $field:expr) => {
                derive_neighbours(
                    &mut $nb,
                    $info,
                    $sa,
                    $field,
                    mbaff,
                    slice_num,
                    nz_planes,
                    nz_chroma_rows,
                )
            };
        }
        let mut nb = MbNeighbours::default();
        let mut nb_bot = MbNeighbours::default();

        // The macroblock info of this slice's plane (a fresh borrow each
        // time, so the row filters can read every plane's in between).
        macro_rules! info {
            () => {
                (if plane == 0 {
                    info.as_mut()
                } else {
                    plane_infos[plane - 1].as_mut()
                })
                .expect("buffers ensured")
            };
        }
        // Decode one macroblock and account for it.
        macro_rules! mb_done {
            () => {{
                let all: [&PicInfo; 3] = [
                    info.as_ref().expect("buffers ensured"),
                    plane_infos[0]
                        .as_ref()
                        .unwrap_or(info.as_ref().expect("buffers ensured")),
                    plane_infos[1]
                        .as_ref()
                        .unwrap_or(info.as_ref().expect("buffers ensured")),
                ];
                #[cfg(all(test, feature = "gpu"))]
                MB_DONE.with_borrow_mut(|d| d.push((plane, store(addr))));
                filters.mb_done(store(addr), cur_main, &all[..n_planes]);
                addr = next_mb(addr);
            }};
        }

        // One macroblock layer for the whole slice, reset per macroblock.
        let mut layer = MbLayer::new(MbKind::I4x4);
        // The derived macroblock's samples: made here, or written down for a
        // device.
        macro_rules! samples {
            ($cur:expr, $info:expr) => {
                #[cfg(feature = "gpu")]
                if let Some(g) = gpu.as_mut() {
                    g.commands
                        .macroblock(&ctx, dq, $cur, $info, &nb, &layer, &refs)?;
                }
                if !on_device {
                    reconstruct(&ctx, dq, $cur, $info, &nb, &layer, &refs, &mut rscratch)?;
                }
            };
        }
        if pps.cabac {
            let mut cabac = Cabac::new(&rbsp[data_start..]);
            let mut st = CabacState::new(hdr.slice_type, hdr.cabac_init_idc, hdr.slice_qp);
            // MBAFF: a skipped top macroblock's pair flag comes from the
            // bottom macroblock (peeked right away — it is the next syntax
            // in the stream), so the top can be reconstructed with it.
            let mut peeked_bottom_skip: Option<bool> = None;
            loop {
                if addr >= total_mbs {
                    return Err(Error::bitstream("slice data runs past the picture"));
                }
                let info: &mut PicInfo = info!();
                let cur: &mut Frame<S> = cur_main.plane_frame_mut(plane);
                let sa = store(addr);
                let is_top = !mbaff || addr.is_multiple_of(2);
                if mbaff && is_top {
                    pair_field = infer_field(info, sa);
                }
                neighbours!(nb, info, sa, pair_field);
                let mut skipped = false;
                if !hdr.slice_type.is_intra() {
                    let skip = match peeked_bottom_skip.take() {
                        Some(k) => k,
                        None => {
                            decode_mb_skip(&mut cabac, &mut st, info, &nb, hdr.slice_type.is_b())
                        }
                    };
                    if skip {
                        let kind = if hdr.slice_type.is_b() {
                            MbKind::BSkip
                        } else {
                            MbKind::PSkip
                        };
                        layer.reset(kind, true);
                        layer.qp = qps.prev_qp;
                        st.prev_qp_delta_nonzero = false;
                        skipped = true;
                        if mbaff && is_top {
                            // Peek the bottom macroblock's skip flag; when it
                            // is coded, its mb_field_decoding_flag follows and
                            // applies to the pair. The bottom's neighbours see
                            // the top as a decoded skipped macroblock.
                            let m = &mut info.mbs[sa];
                            m.kind = kind;
                            m.slice = slice_num;
                            m.decoded = true;
                            m.field = pair_field;
                            neighbours!(nb_bot, info, sa + mbw, pair_field);
                            let bottom_skip = decode_mb_skip(
                                &mut cabac,
                                &mut st,
                                info,
                                &nb_bot,
                                hdr.slice_type.is_b(),
                            );
                            if !bottom_skip {
                                pair_field = decode_mb_field(&mut cabac, &mut st, &nb_bot);
                                info.mbs[sa].field = pair_field;
                                neighbours!(nb, info, sa, pair_field);
                            }
                            peeked_bottom_skip = Some(bottom_skip);
                        }
                    }
                }
                if !skipped {
                    if mbaff && is_top {
                        // A coded top macroblock carries the pair's flag; a
                        // coded bottom after a skipped top had it decoded at
                        // the peek, and one after a coded top shares it.
                        pair_field = decode_mb_field(&mut cabac, &mut st, &nb);
                        neighbours!(nb, info, sa, pair_field);
                    }
                    layer.field = pair_field;
                    parse_mb_cabac(
                        &mut cabac,
                        &mut st,
                        &ctx,
                        info,
                        &nb,
                        &cur.motion,
                        &mut layer,
                        dq,
                        &mut qps,
                    )?;
                }
                layer.field = pair_field;
                derive(&ctx, &qps, cur, info, &nb, &mut layer, &refs, &mut dscratch)?;
                samples!(cur, info);
                mb_done!();
                // No end_of_slice_flag after the top macroblock of an MBAFF
                // pair (7.3.4): a slice holds whole pairs.
                if is_top && mbaff {
                    continue;
                }
                if decode_end_of_slice(&mut cabac) {
                    break;
                }
                if cabac.overrun() {
                    return Err(Error::bitstream(
                        "CABAC slice data exhausted before end_of_slice_flag",
                    ));
                }
            }
        } else {
            // Partitions B and C (a missing one reads as empty: its
            // category had nothing to carry, 8.2.3).
            fn reader(q: Option<&(Vec<u8>, u64)>) -> BitReader<'_> {
                match q {
                    Some((d, at)) => {
                        let mut r = BitReader::new(d);
                        r.skip(*at as u32);
                        r
                    }
                    None => BitReader::new(&[]),
                }
            }

            let mut r = BitReader::new(&rbsp);
            r.skip(hdr.data_bit_offset as u32);
            let mut parts = partitions
                .as_ref()
                .map(|p| [reader(p[0].as_ref()), reader(p[1].as_ref())]);
            // MBAFF: whether the coded macroblock's pair flag was already
            // read (at the skipped top macroblock before it).
            let mut field_read = false;
            loop {
                let mut prev_skipped = false;
                if !hdr.slice_type.is_intra() {
                    let run = r.ue() as usize;
                    if run > total_mbs {
                        return Err(Error::bitstream("mb_skip_run out of range"));
                    }
                    for k in 0..run {
                        if addr >= total_mbs {
                            return Err(Error::bitstream("slice data runs past the picture"));
                        }
                        let info: &mut PicInfo = info!();
                        let cur: &mut Frame<S> = cur_main.plane_frame_mut(plane);
                        let sa = store(addr);
                        let is_top = !mbaff || addr.is_multiple_of(2);
                        if mbaff && is_top {
                            pair_field = infer_field(info, sa);
                            // The last skipped macroblock is a top one whose
                            // bottom is coded: the pair's flag is the next bit.
                            if k + 1 == run && r.more_rbsp_data() {
                                pair_field = r.flag();
                                field_read = true;
                            }
                        }
                        neighbours!(nb, info, sa, pair_field);
                        let kind = if hdr.slice_type.is_b() {
                            MbKind::BSkip
                        } else {
                            MbKind::PSkip
                        };
                        layer.reset(kind, false);
                        layer.qp = qps.prev_qp;
                        layer.field = pair_field;
                        derive(&ctx, &qps, cur, info, &nb, &mut layer, &refs, &mut dscratch)?;
                        samples!(cur, info);
                        mb_done!();
                    }
                    prev_skipped = run > 0;
                    if run > 0 && !r.more_rbsp_data() {
                        break;
                    }
                }
                if addr >= total_mbs {
                    return Err(Error::bitstream("slice data runs past the picture"));
                }
                let info: &mut PicInfo = info!();
                let cur: &mut Frame<S> = cur_main.plane_frame_mut(plane);
                let sa = store(addr);
                let is_top = !mbaff || addr.is_multiple_of(2);
                // The pair's flag comes with a coded top macroblock, or with
                // the bottom when the top was skipped (unless the skip run
                // already read it).
                if mbaff && (is_top || (prev_skipped && !field_read)) {
                    pair_field = r.flag();
                }
                field_read = false;
                neighbours!(nb, info, sa, pair_field);
                let t = r.ue();
                layer.field = pair_field;
                parse_mb_cavlc_parts(
                    &mut r,
                    parts.as_mut(),
                    &ctx,
                    info,
                    &nb,
                    t,
                    &mut layer,
                    dq,
                    &mut qps,
                )?;
                derive(&ctx, &qps, cur, info, &nb, &mut layer, &refs, &mut dscratch)?;
                samples!(cur, info);
                mb_done!();
                if r.overrun() {
                    return Err(Error::bitstream("CAVLC slice data exhausted"));
                }
                if !r.more_rbsp_data() {
                    break;
                }
            }
        }
        let _ = (mbw, warnings);
        Ok(())
    }

    /// The picture is over: finish the filters and publish completion.
    fn finish(mut self) {
        self.ensure_buffers();
        let on_device = self.on_device();
        // SAFETY: as in decode_slice.
        let shared: &SharedFrame<S> = unsafe { &*(Arc::as_ptr(&self.frame)) };
        let PictureDecoder {
            info,
            plane_infos,
            separate_planes,
            poc,
            slices,
            row_mbs,
            next_filter_row,
            deblock,
            warnings,
            dsp,
            field,
            parity,
            #[cfg(feature = "gpu")]
            gpu,
            ..
        } = &mut self;
        let parity = *parity;
        let cur: &mut Frame<S> = match field {
            Some(f) => f,
            None => unsafe { shared.get_mut() },
        };
        let info: &PicInfo = info.as_ref().expect("buffers ensured");
        let all: [&PicInfo; 3] = [
            info,
            plane_infos[0].as_ref().unwrap_or(info),
            plane_infos[1].as_ref().unwrap_or(info),
        ];
        let n_planes = if *separate_planes { 3 } else { 1 };
        let missing = all[..n_planes]
            .iter()
            .map(|i| i.mbs.iter().filter(|m| !m.decoded).count())
            .sum::<usize>();
        if missing > 0 {
            warnings.fetch_add(1, Ordering::Relaxed);
        }
        let mut filters = RowFilters {
            row_mbs,
            next_filter_row,
            deblock: *deblock,
            on_device,
            shared,
            slices,
            dsp,
            parity,
            unit_rows: if unsafe { shared.get() }.mbaff && parity == PARITY_FRAME {
                2
            } else {
                1
            },
        };
        filters.finish(cur, &all[..n_planes]);
        cur.poc = *poc;
        // On a device the picture is finished when its turn comes; its
        // motion is final now.
        #[cfg(feature = "gpu")]
        if let Some(mut g) = gpu.take() {
            if *deblock {
                g.commands.deblock(cur, &all[..n_planes], slices);
            }
            g.commands.finish();
            shared.set_derived(parity, crate::threading::Progress::COMPLETE);
            g.ticket.picture(g.commands, g.show);
        }
        if !on_device {
            shared.finish(parity);
        }
        if let Some(info) = self.info.take() {
            self.infos.give(info);
        }
        for pi in &mut self.plane_infos {
            if let Some(info) = pi.take() {
                self.infos.give(info);
            }
        }
        if let Some(f) = self.field.take() {
            self.frames.give(f);
        }
    }
}

#[cfg(all(test, feature = "gpu"))]
thread_local! {
    /// Test-only: colour plane and storage address of every macroblock
    /// decoded on this thread, in order, until somebody clears it.
    pub(crate) static MB_DONE: std::cell::RefCell<Vec<(usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The inferred `mb_field_decoding_flag` of the macroblock pair holding
/// storage address `sa` (7.4.4): the left pair's flag when that pair is
/// available (decoded, in slice `slice`), else the above pair's, else frame.
/// It is what a pair carrying no flag decodes as, and the flag a top
/// macroblock's neighbours are derived under before its pair's flag is
/// read. Crate-visible so the encoder's MBAFF writers derive exactly this.
pub(crate) fn infer_mb_field(info: &PicInfo, sa: usize, slice: u16) -> bool {
    let mbw = info.mb_width;
    let x = sa % mbw;
    let pr = (sa / mbw) / 2;
    let ok = |t: usize| info.mbs[t].decoded && info.mbs[t].slice == slice;
    if x > 0 && ok((2 * pr) * mbw + x - 1) {
        info.mbs[(2 * pr) * mbw + x - 1].field
    } else {
        pr > 0 && ok((2 * pr - 2) * mbw + x) && info.mbs[(2 * pr - 2) * mbw + x].field
    }
}

/// Row-pipelined deblocking of one picture: MB row `r` is filtered once row
/// `r + 1` is fully decoded (intra prediction reads unfiltered neighbours),
/// which settles row `r - 1` (its bottom lines are touched by row `r`'s top
/// edges); row `r - 1` is then edge-extended and published.
struct RowFilters<'a, S: Sample> {
    row_mbs: &'a mut Vec<u16>,
    next_filter_row: &'a mut usize,
    deblock: bool,
    /// The samples are on a device: only the progress is kept here.
    on_device: bool,
    shared: &'a SharedFrame<S>,
    slices: &'a Vec<DeblockParams>,
    dsp: &'a H264Dsp<S>,
    /// [`PARITY_FRAME`], or the field being decoded: its rows are then
    /// interleaved into the shared frame as they publish, and its progress
    /// counts frame rows (two per field row).
    parity: u8,
    /// Macroblock rows per unit of completion: 1, or 2 for an MBAFF frame
    /// (a pair row completes, filters and publishes together).
    unit_rows: usize,
}

impl<S: Sample> RowFilters<'_, S> {
    /// Frame rows covered once unit `r` of this picture is done.
    #[inline]
    fn frame_rows(&self, r: usize) -> i32 {
        (((r + 1) * 16 * self.unit_rows) * if self.parity == PARITY_FRAME { 1 } else { 2 }) as i32
    }

    /// `infos` is the macroblock info per colour plane (one entry, or three
    /// for separate colour planes — a row is then complete once all three
    /// planes have decoded it, and each plane is filtered as its own frame).
    fn mb_done(&mut self, addr: usize, frame: &mut Frame<S>, infos: &[&PicInfo]) {
        let info = infos[0];
        let mbw = info.mb_width;
        let u = self.unit_rows;
        let r = addr / mbw / u;
        self.row_mbs[r] += 1;
        let target = mbw * u * infos.len();
        let units = info.mb_height / u;
        while *self.next_filter_row < units
            && self.row_mbs[*self.next_filter_row] as usize >= target
        {
            let row = *self.next_filter_row;
            self.row_complete(row, frame, infos);
            *self.next_filter_row += 1;
        }
    }

    fn row_complete(&mut self, r: usize, frame: &mut Frame<S>, infos: &[&PicInfo]) {
        let u = self.unit_rows;
        if self.parity != PARITY_FRAME {
            // The field's motion goes into the shared frame's frame-row
            // layout before the row is announced (colocated readers).
            // SAFETY: this decoder owns the rows of its parity.
            let dst: &mut Frame<S> = unsafe { self.shared.get_mut() };
            dst.take_field_motion_row(frame, r, self.parity as usize);
        }
        // Derived (motion final — what a later picture's direct modes read)
        // and reconstructed are published together while the two passes run
        // back to back per macroblock.
        self.shared.set_derived(self.parity, self.frame_rows(r));
        self.shared.set_decoded(self.parity, self.frame_rows(r));
        if r >= 1 {
            if self.deblock && !self.on_device {
                for (k, info) in infos.iter().enumerate() {
                    deblock_mb_rows(
                        self.dsp,
                        frame.plane_frame_mut(k),
                        info,
                        self.slices,
                        (r - 1) * u,
                        r * u,
                    );
                }
            }
            if r >= 2 {
                self.publish(r - 2, frame);
            }
        }
    }

    fn publish(&mut self, r: usize, frame: &mut Frame<S>) {
        let rows = 16 * self.unit_rows;
        if self.on_device {
            // Nobody reads a reference's rows here.
            return;
        }
        if self.parity == PARITY_FRAME {
            frame.extend_rows(r * rows, (r + 1) * rows);
        } else {
            // Interleave the field's rows into the frame and extend that
            // field's borders there.
            // SAFETY: this decoder owns the rows of its parity.
            let dst: &mut Frame<S> = unsafe { self.shared.get_mut() };
            dst.interleave_field_rows(frame, r * rows, (r + 1) * rows, self.parity as usize);
            dst.extend_rows_parity(r * 2 * rows, (r + 1) * 2 * rows, self.parity as usize);
        }
        self.shared.set_done(self.parity, self.frame_rows(r));
    }

    fn finish(&mut self, frame: &mut Frame<S>, infos: &[&PicInfo]) {
        let info = infos[0];
        let mbw = info.mb_width;
        let u = self.unit_rows;
        let units = info.mb_height / u;
        for r in *self.next_filter_row..units {
            self.row_mbs[r] = (mbw * u * infos.len()) as u16;
            self.row_complete(r, frame, infos);
            *self.next_filter_row = r + 1;
        }
        if units > 0 {
            let last = units - 1;
            if self.deblock && !self.on_device {
                for (k, info) in infos.iter().enumerate() {
                    deblock_mb_rows(
                        self.dsp,
                        frame.plane_frame_mut(k),
                        info,
                        self.slices,
                        last * u,
                        (last + 1) * u,
                    );
                }
            }
            if last >= 1 {
                self.publish(last - 1, frame);
            }
            self.publish(last, frame);
        }
    }
}

/// What a cached slice-group map was built from. The PPS is held, not
/// its address: a dropped and re-sent PPS could land on the same one.
struct FmoKey {
    pps: Arc<Pps>,
    width: u32,
    height_units: u32,
    frame_mbs_only: bool,
    field_pic: bool,
    mbaff: bool,
    change_cycle: u32,
}

/// The last slice-group map built, with its key.
struct FmoCache {
    key: FmoKey,
    map: Arc<SliceGroupMap>,
}

/// A first field waiting for its second (main-thread view).
struct OpenField<S: Sample> {
    frame: Arc<SharedFrame<S>>,
    parity: u8,
    frame_num: u32,
    decode_index: u64,
}

/// The picture currently being fed (main-thread view).
struct Current<S: Sample> {
    /// The first slice's header (picture-level facts).
    hdr: SliceHeader,
    sps: Sps,
    poc: i32,
    had_mmco5: bool,
    decode_index: u64,
    frame: Arc<SharedFrame<S>>,
    /// [`PARITY_FRAME`], or the field's parity.
    parity: u8,
    /// Colour planes (bit `colour_plane_id`; bit 0 alone without separate
    /// planes) whose slice starting at MB 0 has been seen — a repeated first
    /// slice of a plane is a new picture.
    planes_started: u8,
    tx: Option<Sender<SliceJob<S>>>,
    inline: Option<PictureDecoder<S>>,
    /// What a card's own decoder will be given, instead of those two.
    #[cfg(feature = "gpu")]
    fixed: Option<ForCard>,
}

/// A picture for a card's own decoder, while its slices come.
#[cfg(feature = "gpu")]
struct ForCard {
    pps: Arc<Pps>,
    intra: bool,
    references: Vec<fixed::H264Reference>,
    slices: fixed::Slices,
}

/// The decoder for one sample type (see [`H264Decoder`], which picks it).
pub(crate) struct H264DecoderImpl<S: Sample> {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Arc<Pps>>>,
    dpb: Dpb<S>,
    poc_state: PocState,
    cur: Option<Current<S>>,
    dequant_cache: Option<(u32, u32, Arc<Dequant>)>,
    decode_index: u64,
    /// A complete grey frame of the current size, for missing references.
    grey: Option<Arc<SharedFrame<S>>>,
    output: VecDeque<Picture>,
    warnings: Arc<AtomicU64>,
    pool: Option<Arc<Pool>>,
    frames: FramePool<S>,
    infos: InfoPool,
    deblock: bool,
    next_id: u64,
    /// Geometry of the pictures in the DPB (macroblocks).
    dpb_dims: (usize, usize),
    dsp: H264Dsp<S>,
    /// The x264 build number from its user-data-unregistered SEI, when seen.
    x264_build: Option<u32>,
    /// The slice-group map of the last FMO slice, keyed by what it was
    /// built from (a re-sent PPS is a new `Arc`).
    fmo_cache: Option<FmoCache>,
    /// A decoded first field whose second field may follow.
    open_field: Option<OpenField<S>>,
    /// Output buffers, recycled through the pictures handed out.
    output_pool: crate::picture::OutputPool,
    /// A partitioned slice still collecting its partitions.
    partitions: Option<PendingPartitions>,
    /// The device that makes the samples, if one does.
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<gpu::Driver>>,
    /// The card's own decoder that decodes the slices, if one does.
    #[cfg(feature = "gpu")]
    fixed: Option<Arc<fixed::Fixed>>,
}

impl<S: Sample> H264DecoderImpl<S> {
    /// A decoder with `threads` workers; 0 or 1 decodes on the caller's thread.
    pub fn with_threads(threads: usize) -> Self {
        let pool = if threads > 1 {
            Some(Pool::new(threads, threads))
        } else {
            None
        };
        H264DecoderImpl {
            sps: (0..32).map(|_| None).collect(),
            pps: (0..256).map(|_| None).collect(),
            dpb: Dpb::new(),
            poc_state: PocState::default(),
            cur: None,
            dequant_cache: None,
            decode_index: 0,
            grey: None,
            output: VecDeque::new(),
            warnings: Arc::new(AtomicU64::new(0)),
            pool,
            frames: FramePool::new(),
            infos: InfoPool::default(),
            deblock: std::env::var_os("H26X_NO_DEBLOCK").is_none(),
            next_id: 1,
            dpb_dims: (0, 0),
            x264_build: None,
            open_field: None,
            dsp: H264Dsp::new(crate::dsp::Cpu::detect_honouring_env()),
            output_pool: crate::picture::OutputPool::default(),
            fmo_cache: None,
            partitions: None,
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "gpu")]
            fixed: None,
        }
    }

    /// Hands a picture out.
    #[cfg_attr(
        not(feature = "gpu"),
        allow(clippy::unnecessary_wraps, reason = "only a device can fail here")
    )]
    fn emit(&self, p: PendingOutput<S>) -> Option<Picture> {
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            p.frame.wait_and_get();
            let (slot, out) = (p.frame.slot.as_ref()?, shown_as(&p.frame, p.crop)?);
            // A failure stays with the driver, for the next push or flush.
            return g
                .output(slot, &out, p.poc, p.decode_index, &self.output_pool)
                .ok();
        }
        #[cfg(feature = "gpu")]
        if let Some(f) = &self.fixed {
            p.frame.wait_and_get();
            // Likewise.
            f.check().ok()?;
        }
        Some(p.into_picture(&self.output_pool))
    }

    /// The slice-group map for a slice of a picture under `pps` / `sps`
    /// (`None` without slice groups), built once per distinct
    /// `(PPS, geometry, slice_group_change_cycle)` and shared after that.
    ///
    /// `H26X_FMO_IDENTITY=1` hands every slice a one-group map instead of
    /// `None`: the same binary then decodes an ordinary stream through the
    /// slice-group path, which is how the cost of that path is measured
    /// against the `addr + 1` one.
    fn slice_group_map(
        &mut self,
        pps: &Arc<Pps>,
        sps: &Sps,
        hdr: &SliceHeader,
    ) -> Result<Option<Arc<SliceGroupMap>>> {
        static IDENTITY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let identity = *IDENTITY.get_or_init(|| std::env::var_os("H26X_FMO_IDENTITY").is_some());
        if pps.slice_groups.is_none() && !identity {
            return Ok(None);
        }
        let mbaff = hdr.mbaff(sps);
        let key = FmoKey {
            pps: pps.clone(),
            width: sps.pic_width_in_mbs,
            height_units: sps.pic_height_in_map_units,
            frame_mbs_only: sps.frame_mbs_only,
            field_pic: hdr.field_pic,
            mbaff,
            change_cycle: hdr.slice_group_change_cycle,
        };
        if let Some(c) = &self.fmo_cache {
            let k = &c.key;
            if Arc::ptr_eq(&k.pps, &key.pps)
                && (
                    k.width,
                    k.height_units,
                    k.frame_mbs_only,
                    k.field_pic,
                    k.mbaff,
                    k.change_cycle,
                ) == (
                    key.width,
                    key.height_units,
                    key.frame_mbs_only,
                    key.field_pic,
                    key.mbaff,
                    key.change_cycle,
                )
            {
                return Ok(Some(c.map.clone()));
            }
        }
        let map = if let Some(sg) = &pps.slice_groups {
            super::fmo::build(sg, sps, hdr.field_pic, mbaff, hdr.slice_group_change_cycle)?
        } else {
            let total = (sps.pic_width_in_mbs * sps.frame_height_in_mbs()
                / if hdr.field_pic { 2 } else { 1 }) as usize;
            SliceGroupMap {
                next: (1..=total as u32).collect(),
                group: vec![0; total],
            }
        };
        let map = Arc::new(map);
        self.fmo_cache = Some(FmoCache {
            key,
            map: map.clone(),
        });
        Ok(Some(map))
    }

    /// Non-fatal problems seen so far (concealed references, dropped slices).
    pub fn warnings(&self) -> u64 {
        self.warnings.load(Ordering::Relaxed)
    }

    /// Feed one NAL unit (with its header byte, without start code).
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        let Some(hdr) = H264NalHeader::parse(nal) else {
            return Ok(());
        };
        // Slice data partitioning (8.2.3): partitions B and C follow their
        // partition A immediately, so anything else ends the slice.
        if let Some(p) = &mut self.partitions {
            if let 3 | 4 = hdr.unit_type {
                let k = hdr.unit_type as usize - 3;
                if p.bc[k].is_none() && (k == 1 || p.bc[1].is_none()) {
                    p.bc[k] = Some(unescape_rbsp(nal));
                } else {
                    self.warnings.fetch_add(1, Ordering::Relaxed);
                }
                if k == 1 {
                    self.decode_partitioned()?;
                }
                return Ok(());
            }
            self.decode_partitioned()?;
        }
        match hdr.unit_type {
            1 | 5 => {
                let rbsp = unescape_rbsp(nal);
                self.decode_slice(hdr, nal, rbsp, None)
            }
            7 => {
                let rbsp = unescape_rbsp(&nal[1..]);
                let sps = Sps::parse(&rbsp)?;
                let id = sps.id as usize;
                if let Some(old) = &self.sps[id]
                    && *old != sps
                    && self.cur.is_some()
                {
                    self.finish_picture()?;
                }
                self.sps[id] = Some(sps);
                // The tables derive from the parameter sets' scaling lists,
                // which a re-sent set may change without changing its id.
                self.dequant_cache = None;
                Ok(())
            }
            8 => {
                let rbsp = unescape_rbsp(&nal[1..]);
                let sps_tab = &self.sps;
                let pps = Pps::parse(&rbsp, &|id| sps_tab.get(id as usize).cloned().flatten())?;
                #[cfg(feature = "gpu")]
                if self.fixed.is_some() && pps.num_slice_groups > 1 {
                    return Err(Error::unsupported("slice groups on a card's own decoder"));
                }
                let id = pps.id as usize;
                if let Some(old) = &self.pps[id]
                    && **old != pps
                    && self.cur.is_some()
                {
                    self.finish_picture()?;
                }
                self.pps[id] = Some(Arc::new(pps));
                self.dequant_cache = None;
                Ok(())
            }
            6 => {
                self.parse_sei(&unescape_rbsp(&nal[1..]));
                Ok(())
            }
            9..=11 => {
                if self.cur.is_some() {
                    self.finish_picture()?;
                }
                Ok(())
            }
            2 => {
                self.partitions = Some(PendingPartitions {
                    nal: hdr,
                    a: unescape_rbsp(nal),
                    bc: [None, None],
                });
                Ok(())
            }
            3 | 4 => {
                // A partition B or C without its partition A (which was
                // lost, or was a redundant slice's): nothing to attach to.
                self.warnings.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// SEI messages: only `user_data_unregistered` from x264 matters (its
    /// build number selects a decoding quirk); everything else is skipped.
    fn parse_sei(&mut self, rbsp: &[u8]) {
        const X264_UUID: [u8; 16] = [
            0xdc, 0x45, 0xe9, 0xbd, 0xe6, 0xd9, 0x48, 0xb7, 0x96, 0x2c, 0xd8, 0x20, 0xd9, 0x23,
            0xee, 0xef,
        ];
        let mut i = 0usize;
        while i < rbsp.len() && rbsp[i] != 0x80 {
            let mut ptype = 0usize;
            while i < rbsp.len() && rbsp[i] == 0xff {
                ptype += 255;
                i += 1;
            }
            if i >= rbsp.len() {
                return;
            }
            ptype += rbsp[i] as usize;
            i += 1;
            let mut size = 0usize;
            while i < rbsp.len() && rbsp[i] == 0xff {
                size += 255;
                i += 1;
            }
            if i >= rbsp.len() {
                return;
            }
            size += rbsp[i] as usize;
            i += 1;
            let end = (i + size).min(rbsp.len());
            let payload = &rbsp[i..end];
            if ptype == 5 && payload.len() > 16 && payload[..16] == X264_UUID {
                // "x264 - core NNN ..."
                let text = &payload[16..];
                if let Some(rest) = text.strip_prefix(b"x264 - core ") {
                    let digits: Vec<u8> = rest
                        .iter()
                        .copied()
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    if let Ok(n) = std::str::from_utf8(&digits).unwrap_or("").parse::<u32>() {
                        self.x264_build = Some(n);
                    }
                }
            }
            i = end;
        }
    }

    /// Decode the partitioned slice collected so far.
    fn decode_partitioned(&mut self) -> Result<()> {
        let Some(p) = self.partitions.take() else {
            return Ok(());
        };
        self.decode_slice(p.nal, &[], p.a, Some(p.bc))
    }

    /// End of stream: finish the open picture and drain the reorder buffer.
    pub fn flush(&mut self) -> Result<()> {
        self.decode_partitioned()?;
        if self.cur.is_some() {
            self.finish_picture()?;
        }
        if let Some(of) = self.open_field.take() {
            self.close_unpaired(&of);
        }
        self.dpb.flush_output();
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            if let Some(p) = &self.pool {
                p.wait_idle();
            }
            g.finish()?;
        }
        #[cfg(feature = "gpu")]
        if let Some(f) = &self.fixed {
            if let Some(p) = &self.pool {
                p.wait_idle();
            }
            f.check()?;
        }
        Ok(())
    }

    /// A first field never got its second: give the frame a second field
    /// (a copy of the first) once the first is decoded, and let it be output.
    fn close_unpaired(&mut self, of: &OpenField<S>) {
        self.warnings.fetch_add(1, Ordering::Relaxed);
        let frame = of.frame.clone();
        let present = of.parity as usize;
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            let done = frame.clone();
            let ticket = g.ticket(move || done.finish(1 - present as u8));
            let show = shown_as(&frame, frame.crop.unwrap_or(self.dpb.crop));
            if let (Some(slot), Some(show)) = (&frame.slot, show) {
                ticket.double_field(slot, present as u8, show);
            }
            self.dpb.close_unpaired(&of.frame);
            return;
        }
        let fill = move || {
            frame.progress[present].wait_complete();
            // SAFETY: the decoded field is complete; nobody writes the frame.
            let f: &mut Frame<S> = unsafe { frame.get_mut() };
            f.double_field(present);
            frame.finish(1 - present as u8);
        };
        match &self.pool {
            Some(pool) => pool.spawn(Box::new(fill)),
            None => fill(),
        }
        self.dpb.close_unpaired(&of.frame);
    }

    /// The next decoded picture in output order, if one is ready (waits for
    /// it to finish decoding).
    pub fn next_picture(&mut self) -> Option<Picture> {
        if let Some(p) = self.output.pop_front() {
            return Some(p);
        }
        let p = self.dpb.output.pop_front()?;
        self.emit(p)
    }

    /// The next picture in output order if it has finished decoding.
    pub fn try_next_picture(&mut self) -> Option<Picture> {
        if let Some(p) = self.output.pop_front() {
            return Some(p);
        }
        let ready = |p: &PendingOutput<S>| {
            #[cfg(feature = "gpu")]
            if let (Some(g), Some(slot)) = (&self.gpu, &p.frame.slot) {
                let many = self.dpb.output.len() > crate::gpu::BACKLOG;
                return p.frame.is_complete() && (many || g.arrived(slot));
            }
            p.frame.is_complete()
        };
        if self.dpb.output.front().is_some_and(ready) {
            let p = self.dpb.output.pop_front()?;
            return self.emit(p);
        }
        None
    }

    fn check_supported(sps: &Sps) -> Result<()> {
        if sps.bit_depth_luma > 14 || sps.bit_depth_chroma > 14 {
            return Err(Error::unsupported(format!(
                "H.264 bit depth {} / {}",
                sps.bit_depth_luma, sps.bit_depth_chroma
            )));
        }
        Ok(())
    }

    /// Whether `hdr` starts a new picture relative to the open one (7.4.1.2.4).
    fn is_new_picture(cur: &Current<S>, hdr: &SliceHeader, sps: &Sps) -> bool {
        let a = &cur.hdr;
        if hdr.first_mb_in_slice == 0 && !(a.frame_num == hdr.frame_num && a.pps_id == hdr.pps_id) {
            return true;
        }
        if a.frame_num != hdr.frame_num
            || a.pps_id != hdr.pps_id
            || a.field_pic != hdr.field_pic
            || a.bottom_field != hdr.bottom_field
        {
            return true;
        }
        if (a.nal_ref_idc == 0) != (hdr.nal_ref_idc == 0) {
            return true;
        }
        if sps.poc_type == 0
            && (a.poc_lsb != hdr.poc_lsb || a.delta_poc_bottom != hdr.delta_poc_bottom)
        {
            return true;
        }
        if sps.poc_type == 1 && a.delta_poc != hdr.delta_poc {
            return true;
        }
        if a.is_idr() != hdr.is_idr() {
            return true;
        }
        if a.is_idr() && hdr.is_idr() && a.idr_pic_id != hdr.idr_pic_id {
            return true;
        }
        hdr.first_mb_in_slice == 0 && cur.planes_started & (1 << hdr.colour_plane_id) != 0
    }

    fn grey_frame(
        &mut self,
        mbw: usize,
        mbh: usize,
        chroma: ChromaFormat,
        (bit_depth, bit_depth_chroma): (u32, u32),
        separate: bool,
    ) -> Arc<SharedFrame<S>> {
        // SAFETY: complete frames are read-only.
        let ok = self.grey.as_ref().is_some_and(|g| {
            let f = unsafe { g.get() };
            f.mb_width == mbw
                && f.mb_height == mbh
                && f.chroma == chroma
                && f.bit_depth == bit_depth
                && f.chroma_bit_depth() == bit_depth_chroma
                && f.colour_planes.is_some() == separate
        });
        if !ok {
            let mut g = Frame::new(mbw, mbh, chroma, bit_depth, separate);
            g.bit_depth_chroma = Some(bit_depth_chroma);
            let mid = S::from_i32(1 << (bit_depth - 1));
            let mid_c = S::from_i32(1 << (bit_depth_chroma - 1));
            g.y.data.fill(mid);
            g.cb.data.fill(mid_c);
            g.cr.data.fill(mid_c);
            g.mb_intra.fill(true);
            if let Some(planes) = &mut g.colour_planes {
                for f in planes.iter_mut() {
                    f.y.data.fill(mid);
                    f.mb_intra.fill(true);
                }
            }
            let id = self.next_id;
            self.next_id += 1;
            // (On a device a frame without a slot is grey.)
            self.grey = Some(Arc::new(SharedFrame::new(g, id, true)));
        }
        self.grey.clone().unwrap()
    }

    /// Decode one slice: an ordinary one (`bc` None), or partition A with
    /// whatever partitions B and C arrived (`bc`).
    fn decode_slice(
        &mut self,
        nal: H264NalHeader,
        #[cfg_attr(not(feature = "gpu"), allow(unused_variables))] coded: &[u8],
        rbsp: Vec<u8>,
        bc: Option<[Option<Vec<u8>>; 2]>,
    ) -> Result<()> {
        let sps_tab = &self.sps;
        let pps_tab = &self.pps;
        let (mut hdr, pps, sps) = SliceHeader::parse(
            &rbsp,
            nal,
            &|id| {
                pps_tab
                    .get(id as usize)
                    .cloned()
                    .flatten()
                    .map(|p| (*p).clone())
            },
            &|id| sps_tab.get(id as usize).cloned().flatten(),
        )?;
        if hdr.redundant_pic_cnt > 0 {
            return Ok(());
        }
        // Partition A: slice_id after the header, then its slice data;
        // B and C: their own slice_id, colour_plane_id and
        // redundant_pic_cnt, then theirs (7.3.2.9).
        let partitions = match bc {
            None => None,
            Some(bc) => {
                if pps.cabac {
                    return Err(Error::bitstream(
                        "slice data partitioning with CABAC (entropy_coding_mode_flag 1)",
                    ));
                }
                let mut r = BitReader::new(&rbsp);
                r.skip(hdr.data_bit_offset as u32);
                let slice_id = r.ue();
                hdr.data_bit_offset = r.position();
                let mut out: [Option<(Vec<u8>, u64)>; 2] = [None, None];
                for (o, part) in out.iter_mut().zip(bc) {
                    let Some(part) = part else { continue };
                    let mut r = BitReader::new(&part);
                    r.bits(8); // the NAL header
                    let id = r.ue();
                    let plane = if sps.separate_colour_plane {
                        r.bits(2)
                    } else {
                        0
                    };
                    if pps.redundant_pic_cnt_present {
                        r.ue();
                    }
                    if id != slice_id || plane != hdr.colour_plane_id || r.overrun() {
                        // Not this slice's: its partition A was lost.
                        self.warnings.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let at = r.position();
                    *o = Some((part, at));
                }
                Some(Box::new(out))
            }
        };
        // SP / SI slices (8.6) exist in one profile, Extended (A.2.3), and
        // are decoded as it codes them: CAVLC (entropy_coding_mode_flag 0),
        // 4:2:0 and 8-bit (its SPS carries no chroma_format_idc or depth),
        // the 4x4 transform (its PPS no transform_8x8_mode_flag). Every
        // other profile allows only I, P and B slices (A.2.1, A.2.2, A.2.4
        // to A.2.11), so an SP / SI slice outside that shape conforms to
        // no profile at all: there is no decoding of it to check against,
        // and it is refused by name rather than decoded on trust.
        if matches!(hdr.slice_type, SliceType::Sp | SliceType::Si) {
            const NO_PROFILE: &str =
                "(no profile allows it: SP / SI are Extended-profile only, A.2.3)";
            if pps.cabac {
                return Err(Error::unsupported(format!(
                    "H.264 SP/SI slices with CABAC {NO_PROFILE}"
                )));
            }
            if sps.chroma_format_idc > 1 || sps.bit_depth_luma != 8 || sps.chroma_bit_depth() != 8 {
                return Err(Error::unsupported(format!(
                    "H.264 SP/SI slices at chroma_format_idc {} / {}-bit {NO_PROFILE}",
                    sps.chroma_format_idc, sps.bit_depth_luma
                )));
            }
            if pps.transform_8x8_mode {
                return Err(Error::unsupported(format!(
                    "H.264 SP/SI slices with the 8x8 transform {NO_PROFILE}"
                )));
            }
        }
        Self::check_supported(&sps)?;
        let pps: Arc<Pps> = self.pps[pps.id as usize]
            .clone()
            .expect("parsed from the table");

        // Picture boundary.
        let new_pic = match &self.cur {
            None => true,
            Some(cur) => Self::is_new_picture(cur, &hdr, &sps),
        };
        if new_pic {
            if self.cur.is_some() {
                self.finish_picture()?;
            }
            self.start_picture(&hdr, &sps)?;
        }
        if self.cur.as_ref().is_some_and(|c| c.sps != sps) {
            return Err(Error::bitstream(
                "slices of one picture reference different SPSs",
            ));
        }

        #[cfg(feature = "gpu")]
        if let Some(cur) = &mut self.cur
            && let Some(card) = &mut cur.fixed
        {
            cur.had_mmco5 |= hdr.marking.ops.contains(&Mmco::UnmarkAll);
            if hdr.first_mb_in_slice == 0 {
                cur.planes_started |= 1;
            }
            card.intra &= hdr.slice_type.is_intra();
            card.slices.push(coded);
            return Ok(());
        }

        // Dequantisation tables for this PPS/SPS pair.
        let cache_ok =
            matches!(&self.dequant_cache, Some((s, p, _)) if *s == sps.id && *p == pps.id);
        if !cache_ok {
            let lists: ScalingLists = pps
                .scaling_lists
                .clone()
                .or_else(|| sps.scaling_lists.clone())
                .unwrap_or_else(ScalingLists::flat);
            let mut dq = Dequant::new(&lists);
            dq.bit_depth_chroma = Some(sps.chroma_bit_depth());
            self.dequant_cache = Some((sps.id, pps.id, Arc::new(dq)));
        }
        let dequant = self.dequant_cache.as_ref().unwrap().2.clone();

        // Reference lists, resolved to pictures.
        let (cur_poc, cur_parity) = {
            let c = self.cur.as_ref().unwrap();
            (c.poc, c.parity)
        };
        let mut refs: [Vec<RefEntry<S>>; 2] = [Vec::new(), Vec::new()];
        let mut col: Option<RefEntry<S>> = None;
        if !hdr.slice_type.is_intra() {
            let rl = build_ref_lists(&mut self.dpb, &sps, &hdr, cur_poc, cur_parity)?;
            let mbw = sps.pic_width_in_mbs as usize;
            let mbh = sps.frame_height_in_mbs() as usize;
            let grey = self.grey_frame(
                mbw,
                mbh,
                sps.frame_chroma(),
                (sps.bit_depth_luma, sps.chroma_bit_depth()),
                sps.separate_colour_plane,
            );
            let entry = |dpb: &Dpb<S>, e: (usize, u8)| -> Option<RefEntry<S>> {
                let (i, par) = e;
                if i == usize::MAX || i >= dpb.pics.len() {
                    return None;
                }
                let p = &dpb.pics[i];
                Some(RefEntry {
                    frame: p.frame.clone(),
                    poc: p.poc_of(par),
                    long_term: p.mark_of(par) == RefMark::Long,
                    parity: par,
                })
            };
            for l in 0..2 {
                for &e in &rl.lists[l] {
                    if let Some(r) = entry(&self.dpb, e) {
                        refs[l].push(r);
                    } else {
                        self.warnings.fetch_add(1, Ordering::Relaxed);
                        refs[l].push(RefEntry {
                            frame: grey.clone(),
                            poc: i32::MIN / 2,
                            long_term: false,
                            parity: cur_parity,
                        });
                    }
                }
            }
            if hdr.slice_type.is_b()
                && let Some(&e) = rl.lists[1].first()
            {
                col = entry(&self.dpb, e);
            }
        }

        let fmo = self.slice_group_map(&pps, &sps, &hdr)?;
        let cur = self.cur.as_mut().unwrap();
        if hdr.marking.ops.contains(&Mmco::UnmarkAll) {
            cur.had_mmco5 = true;
        }
        if hdr.first_mb_in_slice == 0 {
            cur.planes_started |= 1 << hdr.colour_plane_id;
        }
        let x264_old_444 = self.x264_build.is_some_and(|b| b < 151);
        let job = SliceJob {
            hdr,
            rbsp,
            pps,
            dequant,
            x264_old_444,
            refs,
            col,
            fmo,
            partitions,
        };
        if let Some(tx) = &cur.tx {
            let _ = tx.send(job);
        } else if let Some(pd) = cur.inline.as_mut()
            && let Err(e) = pd.decode_slice(job)
        {
            pd.frame.set_error();
            self.warnings.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
        Ok(())
    }

    #[cfg_attr(
        not(feature = "gpu"),
        allow(clippy::unnecessary_wraps, reason = "only a device can fail here")
    )]
    fn start_picture(&mut self, hdr: &SliceHeader, sps: &Sps) -> Result<()> {
        let mbw = sps.pic_width_in_mbs as usize;
        let mbh = sps.frame_height_in_mbs() as usize;
        let field_pic = hdr.field_pic;
        let parity = if field_pic {
            u8::from(hdr.bottom_field)
        } else {
            PARITY_FRAME
        };
        // A field: the second of a complementary pair when the previous
        // picture was a first field of the opposite parity with the same
        // frame_num (3.35 / 7.4.1.2.4); else any open first field stays
        // unpaired.
        let mut second: Option<OpenField<S>> = None;
        if let Some(of) = self.open_field.take() {
            if field_pic && of.parity != parity && of.frame_num == hdr.frame_num && !hdr.is_idr() {
                second = Some(of);
            } else {
                self.close_unpaired(&of);
            }
        }
        let size_changed = !self.dpb.pics.is_empty() && self.dpb_dims != (mbw, mbh);
        self.dpb_dims = (mbw, mbh);
        if hdr.is_idr() || size_changed {
            self.dpb.configure(sps);
            if size_changed {
                self.dpb.flush_output();
                self.dpb.clear();
                self.grey = None;
            }
        }
        if self.dpb.pics.is_empty() {
            self.dpb.configure(sps);
        }
        self.dpb.crop = sps.crop;

        // frame_num gap (8.2.5.2) — not between the fields of a pair.
        if !hdr.is_idr() && second.is_none() {
            let prev = self.poc_state.prev_ref_frame_num;
            let max = sps.max_frame_num();
            if hdr.frame_num != prev && hdr.frame_num != (prev + 1) % max {
                let grey = self.grey_frame(
                    mbw,
                    mbh,
                    sps.frame_chroma(),
                    (sps.bit_depth_luma, sps.chroma_bit_depth()),
                    sps.separate_colour_plane,
                );
                if !sps.gaps_in_frame_num_allowed {
                    self.warnings.fetch_add(1, Ordering::Relaxed);
                }
                self.dpb.fill_frame_num_gap(
                    sps,
                    prev,
                    hdr.frame_num,
                    &grey,
                    &mut self.decode_index,
                );
            }
        }

        // POC.
        let (top, bottom) = compute_poc(sps, hdr, &mut self.poc_state);
        let poc = match parity {
            0 => top,
            1 => bottom,
            _ => top.min(bottom),
        };

        // The frame buffer: the first field's for a second field, else a
        // fresh one. The buffers are attached here, before the picture can
        // be seen by anyone (a later picture reads a reference's geometry —
        // the colocated size check — before it waits on its rows).
        let (shared, decode_index) = if let Some(of) = &second {
            // SAFETY: only this thread touches these fields; the first
            // field's worker never reads them.
            let f: &mut Frame<S> = unsafe { of.frame.get_mut() };
            f.field_poc[parity as usize] = poc;
            #[cfg(feature = "gpu")]
            if self.gpu.is_some() {
                f.tell_planes();
            }
            (of.frame.clone(), of.decode_index)
        } else {
            let id = self.next_id;
            self.next_id += 1;
            let mut f = self.frames.take(
                mbw,
                mbh,
                sps.frame_chroma(),
                sps.bit_depth_luma,
                sps.separate_colour_plane,
            );
            f.poc = poc;
            f.bit_depth_chroma = Some(sps.chroma_bit_depth());
            f.field_borders = !sps.frame_mbs_only;
            f.field_coded = field_pic;
            f.mbaff = hdr.mbaff(sps);
            if field_pic {
                f.field_poc[parity as usize] = poc;
            } else {
                f.field_poc = [top, bottom];
            }
            #[cfg(feature = "gpu")]
            if self.gpu.is_some() {
                f.tell_planes();
            }
            (
                Arc::new({
                    let mut sf = SharedFrame::with_pool(f, id, self.frames.clone());
                    // Output crops with this SPS's window, whichever SPS
                    // is active by then.
                    sf.crop = Some(sps.crop);
                    #[cfg(feature = "gpu")]
                    {
                        sf.slot = self.gpu.as_ref().map(|g| g.slot());
                    }
                    sf
                }),
                self.decode_index,
            )
        };
        // A field decodes into a half-height working frame of its own.
        let field = if field_pic {
            let mut f = self.frames.take(
                mbw,
                mbh / 2,
                sps.frame_chroma(),
                sps.bit_depth_luma,
                sps.separate_colour_plane,
            );
            f.field_coded = true;
            f.poc = poc;
            f.bit_depth_chroma = Some(sps.chroma_bit_depth());
            #[cfg(feature = "gpu")]
            if self.gpu.is_some() {
                f.tell_planes();
            }
            Some(f)
        } else {
            None
        };
        #[cfg(feature = "gpu")]
        let gpu = match (&self.gpu, &shared.slot) {
            (Some(g), Some(slot)) => {
                let done = shared.clone();
                let ticket = g.ticket(move || done.finish(parity));
                let (chroma, separate) = (sps.frame_chroma(), sps.separate_colour_plane);
                let geo = gpu::Geometry::new(mbw, mbh, chroma, separate)
                    .ok_or_else(|| Error::unsupported("H.264 picture size on a device"))?;
                let mut commands = g.recorder();
                // SAFETY: only the shape is read, which is set.
                commands.start(geo, slot.index(), parity, unsafe { shared.get() });
                let last = !field_pic || second.is_some();
                let crop = shared.crop.unwrap_or(self.dpb.crop);
                Some(OnDevice {
                    commands,
                    ticket,
                    show: last.then(|| shown_as(&shared, crop)).flatten(),
                })
            }
            _ => None,
        };
        #[cfg(feature = "gpu")]
        if self.fixed.is_some() {
            let known = |p: &&DecodedPic<S>| p.is_ref() && !p.non_existing;
            let references = self.dpb.pics.iter().filter(known);
            let references = references.map(|p| fixed::H264Reference {
                id: p.frame.id,
                frame_num: if p.any_long() {
                    p.long_term_frame_idx
                } else {
                    p.frame_num
                },
                long_term: p.any_long(),
                poc: p.field_poc,
            });
            let card = ForCard {
                pps: self.pps[hdr.pps_id as usize]
                    .clone()
                    .ok_or_else(|| Error::bitstream("slice without its PPS"))?,
                intra: true,
                references: if hdr.is_idr() {
                    Vec::new()
                } else {
                    references.collect()
                },
                slices: fixed::Slices::default(),
            };
            self.cur = Some(Current {
                hdr: hdr.clone(),
                sps: sps.clone(),
                poc,
                had_mmco5: false,
                decode_index,
                frame: shared,
                parity,
                planes_started: 0,
                tx: None,
                inline: None,
                fixed: Some(card),
            });
            self.decode_index += 1;
            return Ok(());
        }
        let pic_mbh = if field_pic { mbh / 2 } else { mbh };
        let mbaff = hdr.mbaff(sps);
        let pd = PictureDecoder {
            frame: shared.clone(),
            parity,
            field,
            frames: self.frames.clone(),
            info: None,
            plane_infos: [None, None],
            separate_planes: sps.separate_colour_plane,
            infos: self.infos.clone(),
            sps: sps.clone(),
            poc,
            slices: Vec::new(),
            row_mbs: vec![0; if mbaff { pic_mbh / 2 } else { pic_mbh }],
            next_filter_row: 0,
            deblock: self.deblock,
            warnings: self.warnings.clone(),
            dsp: self.dsp,
            #[cfg(feature = "gpu")]
            gpu,
        };
        let (tx, inline) = match &self.pool {
            Some(pool) => {
                let (tx, rx): (Sender<SliceJob<S>>, Receiver<SliceJob<S>>) = channel();
                let mut pd = pd;
                pool.submit(Box::new(move || {
                    for job in rx {
                        if pd.decode_slice(job).is_err() {
                            pd.frame.set_error();
                            pd.warnings.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    pd.finish();
                }));
                (Some(tx), None)
            }
            None => (None, Some(pd)),
        };
        if std::env::var_os("H26X_TRACE_DPB").is_some() {
            eprintln!(
                "start pic decidx {decode_index} poc {poc} field_pic {field_pic} parity {parity} second {} mbaff {} ref {} type {:?}",
                second.is_some(),
                hdr.mbaff(sps),
                hdr.is_reference(),
                hdr.slice_type
            );
        }
        if field_pic && second.is_none() {
            self.open_field = Some(OpenField {
                frame: shared.clone(),
                parity,
                frame_num: hdr.frame_num,
                decode_index,
            });
        }
        self.cur = Some(Current {
            hdr: hdr.clone(),
            sps: sps.clone(),
            poc,
            had_mmco5: false,
            decode_index,
            frame: shared,
            parity,
            planes_started: 0,
            tx,
            inline,
            #[cfg(feature = "gpu")]
            fixed: None,
        });
        if second.is_none() {
            self.decode_index += 1;
        }
        Ok(())
    }

    fn finish_picture(&mut self) -> Result<()> {
        let Some(cur) = self.cur.take() else {
            return Ok(());
        };
        // End the worker's slice loop (or finish inline).
        drop(cur.tx);
        if let Some(pd) = cur.inline {
            pd.finish();
        }
        #[cfg(feature = "gpu")]
        if let Some(card) = &cur.fixed {
            self.give_card(&cur.frame, &cur.sps, &cur.hdr, card);
        }
        let sps = cur.sps;
        let hdr = cur.hdr;

        // POC / frame_num bookkeeping.
        let mut poc = cur.poc;
        let mut frame_num = hdr.frame_num;
        if cur.had_mmco5 {
            poc = 0;
            frame_num = 0;
        }
        // A picture with an MMCO 5 is treated as having had frame_num 0
        // afterwards (7.4.3), for the wrap check of the next FrameNumOffset.
        self.poc_state.prev_frame_num = frame_num;
        self.poc_state.prev_had_mmco5 = cur.had_mmco5;
        if hdr.is_reference() {
            self.poc_state.prev_ref_frame_num = frame_num;
            if cur.had_mmco5 {
                self.poc_state.prev_msb = 0;
                self.poc_state.prev_lsb = 0;
            }
        }
        if cur.had_mmco5 {
            self.poc_state.prev_frame_num_offset = 0;
        }

        let parity = cur.parity;
        let field_poc = match parity {
            0 => [poc, i32::MAX],
            1 => [i32::MAX, poc],
            _ => {
                // SAFETY: the frame's POCs were written before decoding started.
                let f = unsafe { cur.frame.get() };
                if cur.had_mmco5 {
                    [poc, poc]
                } else {
                    f.field_poc
                }
            }
        };
        let pic = DecodedPic {
            frame: cur.frame,
            poc,
            field_poc,
            fields: if parity == PARITY_FRAME {
                3
            } else {
                1 << parity
            },
            frame_num,
            frame_num_wrap: frame_num as i32,
            long_term_frame_idx: 0,
            mark: [RefMark::Unused; 2],
            needed_for_output: true,
            awaiting_field: false,
            non_existing: false,
            decode_index: cur.decode_index,
        };
        if cur.had_mmco5
            && let Some(of) = &mut self.open_field
        {
            of.frame_num = 0;
        }
        self.dpb.store(pic, &hdr, &sps, cur.had_mmco5, parity)?;
        Ok(())
    }
}

#[cfg(feature = "gpu")]
impl<S: Sample> H264DecoderImpl<S> {
    /// Gives a picture to the card's own decoder. Its samples are fetched by a
    /// worker.
    fn give_card(&self, frame: &Arc<SharedFrame<S>>, sps: &Sps, hdr: &SliceHeader, of: &ForCard) {
        let Some(fixed) = self.fixed.clone() else {
            return;
        };
        let scaling = of.pps.scaling_lists.as_ref();
        let decoding = fixed.card.h264(&fixed::H264Picture {
            id: frame.id,
            sps,
            pps: &of.pps,
            header: hdr,
            intra: of.intra,
            // SAFETY: written before the frame was shared.
            poc: unsafe { frame.get() }.field_poc,
            references: &of.references,
            scaling: scaling.or(sps.scaling_lists.as_ref()),
            slices: &of.slices,
        });
        let (frame, warnings) = (frame.clone(), self.warnings.clone());
        let fetch = move || {
            // SAFETY: nobody else writes it, or reads it before it is finished.
            let f: &mut Frame<S> = unsafe { frame.get_mut() };
            let shift = 16 - f.bit_depth;
            let damaged = fixed.finish(decoding, |s| {
                for (plane, from, turns) in [
                    (&mut f.y, s.luma, (0, 1)),
                    (&mut f.cb, s.chroma, (0, 2)),
                    (&mut f.cr, s.chroma, (1, 2)),
                ] {
                    let size = (plane.width, plane.height);
                    let (origin, across) = (plane.origin(), plane.stride);
                    let to = &mut plane.data;
                    fixed::copy_rows(from, s.stride, turns, to, size, shift, |y| {
                        origin + y * across
                    });
                }
            });
            if damaged == Some(true) {
                warnings.fetch_add(1, Ordering::Relaxed);
            }
            frame.finish(PARITY_FRAME);
        };
        match &self.pool {
            Some(pool) => pool.submit(Box::new(fetch)),
            None => fetch(),
        }
    }
}

impl<S: Sample> Drop for H264DecoderImpl<S> {
    fn drop(&mut self) {
        let _ = self.finish_picture();
        if let Some(p) = &self.pool {
            p.wait_idle();
        }
    }
}

// ----------------------------------------------------------------------
// The public decoder: picks the sample type from the SPS
// ----------------------------------------------------------------------

/// A native H.264 decoder.
///
/// Frame-threaded like [`crate::hevc::HevcDecoder`]: `push_nal` parses
/// headers and manages the DPB on the caller's thread and hands slices to
/// a worker per picture; [`H264Decoder::next_picture`] returns pictures in
/// output order, waiting for each to finish. 8-bit streams decode into
/// 8-bit planes, deeper ones into 16-bit planes; the implementation for the
/// sample type is created at the first SPS.
pub struct H264Decoder {
    threads: usize,
    inner: Option<Inner>,
    /// NAL units seen before the sample type was known (SEI, AUD...),
    /// replayed into the implementation once it exists.
    pending: Vec<Vec<u8>>,
    /// Output left over from an implementation replaced mid-stream.
    leftover: VecDeque<Picture>,
    warnings_before: u64,
    /// The device that makes the samples, if one does.
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<gpu::Driver>>,
    /// The card's own decoder that decodes the slices, if one does.
    #[cfg(feature = "gpu")]
    fixed: Option<Arc<fixed::Fixed>>,
}

enum Inner {
    U8(H264DecoderImpl<u8>),
    U16(H264DecoderImpl<u16>),
}

macro_rules! with_inner {
    ($self:expr, $d:ident => $body:expr) => {
        match $self {
            Inner::U8($d) => $body,
            Inner::U16($d) => $body,
        }
    };
}

impl Default for H264Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Decoder {
    /// A decoder with one worker per hardware thread (capped), or as
    /// `H26X_THREADS` says.
    pub fn new() -> Self {
        let n = std::env::var("H26X_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(default_threads);
        Self::with_threads(n)
    }

    /// A decoder with `threads` workers; 0 or 1 decodes on the caller's thread.
    #[must_use]
    pub fn with_threads(threads: usize) -> Self {
        H264Decoder {
            threads,
            inner: None,
            pending: Vec::new(),
            leftover: VecDeque::new(),
            warnings_before: 0,
            #[cfg(feature = "gpu")]
            gpu: None,
            #[cfg(feature = "gpu")]
            fixed: None,
        }
    }

    /// A decoder with `threads` workers for the syntax, whose samples
    /// `device` makes: the same pictures as [`Self::with_threads`]'s, from
    /// the same calls.
    ///
    /// A device that fails gives [`Error::Device`] from the next
    /// [`Self::push_nal`] or [`Self::flush`], and no more pictures. A
    /// failure after the flush, while the last pictures are copied out,
    /// ends them early; another [`Self::flush`] tells.
    #[cfg(feature = "gpu")]
    #[must_use]
    pub fn with_device(threads: usize, device: Box<dyn crate::gpu::device::Device>) -> Self {
        let mut d = Self::with_threads(threads);
        d.gpu = Some(gpu::Driver::new(device));
        d
    }

    /// A decoder whose slices `card` decodes: the same pictures as
    /// [`Self::with_threads`]'s, from the same calls. A stream that the card
    /// refuses gives [`Error::Unsupported`] at its SPS. Failures are told as
    /// [`Self::with_device`]'s are.
    #[cfg(feature = "gpu")]
    #[must_use]
    pub fn with_fixed_function(card: Box<dyn fixed::FixedFunction>) -> Self {
        let mut d = Self::with_threads(fixed::AHEAD);
        d.fixed = Some(fixed::Fixed::new(card));
        d
    }

    /// Non-fatal problems seen so far (concealed references, dropped slices).
    #[must_use]
    pub fn warnings(&self) -> u64 {
        self.warnings_before
            + self
                .inner
                .as_ref()
                .map_or(0, |i| with_inner!(i, d => d.warnings()))
    }

    /// Feed a chunk of Annex-B bytes (whole NAL units).
    ///
    /// # Errors
    ///
    /// [`Error::Bitstream`] if a NAL unit is malformed or refers to a parameter set
    /// that has not come, [`Error::Unsupported`] if the stream uses what this
    /// decoder does not have.
    /// `Error::Device` once a device that makes the samples has failed.
    pub fn push_annexb(&mut self, data: &[u8]) -> Result<()> {
        for nal in annexb_nals(data) {
            self.push_nal(nal)?;
        }
        Ok(())
    }

    /// Feed one NAL unit (with its header byte, without start code).
    ///
    /// # Errors
    ///
    /// [`Error::Bitstream`] if a NAL unit is malformed or refers to a parameter set
    /// that has not come, [`Error::Unsupported`] if the stream uses what this
    /// decoder does not have.
    /// `Error::Device` once a device that makes the samples has failed.
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        let Some(hdr) = H264NalHeader::parse(nal) else {
            return Ok(());
        };
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            g.check()?;
        }
        #[cfg(feature = "gpu")]
        if let Some(f) = &self.fixed {
            f.check()?;
        }
        if hdr.unit_type == 7 {
            let rbsp = unescape_rbsp(&nal[1..]);
            let sps = Sps::parse(&rbsp)?;
            #[cfg(feature = "gpu")]
            if let Some(f) = &self.fixed
                && let Some(why) = f.card.refuses_h264(&sps)
            {
                return Err(Error::unsupported(why));
            }
            let want_u8 = sps.bit_depth_luma == 8 && sps.chroma_bit_depth() == 8;
            let matches = match &self.inner {
                None => false,
                Some(Inner::U8(_)) => want_u8,
                Some(Inner::U16(_)) => !want_u8,
            };
            if !matches {
                // Drain what the previous implementation still owes, then
                // switch. (Only the very first SPS normally gets here.)
                if let Some(mut old) = self.inner.take() {
                    let _ = with_inner!(&mut old, d => d.flush());
                    while let Some(p) = with_inner!(&mut old, d => d.next_picture()) {
                        self.leftover.push_back(p);
                    }
                    self.warnings_before += with_inner!(&old, d => d.warnings());
                }
                let mut inner = if want_u8 {
                    Inner::U8(H264DecoderImpl::with_threads(self.threads))
                } else {
                    Inner::U16(H264DecoderImpl::with_threads(self.threads))
                };
                #[cfg(feature = "gpu")]
                with_inner!(&mut inner, d => {
                    d.gpu.clone_from(&self.gpu);
                    d.fixed.clone_from(&self.fixed);
                });
                for p in std::mem::take(&mut self.pending) {
                    let _ = with_inner!(&mut inner, d => d.push_nal(&p));
                }
                self.inner = Some(inner);
            }
        }
        if let Some(inner) = &mut self.inner {
            with_inner!(inner, d => d.push_nal(nal))
        } else {
            // Anything before the first SPS: keep it for the
            // implementation; slices without an SPS are an error.
            if hdr.unit_type == 1 || hdr.unit_type == 5 {
                return Err(Error::bitstream("slice before any SPS"));
            }
            self.pending.push(nal.to_vec());
            Ok(())
        }
    }

    /// End of stream: finish the current picture and drain the DPB.
    ///
    /// # Errors
    ///
    /// [`Error::Bitstream`] or [`Error::Unsupported`] if the picture that was still
    /// open cannot be finished.
    /// `Error::Device` once a device that makes the samples has failed.
    pub fn flush(&mut self) -> Result<()> {
        match &mut self.inner {
            Some(inner) => with_inner!(inner, d => d.flush()),
            None => Ok(()),
        }
    }

    /// The next picture in output order, if any (waits for it to finish).
    pub fn next_picture(&mut self) -> Option<Picture> {
        if let Some(p) = self.leftover.pop_front() {
            return Some(p);
        }
        match &mut self.inner {
            Some(inner) => with_inner!(inner, d => d.next_picture()),
            None => None,
        }
    }

    /// The next picture in output order if it is already finished.
    pub fn try_next_picture(&mut self) -> Option<Picture> {
        if let Some(p) = self.leftover.pop_front() {
            return Some(p);
        }
        match &mut self.inner {
            Some(inner) => with_inner!(inner, d => d.try_next_picture()),
            None => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x264_build_from_user_data_sei() {
        let mut d = H264DecoderImpl::<u8>::with_threads(1);
        let text = b"x264 - core 148 r2708 86b7198 - H.264/MPEG-4 AVC codec - Copyleft 2003-2016";
        let mut payload = vec![
            0xdc, 0x45, 0xe9, 0xbd, 0xe6, 0xd9, 0x48, 0xb7, 0x96, 0x2c, 0xd8, 0x20, 0xd9, 0x23,
            0xee, 0xef,
        ];
        payload.extend_from_slice(text);
        // A leading unrelated message (type 1, one byte), then ours (type 5).
        let mut sei = vec![1u8, 1, 0x00, 5];
        let mut size = payload.len();
        while size >= 255 {
            sei.push(255);
            size -= 255;
        }
        sei.push(size as u8);
        sei.extend_from_slice(&payload);
        sei.push(0x80);
        d.parse_sei(&sei);
        assert_eq!(d.x264_build, Some(148));
    }

    /// Every picture is cropped on output with the conformance window of
    /// the SPS it was decoded with. An HLS rendition switch to a new SPS
    /// whose coded size is the same but whose crop differs (320x186 then
    /// 320x180, both 12 macroblock rows) once cropped the pictures still
    /// waiting for output with the new window.
    #[test]
    fn buffered_pictures_keep_their_own_crop_across_an_sps_switch() {
        use crate::encode::Config;
        use crate::encode::h264::H264Encoder;
        let encode = |w: u32, h: u32, frames: usize| -> Vec<u8> {
            let mut e = H264Encoder::new(Config {
                width: w,
                height: h,
                gop: 16,
                ..Config::default()
            })
            .unwrap();
            let n = e.frame_bytes();
            let mut out = Vec::new();
            for i in 0..frames {
                let pic: Vec<u8> = (0..n).map(|k| ((k * 7 + i * 13) % 251) as u8).collect();
                for a in e.push(&pic).unwrap() {
                    out.extend_from_slice(&a.data);
                }
            }
            for a in e.flush().unwrap() {
                out.extend_from_slice(&a.data);
            }
            out
        };
        let (first, second) = (encode(48, 30, 3), encode(48, 26, 3));
        let mut stream = first.clone();
        stream.extend_from_slice(&second);
        let mut d = H264Decoder::with_threads(1);
        d.push_annexb(&first).unwrap();
        // The first rendition's pictures must still be waiting when the
        // second's SPS arrives, or this tests nothing.
        let waiting = std::iter::from_fn(|| d.try_next_picture()).count();
        assert!(
            waiting < 3,
            "{waiting} of 3 pictures already out before the switch"
        );
        let mut d = H264Decoder::with_threads(1);
        d.push_annexb(&stream).unwrap();
        d.flush().unwrap();
        let sizes: Vec<(u32, u32)> = std::iter::from_fn(|| d.next_picture())
            .map(|p| (p.width, p.height))
            .collect();
        assert_eq!(
            sizes,
            [(48, 30), (48, 30), (48, 30), (48, 26), (48, 26), (48, 26)]
        );
    }
}
