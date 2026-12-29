//! Rate-distortion macroblock analysis for progressive H.264 pictures.
//!
//! The decisions the picture walks of [`super::h264_pic`] make for a
//! progressive frame picture, in two stages, the way a production encoder
//! has to make them to be both good and affordable:
//!
//! 1. **Estimate.** Motion is searched on the half-sample planes of
//!    [`super::h264_hpel`] at SATD plus `lambda_satd` times the vectors'
//!    estimated rate; partitions, B directions and intra modes are ranked
//!    on the same footing, with the syntax they add priced in estimated
//!    bits.
//! 2. **Decide.** The few candidates that survive — skip, the best inter
//!    shapes at both transform sizes, the best intra type — are coded for
//!    real, reconstructed, and compared on `SSD + lambda_ssd * R`, where
//!    `R` is what the picture's own entropy writer reports the macroblock
//!    would cost *in its current state* (the walk's `emit` in trial mode:
//!    a counting CABAC encoder over a copy of the live contexts, or a
//!    counting CAVLC writer). No table of what syntax "usually" costs is
//!    involved in the final choice.
//!
//! Everything a decision produces is the same data the older decision
//! functions produced ([`InterDecision`], [`BDecision`], [`MbDecision`]),
//! committed and serialised by the same walks and writers, so the
//! bitstream machinery — and the SELF / CROSS gates over it — is shared.

use crate::encode::h264_hpel::{MeCfg, MeRef, MvCostTable, Search, avg_into, search_bounds};
use crate::encode::h264_intra::{
    IntraCtx, MbAvail, MbDecision, MbKind, as_syntax, avail_4x4, avail_8x8, code_block_4x4,
    code_block_8x8, code_chroma, code_i4x4_plane_fixed, code_i8x8_plane_fixed, code_i16x16,
    code_macroblock_modes8, gather, predicted_mode, quad_rasters, reconstruct_4x4, reconstruct_8x8,
};
use crate::encode::h264_me::{
    BDecision, BMbKind, BRefs, InterDecision, InterMbKind, MbMotionState, PRef,
    code_inter_mb_residual, code_inter_mb_residual_parts, inter_residual_is_empty,
    predict_inter_rect, rect_satd_under, spatial_direct,
};
use crate::encode::h264_pic::{BMb, Colocated, PMb};
use crate::encode::h264_syntax::Recon;
use crate::encode::h264_trellis::Trellis;
use crate::h264::cavlc::mb_partitions;
use crate::h264::frame::Mv;
use crate::h264::inter::Weighting;
use crate::h264::intra::{
    Edge4, Edge8, mode_nxn_available, pred_4x4, pred_8x8, predict_16x16, predict_chroma,
};
use crate::h264::mb::{PRED_BI, PRED_L0, PRED_L1, SubMbShape};
use crate::sample::Sample;

/// How much analysis a macroblock gets — one per preset tier.
#[derive(Clone, Copy, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "tools of the search, switched one by one"
)]
pub(crate) struct AnalysisCfg {
    /// The motion search.
    pub(crate) me: MeCfg,
    /// The search for partitions smaller than 16x16 (range and rounds).
    pub(crate) me_sub: MeCfg,
    /// Try `P_Skip` / `B_Skip` before any search, and take it when the
    /// skip prediction leaves no residual.
    pub(crate) early_skip: bool,
    /// ... and when its luma squared error is under this many squared
    /// quantiser steps per sample: a prediction that quantises to nothing
    /// can still be one a searched vector beats by far.
    pub(crate) skip_ssd: f32,
    /// ... and, past that test, skip without quantising when the luma
    /// squared error is under this many squared quantiser steps per sample
    /// and the chroma's under half of that (0: never). The residual a
    /// prediction this close leaves is a few levels of one, which the
    /// decision on the estimates would rarely keep.
    pub(crate) skip_loose: f32,
    /// `Intra_4x4` is analysed in P and B pictures (I pictures always
    /// analyse it).
    pub(crate) i4x4: bool,
    /// How far the best intra estimate may trail the best inter one and
    /// still be coded for the rate-distortion comparison.
    pub(crate) intra_ratio: f32,
    /// The same in B pictures, where intra rarely wins.
    pub(crate) b_intra_ratio: f32,
    /// Second-best inter shapes within this ratio of the best estimate are
    /// also coded for the comparison.
    pub(crate) rd_ratio: f32,
    /// At most this many inter shapes are coded for the comparison.
    pub(crate) rd_max: usize,
    /// Re-quantise the chosen macroblock by the trellis (CABAC streams).
    pub(crate) trellis: bool,
    /// Quantise every candidate the comparison codes by the trellis too,
    /// so the decision sees the levels it would write (CABAC streams).
    pub(crate) trellis_rd: bool,
    /// The trellis runs in B pictures nothing references too. (On in
    /// every tier since the eighth round: veryfast's -1.2 % BD-rate for
    /// 2.3 % more instructions is past x264's slope where that tier sits.)
    pub(crate) trellis_nonref: bool,
    /// Decide by coding candidates and pricing them (`SSD + lambda * R`);
    /// false decides on the estimates alone and codes only the winner
    /// (I pictures are always decided by pricing).
    pub(crate) rd: bool,
    /// Without `rd`: a coded winner whose estimate is no better than skip's
    /// times this is priced against skip (0: never).
    pub(crate) skip_rd: f32,
    /// Active list-0 references of a P picture, at most.
    pub(crate) refs: usize,
    /// Active list-0 references of a B picture nothing references, at
    /// most (list 1 and reference B pictures keep one).
    pub(crate) b_refs: usize,
    /// A P partition below 16x16 searches every reference whose 16x16
    /// cost came within this factor of the best one's (1.0: the best
    /// 16x16 reference only).
    pub(crate) mixed_refs: f32,
    /// Rounds of joint quarter-sample refinement of a B pair.
    pub(crate) bi_refine: u8,
    /// ... each round each list's four nearest quarter samples rather than
    /// eight.
    pub(crate) bi_diamond: bool,
    /// A partition's pair is refined only when it starts within this
    /// factor of the partition's better single list (0: never).
    pub(crate) bi_part_ratio: f32,
    /// B partitions below 16x16 are searched only when mixing the 16x16
    /// candidates per 8x8 quadrant, unsearched, comes within this factor
    /// of the best 16x16 or direct estimate (0: always searched).
    pub(crate) b_part_gate: f32,
    /// A P macroblock whose best 16x16 estimate is this factor of
    /// `Intra_16x16`'s estimate or more searches no partitions below 16x16
    /// (0: always does). Where intra leads, inter rarely wins at all: of
    /// `park_joy`'s P macroblocks (medium, QP 27) whose 16x16 estimate was
    /// 1.2x `Intra_16x16`'s or more, 11,500 went intra and 20 to a
    /// partition shape.
    pub(crate) part_lead: f32,
    /// ... and one whose best inter estimate is this factor of it or more
    /// codes no inter candidate for the comparison: intra or skip wins
    /// (0: never). From 1.2x up no inter candidate won in the measurement,
    /// and 3 of 1,940 between 1.1x and 1.2x.
    pub(crate) rd_lead: f32,
    /// ... and one whose best 16x16 estimate so far is this factor of it
    /// or more searches no further reference (0: every reference).
    pub(crate) ref_lead: f32,
    /// A B macroblock's 16x16 pair is refined only when it starts within
    /// this factor of the better single list's cost (0: always). A pair
    /// starting 1.1x behind never ended as the macroblock's 16x16 choice
    /// in the measurement (`park_joy`, `ducks_take_off`, foreman, mobile).
    pub(crate) bi_ratio: f32,
    /// A 16x16 search at a further reference (P: past the first; B: each
    /// list past its first) is refined to sub-samples only when its
    /// whole-sample cost (SAD plus rate, the reference's bits included)
    /// is within this factor of the best whole-sample cost an earlier
    /// reference of the list reached (0: always refined). One that is not
    /// is scored where its whole-sample search ended. Of `park_joy`'s
    /// (medium, QP 27) further references 1.5x or more behind, 4 of
    /// 17,500 P searches and 25 of 18,300 B ones would have won the
    /// list's 16x16 after refinement.
    pub(crate) refine_ratio: f32,
    /// I pictures quantise every candidate the comparison codes by the
    /// trellis, not only the winner (as `trellis_rd` does in P and B
    /// pictures): each block's mode is chosen against the reconstruction
    /// the blocks after it will predict from, where the plain quantiser's
    /// reconstruction was not the one the stream carries.
    pub(crate) i_trellis_rd: bool,
    /// I pictures: per `Intra_4x4` / `Intra_8x8` block, the modes whose
    /// estimate (SATD plus mode bits) is within this factor of the best
    /// are coded and compared on `SSD + lambda * R`, `R` the block's mode
    /// and residual bins priced from the macroblock's context states ...
    pub(crate) i_rd_ratio: f32,
    /// ... at most this many of them (1: the estimate decides).
    pub(crate) i_rd_modes: usize,
    /// I pictures: the best this many `Intra_16x16` modes by estimate are
    /// coded and priced, not only the best one.
    pub(crate) i_rd_i16: usize,
    /// I pictures: the best this many chroma modes by estimate are priced
    /// with the chosen luma (whole macroblock), not only the best one.
    pub(crate) i_rd_chroma: usize,
}

impl AnalysisCfg {
    /// The tier closest to x264's `medium`. Quantising every coded
    /// candidate by the trellis (-0.96 % BD-rate) and analysing intra up to
    /// 1.5x the best inter estimate (-0.45 %) cost 23 % more instructions,
    /// the B partition gate takes back 5 % of it. A second inter shape is
    /// coded only within 1.03x of the best estimate (was 1.1: +0.18 %
    /// BD-rate for 8 % fewer cycles) and B partitions are searched only
    /// within 0.98x (was 1.02: with the shape ratio, +0.41 % for 13 %).
    /// B pictures analyse intra only within 1.0x (+0.08 % for 2.4 % fewer
    /// instructions). Since the ninth round a P macroblock whose 16x16
    /// estimate is no better than `Intra_16x16`'s searches no partitions and
    /// no third reference past 1.2x, and one whose best inter estimate is
    /// 1.1x behind it codes no inter candidate (inter almost never wins
    /// there); a B pair is refined only from within 1.05x of the better
    /// list (together +0.10 % BD-rate for 13 % fewer cycles). Since the
    /// tenth round a further reference whose whole-sample cost is 1.5x the
    /// best one's so far is not refined to sub-samples (`refine_ratio`:
    /// +0.03 % for 2.3 % fewer cycles; slow, +0.17 % for 2.6 %, and
    /// veryfast, +0.04 % for 0.4 %, are left without it). Round 12B spent
    /// time where it buys BD-rate faster than x264's slope there (0.05 %
    /// per 1 %): four P references (was three), partitions searched up to
    /// 1.1x `Intra_16x16`'s estimate (was 1.0x) and partition pairs refined
    /// from within 1.1x, together -0.42 % for 5.6 % more cycles.
    pub(crate) const MEDIUM: AnalysisCfg = AnalysisCfg {
        me: MeCfg {
            range: 16,
            hpel_iters: 2,
            qpel_iters: 2,
            umh: false,
            qpel_diamond: false,
            dia: false,
        },
        me_sub: MeCfg {
            range: 4,
            hpel_iters: 1,
            qpel_iters: 1,
            umh: false,
            qpel_diamond: false,
            dia: false,
        },
        early_skip: true,
        skip_ssd: 0.02,
        skip_loose: 0.0,
        i4x4: true,
        intra_ratio: 1.5,
        rd_ratio: 1.03,
        rd_max: 2,
        trellis: true,
        trellis_rd: true,
        trellis_nonref: true,
        rd: true,
        refs: 4,
        b_refs: 2,
        mixed_refs: 1.25,
        bi_refine: 2,
        b_intra_ratio: 1.0,
        skip_rd: 0.0,
        bi_diamond: false,
        bi_part_ratio: 1.1,
        b_part_gate: 0.98,
        part_lead: 1.1,
        rd_lead: 1.1,
        ref_lead: 1.2,
        bi_ratio: 1.05,
        refine_ratio: 1.5,
        i_trellis_rd: true,
        i_rd_ratio: 1.5,
        i_rd_modes: 4,
        i_rd_i16: 2,
        i_rd_chroma: 2,
    };

    /// The fastest tier: a diamond search, one refinement round each, and
    /// P and B macroblocks decided on their estimates, only the winner
    /// coded (by the trellis in reference pictures), its transform size
    /// from the two Hadamard SATDs; skip is priced against the winner only
    /// where its estimate is no worse, and `Intra_4x4` is left to I pictures,
    /// which are decided by pricing. Against the tier that priced one
    /// shape, skip and intra in every macroblock: +1.9 % BD-rate against
    /// x264 veryfast for 24 % fewer instructions. (The estimate decision
    /// had measured +35 % when skip competed on its prediction's error,
    /// which the coded candidates' estimates do not include.) The eighth
    /// round placed the tier on x264's preset ladder, where it sat between
    /// x264's veryfast and faster in time, and every tool that bought more
    /// than x264's own slope there (0.2 % BD-rate per 1 % of time) went
    /// back in: two P references (-1.3 % for +3 % instructions), the
    /// trellis in B pictures nothing references (-1.2 % for +2.3 %) and
    /// intra analysed within 1.2x of the best inter estimate (-0.7 % for
    /// +1 %). A B pair is refined only from within 1.05x of the better
    /// list (ninth round: +0.01 % for 0.5 % fewer cycles). Round 12B:
    /// quarter samples on the square (-0.79 % for 2.4 % more cycles) and
    /// intra within 1.5x (-0.25 % for 0.8 %), both past x264's 0.2 % per
    /// 1 %, and a skip prediction this close to the source taken without
    /// quantising (`skip_loose`: +0.04 % for 1.2 % fewer).
    pub(crate) const VERYFAST: AnalysisCfg = AnalysisCfg {
        me: MeCfg {
            range: 16,
            hpel_iters: 1,
            qpel_iters: 1,
            umh: false,
            qpel_diamond: false,
            dia: true,
        },
        me_sub: MeCfg {
            range: 2,
            hpel_iters: 1,
            qpel_iters: 1,
            umh: false,
            qpel_diamond: true,
            dia: true,
        },
        early_skip: true,
        skip_ssd: 0.1,
        skip_loose: 0.02,
        i4x4: false,
        intra_ratio: 1.5,
        rd_ratio: 1.0,
        rd_max: 1,
        trellis: true,
        trellis_rd: false,
        trellis_nonref: true,
        rd: false,
        refs: 2,
        b_refs: 1,
        mixed_refs: 1.0,
        bi_refine: 1,
        b_intra_ratio: 1.0,
        skip_rd: 1.0,
        bi_diamond: true,
        bi_part_ratio: 0.0,
        b_part_gate: 0.0,
        part_lead: 0.0,
        rd_lead: 0.0,
        ref_lead: 0.0,
        bi_ratio: 1.05,
        refine_ratio: 0.0,
        i_trellis_rd: false,
        i_rd_ratio: 1.0,
        i_rd_modes: 1,
        i_rd_i16: 1,
        i_rd_chroma: 1,
    };

    /// The most thorough tier: more references, refinement and candidates
    /// priced. (The multi-hexagon search it had bought -0.27 % BD-rate for
    /// 17 % of its instructions; without it, and with intra analysed up to
    /// 2.0x the best inter estimate, it is +0.05 % for 12 % fewer. B
    /// pictures analyse intra within 1.25x: -0.02 % for 3.4 % fewer.)
    /// The ninth round: medium's intra-lead pruning at 1.1x / 1.2x and its
    /// pair gate, more inter shapes coded only within 1.1x of the best
    /// estimate (was 1.25x), partition pairs refined only from within
    /// 1.1x (was 1.2x) and one quarter-sample round for partitions (was
    /// two): +0.19 % BD-rate for 20 % fewer cycles.
    pub(crate) const SLOW: AnalysisCfg = AnalysisCfg {
        me: MeCfg {
            range: 24,
            hpel_iters: 2,
            qpel_iters: 2,
            umh: false,
            qpel_diamond: false,
            dia: false,
        },
        me_sub: MeCfg {
            range: 8,
            hpel_iters: 2,
            qpel_iters: 1,
            umh: false,
            qpel_diamond: false,
            dia: false,
        },
        early_skip: true,
        skip_ssd: 0.01,
        skip_loose: 0.0,
        i4x4: true,
        intra_ratio: 2.0,
        rd_ratio: 1.1,
        rd_max: 3,
        trellis: true,
        trellis_rd: true,
        trellis_nonref: true,
        rd: true,
        refs: 5,
        b_refs: 2,
        mixed_refs: 1.5,
        bi_refine: 2,
        b_intra_ratio: 1.25,
        skip_rd: 0.0,
        bi_diamond: false,
        bi_part_ratio: 1.1,
        b_part_gate: 1.02,
        part_lead: 1.1,
        rd_lead: 1.2,
        ref_lead: 0.0,
        bi_ratio: 1.05,
        refine_ratio: 0.0,
        i_trellis_rd: true,
        i_rd_ratio: 2.0,
        i_rd_modes: 9,
        i_rd_i16: 4,
        i_rd_chroma: 4,
    };

    /// The tier for a preset.
    pub(crate) fn of(p: crate::encode::Preset) -> AnalysisCfg {
        match p {
            crate::encode::Preset::Veryfast => Self::VERYFAST,
            crate::encode::Preset::Medium => Self::MEDIUM,
            crate::encode::Preset::Slow => Self::SLOW,
        }
    }
}

/// The squared-error multiplier at `qp`: `0.68 * 2^((qp - 12) / 3)` — the
/// customary `0.85` scaled by 0.8, which measured better against 1.0,
/// 0.65 and 1.25 on the parity corpus (+6.41 % against +7.19 / +6.80 /
/// +8.45 % BD-rate).
pub(crate) fn lambda_ssd(qp: i32) -> f32 {
    0.68 * ((qp - 12) as f32 / 3.0).exp2()
}

/// The scale on [`lambda_ssd`] a B macroblock's coded candidates are
/// compared at: B pictures sit two quantiser steps above P, and spending a
/// little more on them than that step's multiplier says measured better
/// (BD-rate Y -0.23 % medium, -0.16 % slow, -0.12 % veryfast at 0.85;
/// 0.75 and 0.65 no better at medium). Intra candidates in a B picture keep
/// their own multiplier inside [`intra_mb`].
const B_LAMBDA_SCALE: f64 = 0.85;

/// The multiplier for SATD-scale costs: the square root of the customary
/// `0.85 * 2^((qp - 12) / 3)`, since SATD grows as the error, not its
/// square. (Scaling it with [`lambda_ssd`]'s 0.8, or by 0.8 or 1.25 on
/// its own, measured no better.)
pub(crate) fn lambda_satd(qp: i32) -> f32 {
    (0.85 * ((qp - 12) as f32 / 3.0).exp2()).sqrt()
}

/// What one picture's analysis keeps: the settings, each list's search
/// reference, and the vector-rate tables per quantiser.
pub(crate) struct PicAn<'a, S: Sample> {
    pub(crate) cfg: AnalysisCfg,
    pub(crate) me: [Option<MeRef<'a, S>>; 2],
    /// A P picture's further list-0 references, by index from 1.
    pub(crate) me_more: Vec<MeRef<'a, S>>,
    /// A B picture's further references per list, by index from 1.
    pub(crate) me_b_more: [Vec<MeRef<'a, S>>; 2],
    costs: Vec<Option<MvCostTable>>,
    /// The trellis's context states and multiplier, when it runs.
    trellis: Option<Trellis>,
}

impl<'a, S: Sample> PicAn<'a, S> {
    pub(crate) fn new(cfg: AnalysisCfg, me: [Option<MeRef<'a, S>>; 2]) -> Self {
        PicAn {
            cfg,
            me,
            me_more: Vec::new(),
            me_b_more: [Vec::new(), Vec::new()],
            costs: (0..52).map(|_| None).collect(),
            trellis: None,
        }
    }

    /// Run the trellis from these CABAC context states (a CABAC picture's
    /// at its start), when the configuration asks for it.
    #[allow(
        clippy::large_types_passed_by_value,
        reason = "it is moved into the trellis"
    )]
    pub(crate) fn with_trellis(mut self, ctx: Option<[u8; 1024]>, bit_depth: u32) -> Self {
        if self.cfg.trellis {
            self.trellis = ctx.map(|ctx| Trellis {
                ctx,
                lambda: 0.0,
                bd_off: 6 * (bit_depth as i32 - 8),
                simd: Trellis::simd_default(),
            });
        }
        self
    }

    /// A B picture's further references per list.
    pub(crate) fn with_b_more(mut self, more: [Vec<MeRef<'a, S>>; 2]) -> Self {
        self.me_b_more = more;
        self
    }

    /// The trellis's context states, from the writer's as they stand.
    pub(crate) fn refresh_trellis(&mut self, ctx: &[u8; 1024]) {
        if let Some(t) = self.trellis.as_mut() {
            t.ctx.copy_from_slice(ctx);
        }
    }

    /// The trellis, set to the quantiser [`PicAn::prepare`] last saw.
    pub(crate) fn trellis(&self) -> Option<&Trellis> {
        self.trellis.as_ref()
    }

    fn prepare(&mut self, qp: i32) {
        if let Some(t) = self.trellis.as_mut() {
            t.lambda = lambda_ssd(qp);
        }
        let q = qp.clamp(0, 51) as usize;
        if self.costs[q].is_none() {
            self.costs[q] = Some(MvCostTable::new(lambda_satd(qp)));
        }
    }

    fn cost(&self, qp: i32) -> &MvCostTable {
        self.costs[qp.clamp(0, 51) as usize]
            .as_ref()
            .expect("prepared")
    }
}

/// The source planes, as the walks hold them.
pub(crate) struct SrcMb<'s, S: Sample> {
    pub(crate) y: &'s [S],
    pub(crate) ys: usize,
    pub(crate) c: [&'s [S]; 2],
    pub(crate) cs: usize,
}

/// What a macroblock's neighbourhood offers: intra availability and
/// modes, and candidate vectors per list from the coded neighbours.
pub(crate) struct Nb<'n> {
    pub(crate) avail: MbAvail,
    pub(crate) left_modes: &'n [Option<u8>; 4],
    pub(crate) top_modes: &'n [Option<u8>; 4],
    pub(crate) cands: [[Mv; 4]; 2],
    pub(crate) ncands: [usize; 2],
}

/// The analysis's verdict: an inter macroblock (its reconstruction in
/// `rec`, its motion in the state) or an intra one (with the 4x4 modes
/// the walk keeps for its neighbours).
// The intra variant carries the decision the inter ones carry too (of
// similar size, but generic here); boxing buys nothing for a value that
// lives for one macroblock.
#[allow(clippy::large_enum_variant)]
pub(crate) enum MbChoice<D> {
    Inter(D),
    Intra(MbDecision, [u8; 16]),
}

/// One macroblock's samples, all planes, for trying candidates in place.
#[derive(Clone)]
struct MbPix<S: Sample> {
    y: [S; 256],
    c: [[S; 256]; 2],
}

/// Chroma macroblock size `(width, height)`; `(0, 0)` for monochrome.
fn chroma_dims<S: Sample>(ctx: &IntraCtx<S>) -> (usize, usize) {
    if ctx.chroma_h == 0 {
        (0, 0)
    } else if ctx.c444 {
        (16, 16)
    } else {
        (8, ctx.chroma_h)
    }
}

impl<S: Sample> MbPix<S> {
    fn new() -> Self {
        MbPix {
            y: [S::default(); 256],
            c: [[S::default(); 256]; 2],
        }
    }

    fn save(&mut self, ctx: &IntraCtx<S>, rec: &[Recon<S>], mb_x: usize, mb_y: usize) {
        let o = rec[0].offset((mb_x * 16) as isize, (mb_y * 16) as isize);
        gather(&rec[0], o, 16, 16, &mut self.y);
        let (cw, ch) = chroma_dims(ctx);
        for c in 0..2 {
            if cw != 0 {
                let p = &rec[c + 1];
                let o = p.offset((mb_x * cw) as isize, (mb_y * ch) as isize);
                gather(p, o, cw, ch, &mut self.c[c][..cw * ch]);
            }
        }
    }

    fn save_luma(&mut self, rec: &[Recon<S>], mb_x: usize, mb_y: usize) {
        let o = rec[0].offset((mb_x * 16) as isize, (mb_y * 16) as isize);
        gather(&rec[0], o, 16, 16, &mut self.y);
    }

    fn restore_luma(&self, rec: &mut [Recon<S>], mb_x: usize, mb_y: usize) {
        let p = &mut rec[0];
        let o = p.offset((mb_x * 16) as isize, (mb_y * 16) as isize);
        for y in 0..16 {
            p.data[o + y * p.stride..o + y * p.stride + 16]
                .copy_from_slice(&self.y[y * 16..y * 16 + 16]);
        }
    }

    fn restore(&self, ctx: &IntraCtx<S>, rec: &mut [Recon<S>], mb_x: usize, mb_y: usize) {
        self.restore_luma(rec, mb_x, mb_y);
        let (cw, ch) = chroma_dims(ctx);
        for c in 0..2 {
            if cw != 0 {
                let p = &mut rec[c + 1];
                let o = p.offset((mb_x * cw) as isize, (mb_y * ch) as isize);
                for y in 0..ch {
                    p.data[o + y * p.stride..o + y * p.stride + cw]
                        .copy_from_slice(&self.c[c][y * cw..y * cw + cw]);
                }
            }
        }
    }
}

fn ssd_luma<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &[Recon<S>],
    src: &SrcMb<S>,
    mb_x: usize,
    mb_y: usize,
) -> u64 {
    let (px, py) = (mb_x * 16, mb_y * 16);
    let o = rec[0].offset(px as isize, py as isize);
    (ctx.dist.ssd)(
        &src.y[py * src.ys + px..],
        src.ys,
        &rec[0].data[o..],
        rec[0].stride,
        16,
        16,
    )
}

fn ssd_mb<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &[Recon<S>],
    src: &SrcMb<S>,
    mb_x: usize,
    mb_y: usize,
) -> u64 {
    let mut d = ssd_luma(ctx, rec, src, mb_x, mb_y);
    let (cw, ch) = chroma_dims(ctx);
    if cw != 0 {
        let (cx, cy) = (mb_x * cw, mb_y * ch);
        for c in 0..2 {
            let p = &rec[c + 1];
            let o = p.offset(cx as isize, cy as isize);
            d += (ctx.dist.ssd)(
                &src.c[c][cy * src.cs + cx..],
                src.cs,
                &p.data[o..],
                p.stride,
                cw,
                ch,
            );
        }
    }
    d
}

/// Whether a residual makes the macroblock carry `mb_qp_delta`, and the
/// delta it then carries from `qp_pred` to `qp`.
fn delta(qp: i32, qp_pred: i32, residual: bool) -> i8 {
    if residual { (qp - qp_pred) as i8 } else { 0 }
}

/// The early-skip threshold on the skip prediction's luma SAD: below it
/// the residual is quantised to see whether anything survives.
fn early_skip_sad(qp: i32) -> u32 {
    let qstep = 0.625 * (qp as f32 / 6.0).exp2();
    (256.0 * qstep * 0.5) as u32
}

/// The early-skip ceiling on the skip prediction's luma squared error:
/// a residual that quantises to nothing can still be one the
/// rate-distortion comparison would rather code.
fn early_skip_ssd(qp: i32, factor: f32) -> f32 {
    let qstep = 0.625 * (qp as f32 / 6.0).exp2();
    256.0 * qstep * qstep * factor
}

/// Whether a skip prediction whose luma squared error is `lssd` is close
/// enough to take without quantising its residual (`AnalysisCfg::skip_loose`):
/// the luma's error under `factor` squared quantiser steps per sample and
/// the chroma's under half of that.
fn loose_skip<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &[Recon<S>],
    src: &SrcMb<S>,
    mb_x: usize,
    mb_y: usize,
    lssd: f32,
    factor: f32,
) -> bool {
    if factor <= 0.0 {
        return false;
    }
    let ceil = early_skip_ssd(ctx.qp, factor);
    lssd < ceil && ((ssd_mb(ctx, rec, src, mb_x, mb_y) as f32 - lssd) < 0.5 * ceil)
}

/// The 8x8-Hadamard SATD of a 16x16 block against its prediction, on
/// the same scale as the 4x4 one (the four 8x8 transforms' absolute sums
/// halved twice, as the 4x4 one halves once): which transform size leaves
/// the residual more compact, for decisions that do not code both.
fn sa8d_16x16<S: Sample>(a: &[S], sa: usize, b: &[S], sb: usize) -> u32 {
    type R = [i32; 8];
    /// The 8-point Hadamard down the columns, each butterfly a whole row
    /// at once (the lanes are the eight columns, a vector's worth).
    #[inline(always)]
    fn cols(d: &mut [R; 8]) {
        for (step, n) in [(4usize, 1usize), (2, 2), (1, 4)] {
            for blk in 0..n {
                let base = blk * step * 2;
                for i in base..base + step {
                    let (x, y) = (d[i], d[i + step]);
                    d[i] = std::array::from_fn(|k| x[k] + y[k]);
                    d[i + step] = std::array::from_fn(|k| x[k] - y[k]);
                }
            }
        }
    }
    let mut total = 0u32;
    for blk in 0..4 {
        let (bx, by) = ((blk & 1) * 8, (blk >> 1) * 8);
        let mut d: [R; 8] = std::array::from_fn(|y| {
            let ra = &a[(by + y) * sa + bx..][..8];
            let rb = &b[(by + y) * sb + bx..][..8];
            std::array::from_fn(|x| ra[x].to_i32() - rb[x].to_i32())
        });
        cols(&mut d);
        // Turned, and down the columns again: the rows' transform.
        let mut t: [R; 8] = std::array::from_fn(|x| std::array::from_fn(|y| d[y][x]));
        cols(&mut t);
        let sum: u32 = t.iter().flatten().map(|v| v.unsigned_abs()).sum();
        total += (sum + 2) >> 2;
    }
    total
}

/// Whether the 8x8 transform leaves the prediction standing in `rec`
/// (luma, at `(px, py)`) more compact than the 4x4 one, by their Hadamard
/// SATDs: the transform size for a decision that codes only one.
fn sa8d_prefers_8x8<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &[Recon<S>],
    px: usize,
    py: usize,
    src: &[S],
    ss: usize,
) -> bool {
    let o = rec[0].offset(px as isize, py as isize);
    let s4 = (ctx.dist.satd)(src, ss, &rec[0].data[o..], rec[0].stride, 16, 16);
    sa8d_16x16(src, ss, &rec[0].data[o..], rec[0].stride) < s4
}

// ---------------------------------------------------------------------------
// Intra
// ---------------------------------------------------------------------------

/// A coded intra candidate: the decision and the 4x4 modes it leaves.
struct IntraCand {
    dec: MbDecision,
    modes: [u8; 16],
    /// SATD-scale estimate (prediction SATD plus mode bits).
    est: f32,
}

/// Write an `N`-wide square block held at stride `N` into `rec` at `off`.
#[inline]
fn put_block<S: Sample, const N: usize>(rec: &mut Recon<S>, off: usize, b: &[S]) {
    for y in 0..N {
        rec.data[off + y * rec.stride..off + y * rec.stride + N]
            .copy_from_slice(&b[y * N..y * N + N]);
    }
}

/// Bits an `Intra_4x4` / `Intra_8x8` mode costs: one for the predicted mode,
/// four otherwise.
#[inline]
fn mode_bits(mode: u8, predicted: u8) -> f32 {
    if mode == predicted { 1.0 } else { 4.0 }
}

/// The modes whose cost is at most `limit`, cheapest first, at most
/// `max` of them, and how many.
fn rd_modes<const N: usize>(costs: &[f32; N], limit: f32, max: usize) -> ([u8; N], usize) {
    let mut idx = [0u8; N];
    let mut n = 0;
    for (m, &c) in costs.iter().enumerate() {
        if c <= limit {
            idx[n] = m as u8;
            n += 1;
        }
    }
    idx[..n].sort_by(|&a, &b| costs[a as usize].total_cmp(&costs[b as usize]));
    (idx, n.min(max))
}

/// What a per-block rate-distortion choice of `Intra_4x4` / `Intra_8x8` modes
/// prices with: the CABAC context states the macroblock starts from and
/// the squared-error multiplier.
#[derive(Clone, Copy)]
struct BlockRd<'a> {
    states: &'a [u8; 1024],
    lam: f32,
    /// Modes whose SATD estimate is within this factor of the best are
    /// coded and priced ...
    ratio: f32,
    /// ... at most this many.
    max: usize,
}

impl BlockRd<'_> {
    #[inline]
    fn bits(&self, ctx: usize, bin: u32) -> f32 {
        crate::cabac_enc::state_bits(self.states[ctx], bin)
    }

    /// The bits of an `Intra_NxN` mode: `prev_intra_pred_mode_flag` (ctxIdx
    /// 68) and, when the mode is not the predicted one, its three
    /// `rem_intra_pred_mode` bins (ctxIdx 69), 9.3.3.1.1 / Table 9-34.
    fn mode(&self, mode: u8, predicted: u8) -> f32 {
        if mode == predicted {
            self.bits(68, 1)
        } else {
            let rem = if mode < predicted { mode } else { mode - 1 };
            self.bits(68, 0)
                + (0..3)
                    .map(|b| self.bits(69, (u32::from(rem) >> b) & 1))
                    .sum::<f32>()
        }
    }

    /// The bits of one frame-coded residual block of `Intra_NxN` luma —
    /// ctxBlockCat 2 (4x4, `n` 16, with its `coded_block_flag` at
    /// increment `cbf_inc`) or 5 (8x8, `n` 64) — levels in raster order,
    /// priced bin by bin from the states (9.3.3.1.3; the bypass bins at
    /// one bit each).
    fn residual(&self, levels: &[i16], n: usize, cbf_inc: usize) -> f32 {
        use crate::h264::tables::{ZIGZAG4X4, ZIGZAG8X8};
        use crate::h264::tables_gen::{LAST_COEFF_8X8_CTX, SIG_COEFF_8X8_CTX};
        let eight = n == 64;
        let (sig, last, abs) = if eight {
            (402, 417, 426)
        } else {
            (134, 195, 247)
        };
        let scan: &[u8] = if eight { &ZIGZAG8X8 } else { &ZIGZAG4X4 };
        let mut at = [0i16; 64];
        let mut lastpos = None;
        for (i, &r) in scan.iter().enumerate() {
            at[i] = levels[r as usize];
            if at[i] != 0 {
                lastpos = Some(i);
            }
        }
        let mut b = 0.0;
        let Some(lp) = lastpos else {
            return if eight {
                0.0
            } else {
                self.bits(93 + cbf_inc, 0)
            };
        };
        if !eight {
            b += self.bits(93 + cbf_inc, 1);
        }
        for (i, &l) in at.iter().enumerate().take((n - 1).min(lp + 1)) {
            let (s, t) = if eight {
                (
                    sig + SIG_COEFF_8X8_CTX[0][i] as usize,
                    last + LAST_COEFF_8X8_CTX[i] as usize,
                )
            } else {
                (sig + i, last + i)
            };
            if l == 0 {
                b += self.bits(s, 0);
            } else {
                b += self.bits(s, 1) + self.bits(t, u32::from(i == lp));
            }
        }
        let (mut eq1, mut gt1) = (0usize, 0usize);
        for &l in at[..=lp].iter().rev() {
            if l == 0 {
                continue;
            }
            let m = u32::from(l.unsigned_abs()) - 1;
            let inc0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
            b += 1.0; // the sign
            if m == 0 {
                b += self.bits(abs + inc0, 0);
                eq1 += 1;
                continue;
            }
            b += self.bits(abs + inc0, 1);
            let inc = 5 + gt1.min(4);
            let pre = m.min(14);
            b += (pre - 1) as f32 * self.bits(abs + inc, 1);
            if m < 14 {
                b += self.bits(abs + inc, 0);
            } else {
                let v = m - 14;
                b += (2 * (v + 1).ilog2() + 1) as f32;
            }
            gt1 += 1;
        }
        b
    }
}

/// `Intra_4x4` over the macroblock: per block (decode order), each legal
/// mode scored by SATD plus `lam` times its mode bits, the winner coded
/// and reconstructed before the next block predicts from it. `None` when
/// the running estimate passes `budget`.
#[allow(clippy::too_many_arguments)]
fn i4x4<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut Recon<S>,
    px: usize,
    py: usize,
    src: &[S],
    ss: usize,
    nb: &Nb,
    lam: f32,
    budget: f32,
    rd: Option<BlockRd>,
) -> Option<IntraCand> {
    let mb = nb.avail;
    let base = rec.offset(px as isize, py as isize);
    let mut dec = MbDecision::default();
    let mut chosen = [2u8; 16];
    let mut est = 6.0 * lam; // mb_type and the transform flag, roughly
    for scan in 0..16 {
        let bx = crate::h264::tables::BLK4X4_X[scan] as usize;
        let by = crate::h264::tables::BLK4X4_Y[scan] as usize;
        let raster = by * 4 + bx;
        let boff = base + by * 4 * rec.stride + bx * 4;
        let soff = by * 4 * ss + bx * 4;
        let av = avail_4x4(bx, by, mb);
        let left = if bx > 0 {
            Some(chosen[raster - 1])
        } else if mb.left {
            nb.left_modes[by]
        } else {
            None
        };
        let top = if by > 0 {
            Some(chosen[raster - 4])
        } else if mb.top {
            nb.top_modes[bx]
        } else {
            None
        };
        let predicted = predicted_mode(left, top);
        // Every legal mode from one gather of the neighbours, each
        // predicted into its own buffer and scored there.
        let edge = Edge4::gather(rec, boff, rec.stride, av);
        let mut best = (f32::MAX, 2u8);
        let mut preds = [[S::default(); 16]; 9];
        let mut costs = [f32::MAX; 9];
        for mode in 0..9u8 {
            if !mode_nxn_available(mode, av) {
                continue;
            }
            let pred = &mut preds[mode as usize];
            let _ = pred_4x4(&edge, mode, av, ctx.bit_depth, pred);
            let c = (ctx.dist.satd)(&src[soff..], ss, pred, 4, 4, 4) as f32
                + lam * mode_bits(mode, predicted);
            costs[mode as usize] = c;
            if c < best.0 {
                best = (c, mode);
            }
        }
        est += best.0;
        if est > budget {
            return None;
        }
        let mut done = None;
        if let Some(rd) = rd {
            let (order, n) = rd_modes::<9>(&costs, best.0 * rd.ratio, rd.max);
            if n > 1 {
                // The survivors coded and priced: SSD plus lambda times the
                // block's mode and residual bins.
                let cbf_inc = {
                    let a = if bx > 0 {
                        dec.nz_luma[raster - 1] != 0
                    } else {
                        true
                    };
                    let b = if by > 0 {
                        dec.nz_luma[raster - 4] != 0
                    } else {
                        true
                    };
                    usize::from(a) + 2 * usize::from(b)
                };
                let mut keep = (f32::MAX, 2u8, [0i16; 16], 0u32, [S::default(); 16]);
                for &mode in &order[..n] {
                    put_block::<S, 4>(rec, boff, &preds[mode as usize]);
                    let (lv, nz, _) =
                        code_block_4x4(ctx, rec, boff, &src[soff..], ss, 0, ctx.qp_prime, true);
                    if nz != 0 {
                        reconstruct_4x4(ctx, rec, boff, &lv, 0, ctx.qp_prime, None);
                    }
                    let d = (ctx.dist.ssd)(&src[soff..], ss, &rec.data[boff..], rec.stride, 4, 4);
                    if d as f32 >= keep.0 {
                        continue; // rate is never negative
                    }
                    let j = d as f32
                        + rd.lam * (rd.mode(mode, predicted) + rd.residual(&lv, 16, cbf_inc));
                    if j < keep.0 {
                        let mut px4 = [S::default(); 16];
                        for y in 0..4 {
                            px4[y * 4..y * 4 + 4].copy_from_slice(
                                &rec.data[boff + y * rec.stride..boff + y * rec.stride + 4],
                            );
                        }
                        keep = (j, mode, lv, nz, px4);
                    }
                }
                put_block::<S, 4>(rec, boff, &keep.4);
                done = Some((keep.1, keep.2, keep.3));
            }
        }
        let (m, lv, n) = if let Some(d) = done {
            d
        } else {
            put_block::<S, 4>(rec, boff, &preds[best.1 as usize]);
            let (lv, n, _) =
                code_block_4x4(ctx, rec, boff, &src[soff..], ss, 0, ctx.qp_prime, true);
            if n != 0 {
                reconstruct_4x4(ctx, rec, boff, &lv, 0, ctx.qp_prime, None);
            }
            (best.1, lv, n)
        };
        chosen[raster] = m;
        dec.luma[raster] = lv;
        dec.nz_luma[raster] = n as u8;
        dec.luma_pred[raster] = as_syntax(m, predicted);
    }
    dec.kind = MbKind::I4x4;
    for blk8 in 0..4 {
        if quad_rasters(blk8).iter().any(|&r| dec.nz_luma[r] != 0) {
            dec.cbp_luma |= 1 << blk8;
        }
    }
    Some(IntraCand {
        dec,
        modes: chosen,
        est,
    })
}

/// `Intra_8x8` over the macroblock, as [`i4x4`] over four quads.
#[allow(clippy::too_many_arguments)]
fn i8x8<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut Recon<S>,
    px: usize,
    py: usize,
    src: &[S],
    ss: usize,
    nb: &Nb,
    lam: f32,
    budget: f32,
    rd: Option<BlockRd>,
) -> Option<IntraCand> {
    let mb = nb.avail;
    let base = rec.offset(px as isize, py as isize);
    let mut dec = MbDecision::default();
    let mut chosen = [2u8; 16];
    let mut est = 6.0 * lam;
    for blk8 in 0..4 {
        let (bx, by) = ((blk8 & 1) * 2, (blk8 >> 1) * 2);
        let raster = by * 4 + bx;
        let boff = base + by * 4 * rec.stride + bx * 4;
        let soff = by * 4 * ss + bx * 4;
        let av = avail_8x8(bx, by, mb);
        let left = if bx > 0 {
            Some(chosen[raster - 1])
        } else if mb.left {
            nb.left_modes[by]
        } else {
            None
        };
        let top = if by > 0 {
            Some(chosen[raster - 4])
        } else if mb.top {
            nb.top_modes[bx]
        } else {
            None
        };
        let predicted = predicted_mode(left, top);
        let edge = Edge8::gather(rec, boff, rec.stride, av);
        let mut best = (f32::MAX, 2u8);
        let mut preds = [[S::default(); 64]; 9];
        let mut costs = [f32::MAX; 9];
        for mode in 0..9u8 {
            if !mode_nxn_available(mode, av) {
                continue;
            }
            let pred = &mut preds[mode as usize];
            let _ = pred_8x8(&edge, mode, av, ctx.bit_depth, pred);
            let c = (ctx.dist.satd)(&src[soff..], ss, pred, 8, 8, 8) as f32
                + lam * mode_bits(mode, predicted);
            costs[mode as usize] = c;
            if c < best.0 {
                best = (c, mode);
            }
        }
        est += best.0;
        if est > budget {
            return None;
        }
        let mut done = None;
        if let Some(rd) = rd {
            let (order, n) = rd_modes::<9>(&costs, best.0 * rd.ratio, rd.max);
            if n > 1 {
                let mut keep = (f32::MAX, 2u8, [0i16; 64], [0u8; 4], [S::default(); 64]);
                for &mode in &order[..n] {
                    put_block::<S, 8>(rec, boff, &preds[mode as usize]);
                    let (lv, counts) =
                        code_block_8x8(ctx, rec, boff, &src[soff..], ss, 0, ctx.qp_prime, true);
                    reconstruct_8x8(ctx, rec, boff, &lv, 0, ctx.qp_prime);
                    let d = (ctx.dist.ssd)(&src[soff..], ss, &rec.data[boff..], rec.stride, 8, 8);
                    if d as f32 >= keep.0 {
                        continue; // rate is never negative
                    }
                    let j =
                        d as f32 + rd.lam * (rd.mode(mode, predicted) + rd.residual(&lv, 64, 0));
                    if j < keep.0 {
                        let mut px8 = [S::default(); 64];
                        for y in 0..8 {
                            px8[y * 8..y * 8 + 8].copy_from_slice(
                                &rec.data[boff + y * rec.stride..boff + y * rec.stride + 8],
                            );
                        }
                        keep = (j, mode, lv, counts, px8);
                    }
                }
                put_block::<S, 8>(rec, boff, &keep.4);
                done = Some((keep.1, keep.2, keep.3));
            }
        }
        let (m, lv, counts) = if let Some(d) = done {
            d
        } else {
            put_block::<S, 8>(rec, boff, &preds[best.1 as usize]);
            let (lv, counts) =
                code_block_8x8(ctx, rec, boff, &src[soff..], ss, 0, ctx.qp_prime, true);
            reconstruct_8x8(ctx, rec, boff, &lv, 0, ctx.qp_prime);
            (best.1, lv, counts)
        };
        dec.luma.as_flattened_mut()[blk8 * 64..blk8 * 64 + 64].copy_from_slice(&lv);
        let syn = as_syntax(m, predicted);
        for (sub, &r) in quad_rasters(blk8).iter().enumerate() {
            dec.nz_luma[r] = counts[sub];
            chosen[r] = m;
            dec.luma_pred[r] = syn;
        }
        if counts.iter().any(|&n| n != 0) {
            dec.cbp_luma |= 1 << blk8;
        }
    }
    dec.kind = MbKind::I8x8;
    dec.transform_8x8 = true;
    Some(IntraCand {
        dec,
        modes: chosen,
        est,
    })
}

/// The cheapest `Intra_16x16` mode by SATD plus mode bits, predicting into
/// `rec` (which the caller then overwrites). `(estimate, mode)`.
fn best_i16<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut Recon<S>,
    px: usize,
    py: usize,
    src: &[S],
    ss: usize,
    mb: MbAvail,
    lam: f32,
) -> (f32, u8) {
    let off = rec.offset(px as isize, py as isize);
    let av = i16_avail(mb);
    let stride = rec.stride;
    let mut best = (f32::MAX, 2u8);
    for mode in 0..4u8 {
        if predict_16x16(rec, off, stride, mode, av, ctx.bit_depth).is_err() {
            continue;
        }
        let c = (ctx.dist.satd)(src, ss, &rec.data[off..], stride, 16, 16) as f32
            + lam * if mode == 2 { 1.0 } else { 2.0 };
        if c < best.0 {
            best = (c, mode);
        }
    }
    // mb_type with its cbp folded in is a few bins more than I_NxN's.
    (best.0 + 2.0 * lam, best.1)
}

/// What an `Intra_16x16` (or chroma) prediction may read.
fn i16_avail(mb: MbAvail) -> crate::h264::intra::IntraAvail {
    crate::h264::intra::IntraAvail {
        top: mb.top,
        left: mb.left,
        top_left: mb.top_left,
        top_right: false,
    }
}

/// Every `Intra_16x16` mode's SATD plus mode bits, cheapest first (the
/// unavailable ones last, at `f32::MAX`), predicting into `rec`.
fn i16_ranked<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut Recon<S>,
    off: usize,
    av: crate::h264::intra::IntraAvail,
    src: &[S],
    ss: usize,
    lam: f32,
) -> [(f32, u8); 4] {
    let stride = rec.stride;
    let mut r = [(f32::MAX, 0u8), (f32::MAX, 1), (f32::MAX, 2), (f32::MAX, 3)];
    for mode in 0..4u8 {
        if predict_16x16(rec, off, stride, mode, av, ctx.bit_depth).is_err() {
            continue;
        }
        let c = (ctx.dist.satd)(src, ss, &rec.data[off..], stride, 16, 16) as f32
            + lam * if mode == 2 { 1.0 } else { 2.0 };
        r[mode as usize].0 = c;
    }
    r.sort_by(|a, b| a.0.total_cmp(&b.0));
    r
}

/// The chroma prediction mode by SATD over both components, plus its
/// bits; returns the mode.
fn best_chroma_mode<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    mb: MbAvail,
    lam: f32,
) -> u8 {
    let r = chroma_costs(ctx, rec, mb_x, mb_y, src, mb, lam);
    // The first cheapest in mode order.
    r.iter().fold(r[0], |b, &c| if c.0 < b.0 { c } else { b }).1
}

/// Every chroma prediction mode's SATD over both components plus its
/// bits, cheapest first (the unavailable ones last, at `f32::MAX`).
fn chroma_ranked<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    mb: MbAvail,
    lam: f32,
) -> [(f32, u8); 4] {
    let mut r = chroma_costs(ctx, rec, mb_x, mb_y, src, mb, lam);
    r.sort_by(|a, b| a.0.total_cmp(&b.0));
    r
}

/// [`chroma_ranked`] in mode order.
fn chroma_costs<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    mb: MbAvail,
    lam: f32,
) -> [(f32, u8); 4] {
    let (cw, ch) = (8usize, ctx.chroma_h);
    let (cx, cy) = (mb_x * cw, mb_y * ch);
    let av = crate::h264::intra::IntraAvail {
        top: mb.top,
        left: mb.left,
        top_left: mb.top_left,
        top_right: false,
    };
    let mut r = [(f32::MAX, 0u8), (f32::MAX, 1), (f32::MAX, 2), (f32::MAX, 3)];
    for mode in 0..4u8 {
        let mut cost = lam * [1.0, 2.0, 3.0, 3.0][mode as usize];
        let mut ok = true;
        for comp in 0..2 {
            let plane = &mut rec[comp + 1];
            let off = plane.offset(cx as isize, cy as isize);
            let stride = plane.stride;
            if predict_chroma(
                plane,
                off,
                stride,
                mode,
                av,
                [mb.left; 4],
                ctx.bit_depth,
                ch,
            )
            .is_err()
            {
                ok = false;
                break;
            }
            cost += (ctx.dist.satd)(
                &src.c[comp][cy * src.cs + cx..],
                src.cs,
                &plane.data[off..],
                stride,
                cw,
                ch,
            ) as f32;
        }
        if ok {
            r[mode as usize] = (cost, mode);
        }
    }
    r
}

/// The cheapest intra estimate this macroblock has — `Intra_16x16`'s —
/// predicting into `rec`. What the inter decisions compare against before
/// paying for a full intra analysis; `(estimate, mode)`, which
/// [`intra_mb`] takes back rather than finding the same mode again (it
/// reads only the neighbours, which nothing between the two calls moves).
pub(crate) fn intra_estimate<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    mb: MbAvail,
) -> (f32, u8) {
    let (px, py) = (mb_x * 16, mb_y * 16);
    best_i16(
        ctx,
        &mut rec[0],
        px,
        py,
        &src.y[py * src.ys + px..],
        src.ys,
        mb,
        lambda_satd(ctx.qp),
    )
}

/// Decide and code one macroblock as intra: chroma mode by SATD, the
/// luma types (16x16, 8x8, 4x4) estimated, and the survivors coded and
/// compared by `SSD + lambda * rate`, `rate` the writer's trial cost of
/// the whole macroblock. Leaves the winner's reconstruction in `rec`;
/// returns it with its modes and its cost `J` (luma SSD plus rate —
/// chroma is the same in every candidate).
#[allow(clippy::too_many_arguments)]
pub(crate) fn intra_mb<S: Sample>(
    cfg: &AnalysisCfg,
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    nb: &Nb,
    qp_pred: i32,
    trellis: Option<&Trellis>,
    i16: Option<(f32, u8)>,
    bound: f64,
    rate: &mut dyn FnMut(&MbDecision) -> f64,
) -> (MbDecision, [u8; 16], f64) {
    let lam1 = lambda_satd(ctx.qp);
    let lam2 = f64::from(lambda_ssd(ctx.qp));
    let (px, py) = (mb_x * 16, mb_y * 16);
    // An I picture's macroblock: decided by pricing, with the trellis
    // handed over for the winner (a P or B macroblock priced here brings
    // its trellis in `ctx` instead, and one decided on its estimates is
    // not priced).
    let ipic = cfg.rd && trellis.is_some() && !ctx.c444;
    // Every candidate quantised by that trellis, not only the winner: each
    // block's mode is then chosen against the reconstruction the next
    // blocks will predict from.
    let trd = ipic && cfg.i_trellis_rd;
    let trd_store;
    let ctx: &IntraCtx<S> = if trd {
        trd_store = IntraCtx { trellis, ..*ctx };
        &trd_store
    } else {
        ctx
    };
    if ctx.c444 {
        // 4:4:4 codes its chroma luma-style with the luma's modes; the
        // established decision handles that coupling.
        let (mut dec, modes) = code_macroblock_modes8(
            ctx,
            rec,
            mb_x,
            mb_y,
            src.y,
            src.ys,
            src.c,
            src.cs,
            nb.avail,
            *nb.left_modes,
            *nb.top_modes,
            *nb.left_modes,
        );
        let residual = dec.kind == MbKind::I16x16 || dec.cbp_luma != 0 || dec.cbp_chroma != 0;
        dec.qp_delta = delta(ctx.qp, qp_pred, residual);
        let j = ssd_luma(ctx, rec, src, mb_x, mb_y) as f64 + lam2 * rate(&dec);
        return (dec, modes, j);
    }
    // Chroma first: one mode for every luma candidate.
    let mut chroma = MbDecision::default();
    let mut chroma_r = [(f32::MAX, 0u8); 4];
    let (k16, kc) = if ipic {
        (cfg.i_rd_i16, cfg.i_rd_chroma)
    } else {
        (1, 1)
    };
    if ctx.chroma_h != 0 && !cfg.rd {
        // Decided on the estimates, the winner coded again below: the
        // chroma mode is all the candidates need.
        chroma.chroma_mode = best_chroma_mode(ctx, rec, mb_x, mb_y, src, nb.avail, lam1);
    } else if ctx.chroma_h != 0 {
        chroma_r = chroma_ranked(ctx, rec, mb_x, mb_y, src, nb.avail, lam1);
        let mode = chroma_r[0].1;
        let (cx, cy) = (mb_x * 8, mb_y * ctx.chroma_h);
        let co = cy * src.cs + cx;
        code_chroma(
            ctx,
            rec,
            cx,
            cy,
            &[&src.c[0][co..], &src.c[1][co..]],
            src.cs,
            mode,
            nb.avail,
            &mut chroma,
        );
    }
    let sy = &src.y[py * src.ys + px..];
    // An I picture pricing more than one Intra_16x16 mode ranks them all
    // (`best_i16`'s estimate is the first's).
    let i16r = if k16 > 1 && i16.is_none() {
        let off = rec[0].offset(px as isize, py as isize);
        i16_ranked(ctx, &mut rec[0], off, i16_avail(nb.avail), sy, src.ys, lam1)
    } else {
        [(f32::MAX, 0u8); 4]
    };
    let (e16, m16) = match i16 {
        Some(e) => e,
        None if k16 > 1 => (i16r[0].0 + 2.0 * lam1, i16r[0].1),
        None => best_i16(ctx, &mut rec[0], px, py, sy, src.ys, nb.avail, lam1),
    };
    // A candidate the caller compares against `bound` (with the chroma
    // error joined) and whose luma error alone already reaches it, or the
    // best one here, cannot win: rate is never negative and wins are
    // strict, so it is not priced.
    let luma_bound = if bound.is_finite() && cfg.rd {
        bound - (ssd_mb(ctx, rec, src, mb_x, mb_y) - ssd_luma(ctx, rec, src, mb_x, mb_y)) as f64
    } else {
        f64::INFINITY
    };

    let with_chroma = |d: &mut MbDecision| {
        d.chroma_mode = chroma.chroma_mode;
        d.cbp_chroma = chroma.cbp_chroma;
        d.chroma_dc = chroma.chroma_dc;
        d.chroma_ac = chroma.chroma_ac;
        d.nz_chroma = chroma.nz_chroma;
        let residual = d.kind == MbKind::I16x16 || d.cbp_luma != 0 || d.cbp_chroma != 0;
        d.qp_delta = delta(ctx.qp, qp_pred, residual);
    };

    let mut best: Option<(f64, MbDecision, [u8; 16])> = None;
    let mut best_pix = MbPix::new();
    let use_rate = cfg.rd;
    let mut consider = |d: MbDecision,
                        modes: [u8; 16],
                        est: f32,
                        rec: &mut [Recon<S>],
                        rate: &mut dyn FnMut(&MbDecision) -> f64| {
        // Without rate-distortion decisions, the estimates decide.
        let j = if use_rate {
            let ssd = ssd_luma(ctx, rec, src, mb_x, mb_y) as f64;
            if ssd >= luma_bound || best.as_ref().is_some_and(|b| ssd >= b.0) {
                return;
            }
            ssd + lam2 * rate(&d)
        } else {
            f64::from(est)
        };
        if best.as_ref().is_none_or(|b| j < b.0) {
            best_pix.save_luma(rec, mb_x, mb_y);
            best = Some((j, d, modes));
        }
    };

    let mut any = false;
    let mut budget = e16 * cfg.intra_ratio.max(1.0) * 1.15;
    if !use_rate {
        // Decided on the estimates against the caller's: a candidate whose
        // running estimate passes that bound cannot win.
        budget = budget.min(bound as f32);
    }
    let mut floor = e16;
    let block_rd = trellis
        .filter(|_| ipic && cfg.i_rd_modes > 1)
        .map(|t| BlockRd {
            states: &t.ctx,
            lam: lam2 as f32,
            ratio: cfg.i_rd_ratio,
            max: cfg.i_rd_modes,
        });
    if ctx.t8x8
        && let Some(mut c) = i8x8(
            ctx,
            &mut rec[0],
            px,
            py,
            sy,
            src.ys,
            nb,
            lam1,
            budget,
            block_rd,
        )
    {
        floor = floor.min(c.est);
        with_chroma(&mut c.dec);
        consider(c.dec, c.modes, c.est, rec, rate);
        any = true;
    }
    if cfg.i4x4 {
        let b = budget.min(floor * 1.15);
        if let Some(mut c) = i4x4(ctx, &mut rec[0], px, py, sy, src.ys, nb, lam1, b, block_rd) {
            floor = floor.min(c.est);
            with_chroma(&mut c.dec);
            consider(c.dec, c.modes, c.est, rec, rate);
            any = true;
        }
    }
    if e16 <= floor * 1.15 || !any {
        let mut d = MbDecision::default();
        if use_rate {
            code_i16x16(ctx, &mut rec[0], px, py, sy, src.ys, m16, nb.avail, &mut d);
        } else {
            d.kind = MbKind::I16x16;
            d.intra16_mode = m16;
        }
        with_chroma(&mut d);
        consider(d, [2u8; 16], e16, rec, rate);
        // An I picture's next-best Intra_16x16 modes by estimate, priced
        // too.
        for &(c, m) in i16r.iter().take(k16) {
            #[allow(
                clippy::float_cmp,
                reason = "`f32::MAX` marks an empty place, and is stored, not computed"
            )]
            if m == m16 || c == f32::MAX {
                continue;
            }
            let mut d = MbDecision::default();
            code_i16x16(ctx, &mut rec[0], px, py, sy, src.ys, m, nb.avail, &mut d);
            with_chroma(&mut d);
            consider(d, [2u8; 16], c + 2.0 * lam1, rec, rate);
        }
    }
    let Some((j, mut dec, modes)) = best else {
        // Every candidate reached the bound: the caller keeps its own.
        debug_assert!(bound.is_finite(), "Intra_16x16 is always a candidate");
        return (MbDecision::default(), [2u8; 16], f64::INFINITY);
    };
    if kc > 1 && ctx.chroma_h != 0 {
        // The chroma mode again, by pricing: its prediction reads only the
        // neighbours, so the luma decision stands.
        let (cx, cy) = (mb_x * 8, mb_y * ctx.chroma_h);
        let co = cy * src.cs + cx;
        let csrc = [&src.c[0][co..], &src.c[1][co..]];
        let csd = |rec: &[Recon<S>]| {
            (ssd_mb(ctx, rec, src, mb_x, mb_y) - ssd_luma(ctx, rec, src, mb_x, mb_y)) as f64
        };
        let mut cbest = csd(rec) + lam2 * rate(&dec);
        let mut last = dec.chroma_mode;
        for &(c, m) in chroma_r.iter().take(kc) {
            #[allow(
                clippy::float_cmp,
                reason = "`f32::MAX` marks an empty place, and is stored, not computed"
            )]
            if m == dec.chroma_mode || c == f32::MAX {
                continue;
            }
            let mut cm = MbDecision::default();
            code_chroma(ctx, rec, cx, cy, &csrc, src.cs, m, nb.avail, &mut cm);
            last = m;
            let mut d2 = dec.clone();
            d2.chroma_mode = cm.chroma_mode;
            d2.cbp_chroma = cm.cbp_chroma;
            d2.chroma_dc = cm.chroma_dc;
            d2.chroma_ac = cm.chroma_ac;
            d2.nz_chroma = cm.nz_chroma;
            let residual = d2.kind == MbKind::I16x16 || d2.cbp_luma != 0 || d2.cbp_chroma != 0;
            d2.qp_delta = delta(ctx.qp, qp_pred, residual);
            let jc = csd(rec) + lam2 * rate(&d2);
            if jc < cbest {
                cbest = jc;
                dec = d2;
            }
        }
        if last != dec.chroma_mode {
            // The winner's samples back, for the macroblocks after.
            let mut cm = MbDecision::default();
            let mode = dec.chroma_mode;
            code_chroma(ctx, rec, cx, cy, &csrc, src.cs, mode, nb.avail, &mut cm);
        }
    }
    match trellis.filter(|_| !trd) {
        Some(t) => {
            let tctx = IntraCtx {
                trellis: Some(t),
                ..*ctx
            };
            requant_intra(&tctx, rec, mb_x, mb_y, src, nb, &mut dec, &modes, qp_pred);
        }
        None if !use_rate => {
            requant_intra(ctx, rec, mb_x, mb_y, src, nb, &mut dec, &modes, qp_pred);
        }
        None => best_pix.restore_luma(rec, mb_x, mb_y),
    }
    (dec, modes, j)
}

/// Code an intra decision again at its chosen modes under `ctx` (the
/// trellis's): luma by type, chroma at its mode, the coded block patterns
/// and the delta re-derived. The reconstruction lands in `rec`.
#[allow(clippy::too_many_arguments)]
fn requant_intra<S: Sample>(
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    nb: &Nb,
    dec: &mut MbDecision,
    modes: &[u8; 16],
    qp_pred: i32,
) {
    let (px, py) = (mb_x * 16, mb_y * 16);
    let sy = &src.y[py * src.ys + px..];
    match dec.kind {
        MbKind::I16x16 => {
            let mut d = MbDecision::default();
            code_i16x16(
                ctx,
                &mut rec[0],
                px,
                py,
                sy,
                src.ys,
                dec.intra16_mode,
                nb.avail,
                &mut d,
            );
            dec.luma = d.luma;
            dec.luma_dc = d.luma_dc;
            dec.nz_luma = d.nz_luma;
            dec.cbp_luma = d.cbp_luma;
        }
        MbKind::I4x4 | MbKind::I8x8 => {
            let (levels, nz) = if dec.kind == MbKind::I4x4 {
                code_i4x4_plane_fixed(
                    ctx,
                    &mut rec[0],
                    px,
                    py,
                    sy,
                    src.ys,
                    nb.avail,
                    modes,
                    0,
                    ctx.qp_prime,
                )
            } else {
                code_i8x8_plane_fixed(
                    ctx,
                    &mut rec[0],
                    px,
                    py,
                    sy,
                    src.ys,
                    nb.avail,
                    modes,
                    0,
                    ctx.qp_prime,
                )
            };
            dec.luma = levels;
            dec.nz_luma = nz;
            dec.cbp_luma = 0;
            for blk8 in 0..4 {
                if quad_rasters(blk8).iter().any(|&r| nz[r] != 0) {
                    dec.cbp_luma |= 1 << blk8;
                }
            }
        }
    }
    if ctx.chroma_h != 0 {
        let (cx, cy) = (mb_x * 8, mb_y * ctx.chroma_h);
        let co = cy * src.cs + cx;
        let mut c = MbDecision::default();
        code_chroma(
            ctx,
            rec,
            cx,
            cy,
            &[&src.c[0][co..], &src.c[1][co..]],
            src.cs,
            dec.chroma_mode,
            nb.avail,
            &mut c,
        );
        dec.cbp_chroma = c.cbp_chroma;
        dec.chroma_dc = c.chroma_dc;
        dec.chroma_ac = c.chroma_ac;
        dec.nz_chroma = c.nz_chroma;
    }
    let residual = dec.kind == MbKind::I16x16 || dec.cbp_luma != 0 || dec.cbp_chroma != 0;
    dec.qp_delta = delta(ctx.qp, qp_pred, residual);
}

// ---------------------------------------------------------------------------
// P macroblocks
// ---------------------------------------------------------------------------

/// A searched P shape.
#[derive(Clone, Copy)]
struct PCand {
    kind: InterMbKind,
    sub_shape: [SubMbShape; 4],
    mvs: [Mv; 16],
    mvds: [Mv; 16],
    /// List-0 reference index per 8x8.
    refs: [i8; 4],
    est: f32,
}

impl PCand {
    fn fill(&mut self, (x, y, w, h): (usize, usize, usize, usize), mv: Mv, mvd: Mv) {
        for by in y / 4..(y + h) / 4 {
            for bx in x / 4..(x + w) / 4 {
                self.mvs[by * 4 + bx] = mv;
                self.mvds[by * 4 + bx] = mvd;
            }
        }
    }

    fn rects(&self, out: &mut [(usize, usize, usize, usize); 16]) -> usize {
        let d = InterDecision {
            kind: self.kind,
            sub_shape: self.sub_shape,
            ..InterDecision::default()
        };
        d.rects(out)
    }
}

/// The indices of the candidates `shapes` holds, cheapest estimate
/// first (ties in slot order), and how many: the order the comparison
/// codes them in, without a vector allocated per macroblock.
fn ranked<T>(shapes: &[Option<T>; 4], est: impl Fn(&T) -> f32) -> ([usize; 4], usize) {
    let mut idx = [0usize; 4];
    let mut n = 0;
    for (i, s) in shapes.iter().enumerate() {
        if s.is_some() {
            idx[n] = i;
            n += 1;
        }
    }
    let key = |i: usize| est(shapes[i].as_ref().expect("filled"));
    idx[..n].sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    (idx, n)
}

#[inline]
fn sub(a: Mv, b: Mv) -> Mv {
    Mv::new(a.x - b.x, a.y - b.y)
}

/// Decide and code one macroblock of a P picture. See the module docs;
/// `rate` is the writer's trial cost of a candidate in the current
/// entropy state, `qp_pred` the quantiser a `mb_qp_delta` is coded
/// against.
#[allow(clippy::too_many_arguments)]
pub(crate) fn p_mb<S: Sample>(
    an: &mut PicAn<'_, S>,
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    pref: &PRef<S>,
    more: &[&[Recon<S>]],
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    st: &mut MbMotionState,
    nb: &Nb,
    qp_pred: i32,
    rate: &mut dyn FnMut(PMb<'_>) -> f64,
) -> MbChoice<InterDecision> {
    an.prepare(ctx.qp);
    let cfg = an.cfg;
    let (px, py) = (mb_x * 16, mb_y * 16);
    let lam1 = lambda_satd(ctx.qp);
    let lam2 = f64::from(lambda_ssd(ctx.qp));
    let planes2 = [pref.planes, pref.planes];
    st.reset_mb();
    let pmv = st.predict(0, 0, 0, 0, 16, 16);
    let skip_mv = st.skip_mv();
    let skip_dec = InterDecision {
        kind: InterMbKind::PSkip,
        ..InterDecision::default()
    };
    let sy = &src.y[py * src.ys + px..];
    // Each reference's half-sample planes, for the predictions.
    let me_r = |r: i8| -> Option<&MeRef<'_, S>> {
        if r == 0 {
            an.me[0].as_ref()
        } else {
            an.me_more.get(r as usize - 1)
        }
    };
    let predict_r =
        |rec: &mut [Recon<S>], x: usize, y: usize, w: usize, h: usize, mv: Mv, r: i8| {
            let pl = if r == 0 {
                pref.planes
            } else {
                more[r as usize - 1]
            };
            predict_inter_rect(
                ctx,
                rec,
                [pl, pl],
                px + x,
                py + y,
                w,
                h,
                [true, false],
                [mv, Mv::ZERO],
                pref.weighting,
                [me_r(r), None],
            );
        };
    let predict = |rec: &mut [Recon<S>], x: usize, y: usize, w: usize, h: usize, mv: Mv| {
        predict_inter_rect(
            ctx,
            rec,
            planes2,
            px + x,
            py + y,
            w,
            h,
            [true, false],
            [mv, Mv::ZERO],
            pref.weighting,
            [me_r(0), None],
        );
    };

    // Skip, before anything is searched.
    predict(rec, 0, 0, 16, 16, skip_mv);
    if cfg.early_skip {
        let o = rec[0].offset(px as isize, py as isize);
        let sad = (ctx.dist.sad)(sy, src.ys, &rec[0].data[o..], rec[0].stride, 16, 16);
        if sad < early_skip_sad(ctx.qp) {
            // Skip when the prediction's residual quantises to nothing and
            // its error (the reconstruction then being the prediction) is
            // under the ceiling: the error first, it is one SSD.
            let lssd = ssd_luma(ctx, rec, src, mb_x, mb_y) as f32;
            let low = lssd < early_skip_ssd(ctx.qp, cfg.skip_ssd);
            let empty = low
                && (loose_skip(ctx, rec, src, mb_x, mb_y, lssd, cfg.skip_loose)
                    || if let Some(e) =
                        inter_residual_is_empty(ctx, rec, mb_x, mb_y, src.y, src.ys, src.c, src.cs)
                    {
                        e
                    } else {
                        let r = code_inter_mb_residual(
                            ctx,
                            rec,
                            mb_x,
                            mb_y,
                            src.y,
                            src.ys,
                            src.c,
                            src.cs,
                            false,
                            Some(false),
                        );
                        let e = r.cbp_luma == 0 && r.cbp_chroma == 0;
                        if !e {
                            predict(rec, 0, 0, 16, 16, skip_mv);
                        }
                        e
                    });
            if empty {
                st.commit_part(0, 0, 16, 16, [Some(skip_mv), None]);
                return MbChoice::Inter(skip_dec);
            }
        }
    }
    let skip_ssd = ssd_mb(ctx, rec, src, mb_x, mb_y);
    let skip_est = if cfg.rd {
        0.0
    } else {
        let o = rec[0].offset(px as isize, py as isize);
        (ctx.dist.satd)(sy, src.ys, &rec[0].data[o..], rec[0].stride, 16, 16) as f32
    };

    // The searches.
    let me = an.me[0]
        .as_ref()
        .expect("a P picture has a list-0 reference");
    let costs = an.cost(ctx.qp);
    let vr = ctx.motion.vertical_search(ctx.field);
    let mut cands = [Mv::ZERO; 8];
    let mut nc = 0;
    for &c in [skip_mv, Mv::ZERO]
        .iter()
        .chain(nb.cands[0][..nb.ncands[0]].iter())
    {
        if nc < cands.len() {
            cands[nc] = c;
            nc += 1;
        }
    }
    let nref = 1 + more.len();
    let search_r = |r: usize, x: usize, y: usize, w: usize, h: usize, pred: Mv| Search {
        dist: ctx.dist,
        r: if r == 0 { me } else { &an.me_more[r - 1] },
        src: &sy[y * src.ys + x..],
        src_stride: src.ys,
        x: (px + x) as i32,
        y: (py + y) as i32,
        w,
        h,
        pred,
        cost: costs,
        bounds: search_bounds(pref.search, (px + x) as i32, (py + y) as i32, w, h, vr),
        satd_avg: ctx.enc.satd_avg,
        sad_x4: ctx.enc.sad_x4,
        satd_x4: ctx.enc.satd_avg_x4,
        satd_plain_x4: ctx.enc.satd_x4,
    };
    let run_r =
        |r: usize, x: usize, y: usize, w: usize, h: usize, pred: Mv, cands: &[Mv], mc: &MeCfg| {
            search_r(r, x, y, w, h, pred).run(cands, mc)
        };
    // 16x16 against every active reference, each at its own predictor and
    // charged its index (te(v): one bit over two entries, else ue(v)).
    let ref_bits = |r: usize| -> f32 {
        if nref == 1 {
            0.0
        } else if nref == 2 {
            1.0
        } else {
            (2 * (32 - (r as u32 + 1).leading_zeros()) - 1) as f32
        }
    };
    let (mut mv16, mut c16, mut pmv16, mut r16) = (Mv::ZERO, u32::MAX, pmv, 0usize);
    // Each reference's own 16x16 vector and cost, for the partitions.
    let mut mv16r = [Mv::ZERO; 16];
    let mut c16r = [u32::MAX; 16];
    // Intra: estimated cheaply first, analysed only when it might win. (It
    // predicts into the macroblock's samples, which nothing reads before
    // the candidates are predicted again below.)
    let i16 = intra_estimate(ctx, rec, mb_x, mb_y, src, nb.avail);
    let i_est = i16.0;
    // The best whole-sample cost so far, for `refine_ratio`.
    let mut int16 = u32::MAX;
    for r in 0..nref {
        if r > 0 && cfg.ref_lead > 0.0 && c16 as f32 + lam1 >= cfg.ref_lead * i_est {
            break;
        }
        let p = if r == 0 {
            pmv
        } else {
            st.predict(0, r as i8, 0, 0, 16, 16)
        };
        if r > 0 && nc < cands.len() {
            cands[nc] = p;
        }
        let k = if r > 0 { (nc + 1).min(cands.len()) } else { nc };
        let s = search_r(r, 0, 0, 16, 16, p);
        let rb = (lam1 * ref_bits(r)) as u32;
        let (mi, ci) = s.int_search(&cands[..k], &cfg.me);
        let ci = ci + rb;
        let (m, _, c) =
            if r > 0 && cfg.refine_ratio > 0.0 && ci as f32 >= cfg.refine_ratio * int16 as f32 {
                s.refine(mi, &MeCfg::SCORE)
            } else {
                s.refine(mi, &cfg.me)
            };
        int16 = int16.min(ci);
        let c = c + rb;
        if r < mv16r.len() {
            (mv16r[r], c16r[r]) = (m, c);
        }
        if c < c16 {
            (mv16, c16, pmv16, r16) = (m, c, p, r);
        }
    }
    let rr = r16 as i8;
    let mut c16v = PCand {
        kind: InterMbKind::P16x16,
        sub_shape: [SubMbShape::S8x8; 4],
        mvs: [mv16; 16],
        mvds: [sub(mv16, pmv16); 16],
        refs: [rr; 4],
        est: c16 as f32 + lam1,
    };
    c16v.fill((0, 0, 16, 16), mv16, sub(mv16, pmv16));
    let mut shapes: [Option<PCand>; 4] = [Some(c16v), None, None, None];
    if ctx.subparts && !(cfg.part_lead > 0.0 && c16v.est >= cfg.part_lead * i_est) {
        // Each partition chooses its own reference among those whose 16x16
        // search came within a margin of the best one's (a reference far
        // behind at 16x16 rarely wins a part), at its own predictor and
        // charged its index.
        let mut near = [0usize; 16];
        let mut nn = 0;
        for r in 0..nref.min(mv16r.len()) {
            if r == r16 || (c16r[r] as f32) < c16 as f32 * cfg.mixed_refs {
                near[nn] = r;
                nn += 1;
            }
        }
        let near = &near[..nn];
        let part_search = |st: &MbMotionState,
                           (x, y, w, h): (usize, usize, usize, usize),
                           extra: &[Mv]|
         -> (Mv, Mv, u32, i8) {
            let mut best = (Mv::ZERO, Mv::ZERO, u32::MAX, 0i8);
            for &r in near {
                let p = st.predict(0, r as i8, x, y, w, h);
                let mut cands = [Mv::ZERO; 6];
                let mut nc = 0;
                for &c in [mv16r[r], p, Mv::ZERO].iter().chain(extra) {
                    if nc < cands.len() {
                        cands[nc] = c;
                        nc += 1;
                    }
                }
                let (mv, _, c) = run_r(r, x, y, w, h, p, &cands[..nc], &cfg.me_sub);
                let c = c + (lam1 * ref_bits(r)) as u32;
                if c < best.2 {
                    best = (mv, p, c, r as i8);
                }
            }
            best
        };
        // 8x8 first; the two-partition shapes only when it beat 16x16.
        st.reset_mb();
        let mut t = PCand {
            kind: InterMbKind::P8x8,
            est: lam1 * 7.0,
            ..c16v
        };
        for part in 0..4 {
            let (x, y) = ((part & 1) * 8, (part >> 1) * 8);
            let (mv, p, c, r) = part_search(st, (x, y, 8, 8), &[]);
            t.est += c as f32;
            t.fill((x, y, 8, 8), mv, sub(mv, p));
            t.refs[part] = r;
            st.commit_part_ref(x, y, 8, 8, mv, r);
        }
        let c8 = t.est;
        shapes[3] = Some(t);
        if c8 < c16v.est {
            for (i, kind) in [(1, InterMbKind::P16x8), (2, InterMbKind::P8x16)] {
                st.reset_mb();
                let mut c = PCand {
                    kind,
                    est: lam1 * 3.0,
                    ..c16v
                };
                for &(x, y, w, h) in kind.parts() {
                    let m8a = t.mvs[(y / 4) * 4 + x / 4];
                    let m8b = t.mvs[((y + h) / 4 - 1) * 4 + (x + w) / 4 - 1];
                    let (mv, p, cc, r) = part_search(st, (x, y, w, h), &[m8a, m8b]);
                    c.est += cc as f32;
                    c.fill((x, y, w, h), mv, sub(mv, p));
                    for py8 in y / 8..(y + h) / 8 {
                        for px8 in x / 8..(x + w) / 8 {
                            c.refs[py8 * 2 + px8] = r;
                        }
                    }
                    st.commit_part_ref(x, y, w, h, mv, r);
                }
                shapes[i] = Some(c);
            }
        }
    }
    let best_est = shapes
        .iter()
        .flatten()
        .map(|c| c.est)
        .fold(f32::MAX, f32::min);

    if !cfg.rd {
        // Decided on the estimates; only the winner is coded, by the
        // trellis where the picture has one. Skip is not a candidate here:
        // its estimate is the prediction's error before any residual, which
        // a coded candidate's is not, so the comparison would hand skip the
        // macroblocks the residual would have mended. A 16x16 at the skip
        // vector that codes nothing becomes skip below.
        let best = *shapes
            .iter()
            .flatten()
            .min_by(|a, b| a.est.total_cmp(&b.est))
            .expect("16x16 is always searched");
        let tr = an.trellis().filter(|_| !ctx.c444);
        let tctx_store;
        let fctx: &IntraCtx<S> = match tr {
            Some(t) => {
                tctx_store = IntraCtx {
                    trellis: Some(t),
                    ..*ctx
                };
                &tctx_store
            }
            None => ctx,
        };
        let inter = best.est;
        if i_est < inter * cfg.intra_ratio {
            let (idec, modes, e) = intra_mb(
                &cfg,
                ctx,
                rec,
                mb_x,
                mb_y,
                src,
                nb,
                qp_pred,
                tr,
                Some(i16),
                f64::from(inter),
                &mut |_: &MbDecision| 0.0,
            );
            if (e as f32) < inter {
                st.reset_mb();
                return MbChoice::Intra(idec, modes);
            }
        }
        st.reset_mb();
        let mut rects = [(0usize, 0usize, 0usize, 0usize); 16];
        let n = best.rects(&mut rects);
        for &(x, y, w, h) in rects.iter().take(n) {
            let mv = best.mvs[(y / 4) * 4 + x / 4];
            let r = best.refs[crate::h264::cavlc::part_index_of(x, y)];
            st.commit_part_ref(x, y, w, h, mv, r);
            predict_r(rec, x, y, w, h, mv, r);
        }
        let allow8 = ctx.t8x8
            && (best.kind != InterMbKind::P8x8 || best.sub_shape.iter().all(|s| s.count() == 1));
        let force = Some(allow8 && sa8d_prefers_8x8(ctx, rec, px, py, sy, src.ys));
        let r = code_inter_mb_residual(
            fctx, rec, mb_x, mb_y, src.y, src.ys, src.c, src.cs, allow8, force,
        );
        let residual = r.cbp_luma != 0 || r.cbp_chroma != 0;
        let kind = if best.kind == InterMbKind::P16x16
            && !residual
            && best.mvs[0] == skip_mv
            && best.refs[0] == 0
        {
            InterMbKind::PSkip
        } else {
            best.kind
        };
        let dec = InterDecision {
            kind,
            transform_8x8: r.transform_8x8,
            mvd: best.mvds,
            sub_shape: best.sub_shape,
            ref_idx: 0,
            refs: best.refs,
            cbp_luma: r.cbp_luma,
            cbp_chroma: r.cbp_chroma,
            qp_delta: delta(ctx.qp, qp_pred, residual),
            luma: r.luma,
            chroma_dc: r.chroma_dc,
            chroma_ac: r.chroma_ac,
            nz_luma: r.nz_luma,
            nz_chroma: r.nz_chroma,
        };
        if kind != InterMbKind::PSkip && skip_est <= best.est * cfg.skip_rd {
            // Skip near the coded winner: the two priced, as the
            // rate-distortion decision would.
            let jc = ssd_mb(ctx, rec, src, mb_x, mb_y) as f64 + lam2 * rate(PMb::Coded(&dec));
            if (skip_ssd as f64) < jc && (skip_ssd as f64) + lam2 * rate(PMb::Skip(&skip_dec)) < jc
            {
                st.reset_mb();
                st.commit_part(0, 0, 16, 16, [Some(skip_mv), None]);
                predict(rec, 0, 0, 16, 16, skip_mv);
                return MbChoice::Inter(skip_dec);
            }
        }
        return MbChoice::Inter(dec);
    }

    // The comparison, in coded form (by the trellis where it decides).
    let rctx_store;
    let rctx: &IntraCtx<S> = match an.trellis().filter(|_| cfg.trellis_rd && !ctx.c444) {
        Some(t) => {
            rctx_store = IntraCtx {
                trellis: Some(t),
                ..*ctx
            };
            &rctx_store
        }
        None => ctx,
    };
    let mut best_j = skip_ssd as f64 + lam2 * rate(PMb::Skip(&skip_dec));
    let mut best: MbChoice<InterDecision> = MbChoice::Inter(skip_dec);
    let mut best_pix = MbPix::new();
    let mut best_st = *st;
    best_st.reset_mb();
    best_st.commit_part(0, 0, 16, 16, [Some(skip_mv), None]);
    // Skip's samples are the prediction; re-made at the end if it wins.
    let mut skip_won = true;

    let mut pred_pix = MbPix::new();
    let mut best_pred = MbPix::new();
    let mut best_t8 = (false, false);
    let (order, n_order) = ranked(&shapes, |c| c.est);
    let order = order[..n_order]
        .iter()
        .map(|&i| shapes[i].as_ref().expect("ranked"));
    // Far behind Intra_16x16's estimate, no inter candidate is coded: intra
    // or skip wins.
    let inter_rd = if cfg.rd_lead > 0.0 && best_est >= cfg.rd_lead * i_est {
        0
    } else {
        cfg.rd_max
    };
    for cand in order.take(inter_rd) {
        if cand.est > best_est * cfg.rd_ratio {
            continue;
        }
        st.reset_mb();
        let mut rects = [(0usize, 0usize, 0usize, 0usize); 16];
        let n = cand.rects(&mut rects);
        for &(x, y, w, h) in rects.iter().take(n) {
            let mv = cand.mvs[(y / 4) * 4 + x / 4];
            let r = cand.refs[crate::h264::cavlc::part_index_of(x, y)];
            st.commit_part_ref(x, y, w, h, mv, r);
            predict_r(rec, x, y, w, h, mv, r);
        }
        let allow8 = ctx.t8x8
            && (cand.kind != InterMbKind::P8x8 || cand.sub_shape.iter().all(|s| s.count() == 1));
        let tries: &[bool] = if allow8 { &[false, true] } else { &[false] };
        pred_pix.save(ctx, rec, mb_x, mb_y);
        let mut first: Option<([[i16; 16]; 2], [[[i16; 16]; 16]; 2], [[u8; 16]; 2], u8)> = None;
        for (k, &t8) in tries.iter().enumerate() {
            if k > 0 {
                if ctx.c444 {
                    pred_pix.restore(ctx, rec, mb_x, mb_y);
                } else if first.is_none() {
                    break;
                } else {
                    // The second transform: luma again, the chroma kept.
                    pred_pix.restore_luma(rec, mb_x, mb_y);
                }
            }
            let mut r = code_inter_mb_residual_parts(
                rctx,
                rec,
                mb_x,
                mb_y,
                src.y,
                src.ys,
                src.c,
                src.cs,
                allow8,
                Some(t8),
                k == 0 || ctx.c444,
            );
            if k > 0 && !ctx.c444 {
                if let Some((dc, ac, nz, cbp)) = first {
                    (r.chroma_dc, r.chroma_ac, r.nz_chroma, r.cbp_chroma) = (dc, ac, nz, cbp);
                }
            } else if k == 0 {
                first = Some((r.chroma_dc, r.chroma_ac, r.nz_chroma, r.cbp_chroma));
                if allow8 && r.cbp_luma == 0 && !ctx.c444 {
                    // Nothing survived the 4x4 transform; the 8x8 one
                    // would code (almost always) the same nothing.
                    first = None;
                }
            }
            if t8 && r.cbp_luma == 0 {
                continue; // the same macroblock as the 4x4 one
            }
            let residual = r.cbp_luma != 0 || r.cbp_chroma != 0;
            if cand.kind == InterMbKind::P16x16
                && !residual
                && cand.mvs[0] == skip_mv
                && cand.refs[0] == 0
            {
                continue; // skip, at a higher price
            }
            let dec = InterDecision {
                kind: cand.kind,
                transform_8x8: r.transform_8x8,
                mvd: cand.mvds,
                sub_shape: cand.sub_shape,
                ref_idx: 0,
                refs: cand.refs,
                cbp_luma: r.cbp_luma,
                cbp_chroma: r.cbp_chroma,
                qp_delta: delta(ctx.qp, qp_pred, residual),
                luma: r.luma,
                chroma_dc: r.chroma_dc,
                chroma_ac: r.chroma_ac,
                nz_luma: r.nz_luma,
                nz_chroma: r.nz_chroma,
            };
            let ssd = ssd_mb(ctx, rec, src, mb_x, mb_y) as f64;
            if ssd >= best_j {
                continue; // cannot win: rate is never negative
            }
            let j = ssd + lam2 * rate(PMb::Coded(&dec));
            if j < best_j {
                best_j = j;
                best = MbChoice::Inter(dec);
                best_pix.save(ctx, rec, mb_x, mb_y);
                best_pred.clone_from(&pred_pix);
                best_t8 = (allow8, t8);
                best_st = *st;
                skip_won = false;
            }
        }
    }

    if i_est < best_est * cfg.intra_ratio {
        let (idec, modes, j) = intra_mb(
            &cfg,
            rctx,
            rec,
            mb_x,
            mb_y,
            src,
            nb,
            qp_pred,
            None,
            Some(i16),
            best_j,
            &mut |d: &MbDecision| rate(PMb::Intra(d)),
        );
        // `j` prices luma distortion only; chroma's must join it to be
        // compared with the inter costs.
        let j =
            j + (ssd_mb(ctx, rec, src, mb_x, mb_y) - ssd_luma(ctx, rec, src, mb_x, mb_y)) as f64;
        if j < best_j {
            st.reset_mb();
            let mut idec = idec;
            if let Some(t) = an.trellis().filter(|_| !ctx.c444 && !cfg.trellis_rd) {
                let tctx = IntraCtx {
                    trellis: Some(t),
                    ..*ctx
                };
                requant_intra(&tctx, rec, mb_x, mb_y, src, nb, &mut idec, &modes, qp_pred);
            }
            return MbChoice::Intra(idec, modes);
        }
    }

    *st = best_st;
    if skip_won {
        predict(rec, 0, 0, 16, 16, skip_mv);
        return best;
    }
    if let (Some(t), MbChoice::Inter(dec)) = (
        an.trellis().filter(|_| !ctx.c444 && !cfg.trellis_rd),
        &mut best,
    ) {
        // The winner's residual again, by the trellis, from its prediction.
        best_pred.restore(ctx, rec, mb_x, mb_y);
        let tctx = IntraCtx {
            trellis: Some(t),
            ..*ctx
        };
        let r = code_inter_mb_residual(
            &tctx,
            rec,
            mb_x,
            mb_y,
            src.y,
            src.ys,
            src.c,
            src.cs,
            best_t8.0,
            Some(best_t8.1),
        );
        let residual = r.cbp_luma != 0 || r.cbp_chroma != 0;
        dec.transform_8x8 = r.transform_8x8;
        dec.cbp_luma = r.cbp_luma;
        dec.cbp_chroma = r.cbp_chroma;
        dec.luma = r.luma;
        dec.nz_luma = r.nz_luma;
        dec.chroma_dc = r.chroma_dc;
        dec.chroma_ac = r.chroma_ac;
        dec.nz_chroma = r.nz_chroma;
        dec.qp_delta = delta(ctx.qp, qp_pred, residual);
        if dec.kind == InterMbKind::P16x16
            && !residual
            && st.motion()[0][0].mv == skip_mv
            && dec.refs[0] == 0
        {
            // Nothing left to say: the macroblock is P_Skip.
            dec.kind = InterMbKind::PSkip;
        }
    } else {
        best_pix.restore(ctx, rec, mb_x, mb_y);
    }
    best
}

// ---------------------------------------------------------------------------
// B macroblocks
// ---------------------------------------------------------------------------

const DIRS: [u8; 3] = [PRED_L0, PRED_L1, PRED_BI];

fn lists(dir: u8) -> [bool; 2] {
    [dir & PRED_L0 != 0, dir & PRED_L1 != 0]
}

/// A searched B shape.
#[derive(Clone, Copy)]
struct BCand {
    kind: BMbKind,
    dir: [u8; 4],
    sub_shape: [SubMbShape; 4],
    mv: [[Mv; 2]; 16],
    mvd: [[Mv; 16]; 2],
    /// Reference index per 8x8 partition per list, where it uses the list.
    rf: [[i8; 2]; 4],
    est: f32,
}

impl BCand {
    fn new(kind: BMbKind) -> Self {
        BCand {
            kind,
            dir: [PRED_L0; 4],
            sub_shape: [SubMbShape::S8x8; 4],
            mv: [[Mv::ZERO; 2]; 16],
            mvd: [[Mv::ZERO; 16]; 2],
            rf: [[0; 2]; 4],
            est: 0.0,
        }
    }

    fn fill(
        &mut self,
        (x, y, w, h): (usize, usize, usize, usize),
        dir: u8,
        mv: [Mv; 2],
        mvd: [Mv; 2],
        rf: [i8; 2],
    ) {
        let used = lists(dir);
        for by in y / 4..(y + h) / 4 {
            for bx in x / 4..(x + w) / 4 {
                let b = by * 4 + bx;
                self.mv[b] = mv;
                for l in 0..2 {
                    self.mvd[l][b] = if used[l] { mvd[l] } else { Mv::ZERO };
                }
            }
        }
        for py in y / 8..(y + h).div_ceil(8) {
            for px in x / 8..(x + w).div_ceil(8) {
                self.dir[py * 2 + px] = dir;
                self.rf[py * 2 + px] = rf;
            }
        }
    }

    fn decision(&self) -> BDecision {
        let mut d = BDecision {
            kind: self.kind,
            dir: self.dir,
            sub_shape: self.sub_shape,
            mv: self.mv,
            mvd: self.mvd,
            ..BDecision::default()
        };
        for part in 0..4 {
            let u = d.used(part);
            let r = self.rf[part];
            d.ref_idx[part] = [if u[0] { r[0] } else { -1 }, if u[1] { r[1] } else { -1 }];
        }
        d
    }
}

/// Bits charged to a B macroblock's list reference past index 0 beyond
/// its index's own: the choice is made on the 16x16 estimate and binds
/// every partition, and moves the neighbours' vector predictions off the
/// index they mostly use (medium: 0 bits +0.09 %, 3 bits +0.02 %, 8 bits
/// +0.03 % BD-rate, list 0 in every B picture).
const B_REF_BIAS: f32 = 3.0;

/// The bits of reference index `r` among `n` active ones: te(v) — none
/// for one reference, one for two, ue(v) beyond.
fn ref_bits(r: i8, n: usize) -> f32 {
    match n {
        0 | 1 => 0.0,
        2 => 1.0,
        _ => (2 * (32 - (r as u32 + 1).leading_zeros()) - 1) as f32,
    }
}

/// The bins a B `mb_type` costs, roughly (Table 9-37's binarisation).
fn b_type_bits(kind: BMbKind, dirs: (u8, u8)) -> f32 {
    match kind {
        BMbKind::BDirect16 => 1.0,
        BMbKind::B16 => {
            if dirs.0 == PRED_BI {
                5.0
            } else {
                3.0
            }
        }
        _ => 6.0,
    }
}

/// Decide and code one macroblock of a B picture; see [`p_mb`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn b_mb<S: Sample>(
    an: &mut PicAn<'_, S>,
    ctx: &IntraCtx<S>,
    rec: &mut [Recon<S>],
    refs: &BRefs<S>,
    mb_x: usize,
    mb_y: usize,
    src: &SrcMb<S>,
    st: &mut MbMotionState,
    col: &Colocated,
    addr: usize,
    nb: &Nb,
    qp_pred: i32,
    rate: &mut dyn FnMut(BMb<'_>) -> f64,
) -> MbChoice<BDecision> {
    an.prepare(ctx.qp);
    let cfg = an.cfg;
    let (px, py) = (mb_x * 16, mb_y * 16);
    let lam1 = lambda_satd(ctx.qp);
    let lam2 = f64::from(lambda_ssd(ctx.qp)) * B_LAMBDA_SCALE;
    let sy = &src.y[py * src.ys + px..];
    st.reset_mb();
    let (dref, dmv) = spatial_direct(st, col, addr, false, col.map.cur_parity);
    let dused = [dref[0] >= 0, dref[1] >= 0];
    let ddir = u8::from(dused[0]) * PRED_L0 + u8::from(dused[1]) * PRED_L1;
    let mut direct = BCand::new(BMbKind::BDirect16);
    for part in 0..4 {
        let r = ((part & 1) * 8, (part >> 1) * 8, 8, 8);
        direct.fill(r, ddir, dmv[part], [Mv::ZERO; 2], dref);
    }
    // Each list's search planes at reference index `r`.
    let me_b_more = &an.me_b_more;
    let me0 = [an.me[0].as_ref(), an.me[1].as_ref()];
    let me_at = |l: usize, r: i8| -> &MeRef<'_, S> {
        if r <= 0 {
            me0[l].expect("both lists searched")
        } else {
            &me_b_more[l][r as usize - 1]
        }
    };
    let costs = an.cost(ctx.qp);

    // Luma SATD of a rectangle under `dir` at `mv`: through the planes
    // where the prediction is plain, the decoder's kernels where weighted.
    // The two lists' quarter-sample buffers live across calls (a call
    // writes what it reads), not zeroed afresh by each.
    let bufs = std::cell::RefCell::new([[S::default(); 256]; 2]);
    let satd =
        |(x, y, w, h): (usize, usize, usize, usize), dir: u8, mv: [Mv; 2], rf: [i8; 2]| -> u32 {
            let used = lists(dir);
            let wt = refs.weighting_for(used);
            let s = &sy[y * src.ys + x..];
            // The planes hold every vector a search can reach from this block;
            // a derived one (direct's) may lie outside, and goes through the
            // decoder's clamped kernels instead.
            let (ax, ay) = ((px + x) as i32, (py + y) as i32);
            let inside = |l: usize| {
                let (lx, hx, ly, hy) = search_bounds(refs.search[l], ax, ay, w, h, i32::MAX);
                let (mx, my) = (i32::from(mv[l].x) >> 2, i32::from(mv[l].y) >> 2);
                !used[l] || (mx >= lx && mx < hx && my >= ly && my < hy)
            };
            if matches!(wt, Weighting::Default) && inside(0) && inside(1) {
                let mut bufs = bufs.borrow_mut();
                let [b0, b1] = &mut *bufs;
                if used[0] && used[1] {
                    let (p0, s0) = me_at(0, rf[0]).pred(ax, ay, mv[0], w, h, b0);
                    let (p1, s1) = me_at(1, rf[1]).pred(ax, ay, mv[1], w, h, b1);
                    // The average and its SATD in one pass where the CPU
                    // has the fused kernel (its definition is this pair).
                    if let Some(f) = ctx.enc.satd_avg
                        && S::BYTES == 1
                    {
                        // SAFETY: a one-byte `Sample` is `u8`.
                        let as8 = |v: &[S]| unsafe {
                            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len())
                        };
                        return f(as8(s), src.ys, as8(p0), s0, as8(p1), s1, w, h);
                    }
                    let mut avg = [S::default(); 256];
                    avg_into(&mut avg, 16, p0, s0, p1, s1, w, h);
                    return (ctx.dist.satd)(s, src.ys, &avg, 16, w, h);
                }
                let l = usize::from(!used[0]);
                let (p, ps) = me_at(l, rf[l]).pred(ax, ay, mv[l], w, h, b0);
                return (ctx.dist.satd)(s, src.ys, p, ps, w, h);
            }
            rect_satd_under(
                ctx,
                refs,
                (px + x) as i32,
                (py + y) as i32,
                w,
                h,
                s,
                src.ys,
                used,
                mv,
                wt,
                rf,
            )
        };
    let predict_cand = |rec: &mut [Recon<S>], st: &mut MbMotionState, c: &BCand| {
        st.reset_mb();
        let mut rects = [(0usize, 0usize, 0usize, 0usize); 16];
        let d = c.decision();
        let n = d.rects(&mut rects);
        for &(x, y, w, h) in rects.iter().take(n) {
            let part = crate::h264::cavlc::part_index_of(x, y);
            let used = d.used(part);
            let rf = c.rf[part];
            let mv = c.mv[(y / 4) * 4 + x / 4];
            st.commit_part_b(
                x,
                y,
                w,
                h,
                [used[0].then_some(mv[0]), used[1].then_some(mv[1])],
                rf,
                refs.ids_at(rf),
            );
            predict_inter_rect(
                ctx,
                rec,
                refs.planes_at(rf),
                px + x,
                py + y,
                w,
                h,
                used,
                mv,
                refs.weighting_for(used),
                [
                    used[0].then(|| me_at(0, rf[0])),
                    used[1].then(|| me_at(1, rf[1])),
                ],
            );
        }
    };

    // Direct, and B_Skip straight away when its prediction leaves nothing.
    let mut dsatd = 0u32;
    for part in 0..4 {
        let r = ((part & 1) * 8, (part >> 1) * 8, 8, 8);
        dsatd += satd(r, ddir, dmv[part], dref);
    }
    direct.est = dsatd as f32 + lam1;
    predict_cand(rec, st, &direct);
    let skip_dec = BDecision {
        kind: BMbKind::BSkip,
        ..direct.decision()
    };
    let direct_st = *st;
    if cfg.early_skip {
        let o = rec[0].offset(px as isize, py as isize);
        let sad = (ctx.dist.sad)(sy, src.ys, &rec[0].data[o..], rec[0].stride, 16, 16);
        if sad < early_skip_sad(ctx.qp) {
            // As for P_Skip: the error first, then whether anything
            // survives quantisation.
            let lssd = ssd_luma(ctx, rec, src, mb_x, mb_y) as f32;
            let low = lssd < early_skip_ssd(ctx.qp, cfg.skip_ssd);
            let empty = low
                && (loose_skip(ctx, rec, src, mb_x, mb_y, lssd, cfg.skip_loose)
                    || if let Some(e) =
                        inter_residual_is_empty(ctx, rec, mb_x, mb_y, src.y, src.ys, src.c, src.cs)
                    {
                        e
                    } else {
                        let r = code_inter_mb_residual(
                            ctx,
                            rec,
                            mb_x,
                            mb_y,
                            src.y,
                            src.ys,
                            src.c,
                            src.cs,
                            false,
                            Some(false),
                        );
                        let e = r.cbp_luma == 0 && r.cbp_chroma == 0;
                        if !e {
                            predict_cand(rec, st, &direct);
                        }
                        e
                    });
            if empty {
                return MbChoice::Inter(skip_dec);
            }
        }
    }
    let skip_ssd = ssd_mb(ctx, rec, src, mb_x, mb_y);

    // 16x16 per list, then the pair.
    let vr = ctx.motion.vertical_search(ctx.field);
    let searcher = |l: usize, rf: i8, x: usize, y: usize, w: usize, h: usize, pred: Mv| Search {
        dist: ctx.dist,
        r: me_at(l, rf),
        src: &sy[y * src.ys + x..],
        src_stride: src.ys,
        x: (px + x) as i32,
        y: (py + y) as i32,
        w,
        h,
        pred,
        cost: costs,
        bounds: search_bounds(refs.search[l], (px + x) as i32, (py + y) as i32, w, h, vr),
        satd_avg: ctx.enc.satd_avg,
        sad_x4: ctx.enc.sad_x4,
        satd_x4: ctx.enc.satd_avg_x4,
        satd_plain_x4: ctx.enc.satd_x4,
    };
    let search = |l: usize,
                  rf: i8,
                  x: usize,
                  y: usize,
                  w: usize,
                  h: usize,
                  pred: Mv,
                  cands: &[Mv],
                  mc: &MeCfg| { searcher(l, rf, x, y, w, h, pred).run(cands, mc) };
    // List `l`'s 16x16 at reference `r` from predictor `p`; `m16` holds
    // list 0's result by the time list 1 is searched.
    let search16 = |l: usize, r: i8, p: Mv, m16: &[Mv; 2], gate: f32| -> (Mv, u32, u32) {
        let mut cands = [Mv::ZERO; 9];
        let mut nc = 0;
        // List 1 also starts from list 0's vector mirrored: an object in
        // steady motion sits at opposite displacements in the two
        // anchors of a B picture between them.
        let mirror = if l == 1 {
            Mv::new(-m16[0].x, -m16[0].y)
        } else {
            p
        };
        for &c in [p, dmv[0][l], Mv::ZERO, mirror]
            .iter()
            .chain(nb.cands[l][..nb.ncands[l]].iter())
        {
            if nc < cands.len() {
                cands[nc] = c;
                nc += 1;
            }
        }
        let s = searcher(l, r, 0, 0, 16, 16, p);
        let (mi, ci) = s.int_search(&cands[..nc], &cfg.me);
        let (mv, _, c) = s.refine(
            mi,
            if ci as f32 >= gate {
                &MeCfg::SCORE
            } else {
                &cfg.me
            },
        );
        (mv, c, ci)
    };
    st.reset_mb();
    // Each list's 16x16 searched at every active reference; the best one
    // (its index's bits included) is the macroblock's for that list, and
    // every explicit partition predicts from it.
    let mut br = [0i8; 2];
    let mut pmv = [Mv::ZERO; 2];
    let mut m16 = [Mv::ZERO; 2];
    let mut c16 = [0u32; 2];
    for l in 0..2 {
        let n = refs.more.count(l);
        let mut best = (u32::MAX, 0i8, Mv::ZERO, Mv::ZERO);
        // The best whole-sample cost so far, for `refine_ratio`.
        let mut int16 = u32::MAX;
        for r in 0..n as i8 {
            let p = st.predict(l, r, 0, 0, 16, 16);
            let rb = (lam1 * (ref_bits(r, n) + if r > 0 { B_REF_BIAS } else { 0.0 })) as u32;
            // The whole-sample cost at which this reference is not refined
            // (its own bits come off it: they are added to the search's).
            let gate = if r > 0 && cfg.refine_ratio > 0.0 {
                cfg.refine_ratio * int16 as f32 - rb as f32
            } else {
                f32::INFINITY
            };
            let (mv, c, ci) = search16(l, r, p, &m16, gate);
            int16 = int16.min(ci + rb);
            let c = c + rb;
            if c < best.0 {
                best = (c, r, mv, p);
            }
        }
        (c16[l], br[l], m16[l], pmv[l]) = best;
    }
    let mvd16 = [sub(m16[0], pmv[0]), sub(m16[1], pmv[1])];
    // A pair, refined jointly: each list's vector a quarter sample
    // around, the other held, scored as the average they make.
    // `limit`: a pair whose start already costs more is left as it is.
    let bi_refine =
        |r: (usize, usize, usize, usize), m: [Mv; 2], p: [Mv; 2], limit: u32| -> ([Mv; 2], u32) {
            let mut mbi = m;
            let mut bi_cost =
                satd(r, PRED_BI, mbi, br) + costs.of(mbi[0], p[0]) + costs.of(mbi[1], p[1]);
            let rounds = if bi_cost > limit { 0 } else { cfg.bi_refine };
            // The diamond's four, or the square's eight.
            let npts = if cfg.bi_diamond { 4 } else { 8 };
            let (x, y, w, h) = r;
            let (ax, ay) = ((px + x) as i32, (py + y) as i32);
            // A list's vector reads inside its search planes (see `satd`).
            let inside = |l: usize, mv: Mv| {
                let (lx, hx, ly, hy) = search_bounds(refs.search[l], ax, ay, w, h, i32::MAX);
                let (mx, my) = (i32::from(mv.x) >> 2, i32::from(mv.y) >> 2);
                mx >= lx && mx < hx && my >= ly && my < hy
            };
            let plain = matches!(refs.weighting_for([true, true]), Weighting::Default);
            let fast = ctx.enc.satd_bi_x4.filter(|_| S::BYTES == 1 && plain);
            let mut held_buf = [S::default(); 256];
            for _ in 0..rounds {
                let before = mbi;
                for l in 0..2 {
                    let c = mbi[l];
                    // The ring around list `l`'s vector, the other list's
                    // held: scored together (four at a time against the
                    // held list's prediction, made once, where the kernel
                    // and the planes allow), then taken in order where
                    // strictly cheaper, as one at a time would (a point
                    // whose rate alone reaches the best cost cannot win,
                    // scored or not).
                    let mut ms = [mbi; 8];
                    for (k, &(dx, dy)) in [
                        (0, -1),
                        (-1, 0),
                        (1, 0),
                        (0, 1),
                        (-1, -1),
                        (1, -1),
                        (-1, 1),
                        (1, 1),
                    ][..npts]
                        .iter()
                        .enumerate()
                    {
                        ms[k][l] = Mv::new(c.x + dx, c.y + dy);
                    }
                    let hl = 1 - l;
                    let mut sc = [0u32; 8];
                    match fast {
                        Some(f)
                            if inside(hl, mbi[hl])
                                && ms[..npts].iter().all(|m| inside(l, m[l])) =>
                        {
                            let (hp, hs) =
                                me_at(hl, br[hl]).pred(ax, ay, mbi[hl], w, h, &mut held_buf);
                            let mr = me_at(l, br[l]);
                            let rs = mr.g.stride;
                            // SAFETY: a one-byte `Sample` is `u8`.
                            let as8 = |v: &[S]| unsafe {
                                std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len())
                            };
                            let pair = |k: usize| {
                                let (a, b) = mr.pair(ax, ay, ms[k.min(npts - 1)][l]);
                                (as8(a), as8(b))
                            };
                            let s8 = as8(&sy[y * src.ys + x..]);
                            let h8 = as8(hp);
                            let mut k = 0;
                            while k < npts {
                                let d = f(
                                    s8,
                                    src.ys,
                                    [pair(k), pair(k + 1), pair(k + 2), pair(k + 3)],
                                    rs,
                                    h8,
                                    hs,
                                    w,
                                    h,
                                );
                                sc[k..k + 4].copy_from_slice(&d);
                                k += 4;
                            }
                        }
                        _ => {
                            for k in 0..npts {
                                sc[k] = satd(r, PRED_BI, ms[k], br);
                            }
                        }
                    }
                    for (m, &s) in ms[..npts].iter().zip(&sc[..npts]) {
                        let rc = costs.of(m[0], p[0]) + costs.of(m[1], p[1]);
                        if rc >= bi_cost {
                            continue;
                        }
                        if s + rc < bi_cost {
                            bi_cost = s + rc;
                            mbi = *m;
                        }
                    }
                }
                if mbi == before {
                    break;
                }
            }
            (mbi, bi_cost)
        };
    let bi_limit = if cfg.bi_ratio > 0.0 {
        (c16[0].min(c16[1]) as f32 * cfg.bi_ratio) as u32
    } else {
        u32::MAX
    };
    let (mbi, bi_cost) = bi_refine((0, 0, 16, 16), m16, pmv, bi_limit);
    let mvdbi = [sub(mbi[0], pmv[0]), sub(mbi[1], pmv[1])];
    let mut best16 = BCand::new(BMbKind::B16);
    let mut b16_est = f32::MAX;
    for dir in DIRS {
        let used = lists(dir);
        let est = if dir == PRED_BI {
            bi_cost as f32
        } else {
            let l = usize::from(!used[0]);
            c16[l] as f32
        } + lam1 * b_type_bits(BMbKind::B16, (dir, dir));
        if est < b16_est {
            b16_est = est;
            best16 = BCand::new(BMbKind::B16);
            if dir == PRED_BI {
                best16.fill((0, 0, 16, 16), dir, mbi, mvdbi, br);
            } else {
                best16.fill((0, 0, 16, 16), dir, m16, mvd16, br);
            }
            best16.est = est;
        }
    }
    let mut shapes: [Option<BCand>; 4] = [Some(direct), Some(best16), None, None];

    // Partitions pay where the macroblock's quadrants want different
    // predictions. Mixing the 16x16 candidates per quadrant, unsearched,
    // says cheaply whether they do: when the mix does not come within
    // `b_part_gate` of the best whole-macroblock estimate, the searches
    // are skipped (medium at 1.02: 5 % fewer instructions for +0.01 %
    // BD-rate; 1.0: 9 % for +0.15 %).
    let parts_worth = cfg.b_part_gate == 0.0 || {
        let mut q = lam1 * 6.0;
        for part in 0..4 {
            let r = ((part & 1) * 8, (part >> 1) * 8, 8, 8);
            let a = satd(r, PRED_L0, m16, br) as f32 + lam1 * 3.0;
            let b = satd(r, PRED_L1, m16, br) as f32 + lam1 * 3.0;
            let c = satd(r, PRED_BI, mbi, br) as f32 + lam1 * 5.0;
            let d = satd(r, ddir, dmv[part], dref) as f32 + lam1;
            q += a.min(b).min(c).min(d);
        }
        q < cfg.b_part_gate * b16_est.min(direct.est)
    };
    if ctx.subparts && parts_worth {
        // B_8x8: per 8x8, direct or one direction at 8x8.
        st.reset_mb();
        let mut t = BCand::new(BMbKind::B8x8);
        t.est = lam1 * 6.0;
        for part in 0..4 {
            let r = ((part & 1) * 8, (part >> 1) * 8, 8, 8);
            let (x, y, w, h) = r;
            let mut bestp = (
                satd(r, ddir, dmv[part], dref) as f32 + lam1,
                SubMbShape::Direct,
                ddir,
                dmv[part],
                [Mv::ZERO; 2],
            );
            let p = [
                st.predict(0, br[0], x, y, w, h),
                st.predict(1, br[1], x, y, w, h),
            ];
            let mut m = [Mv::ZERO; 2];
            let mut c = [0u32; 2];
            for l in 0..2 {
                let (mv, _, cc) = search(
                    l,
                    br[l],
                    x,
                    y,
                    w,
                    h,
                    p[l],
                    &[m16[l], p[l], dmv[part][l]],
                    &cfg.me_sub,
                );
                m[l] = mv;
                c[l] = cc;
            }
            let (mb, cb) = bi_refine(r, m, p, (c[0].min(c[1]) as f32 * cfg.bi_part_ratio) as u32);
            for dir in DIRS {
                let est = match dir {
                    PRED_L0 => c[0] as f32,
                    PRED_L1 => c[1] as f32,
                    _ => cb as f32,
                } + lam1 * if dir == PRED_BI { 5.0 } else { 3.0 };
                if est < bestp.0 {
                    let mm = if dir == PRED_BI { mb } else { m };
                    bestp = (
                        est,
                        SubMbShape::S8x8,
                        dir,
                        mm,
                        [sub(mm[0], p[0]), sub(mm[1], p[1])],
                    );
                }
            }
            let (est, shape, dir, mv, mvd) = bestp;
            t.est += est;
            t.sub_shape[part] = shape;
            let rf = if shape == SubMbShape::Direct {
                dref
            } else {
                br
            };
            t.fill(r, dir, mv, mvd, rf);
            let used = lists(dir);
            st.commit_part_b(
                x,
                y,
                w,
                h,
                [used[0].then_some(mv[0]), used[1].then_some(mv[1])],
                rf,
                refs.ids_at(rf),
            );
        }
        let c8 = t.est;
        // A B_8x8 of four direct sub-macroblocks is B_Direct_16x16 at a
        // higher price.
        if t.sub_shape.iter().any(|&s| s != SubMbShape::Direct) {
            shapes[2] = Some(t);
        }
        if c8 < b16_est {
            for kind in [BMbKind::B16x8, BMbKind::B8x16] {
                st.reset_mb();
                let mut c = BCand::new(kind);
                c.est = lam1 * 6.0;
                for &(x, y, w, h) in mb_partitions(kind.dec_kind()) {
                    let p = [
                        st.predict(0, br[0], x, y, w, h),
                        st.predict(1, br[1], x, y, w, h),
                    ];
                    let mut m = [Mv::ZERO; 2];
                    let mut cc = [0u32; 2];
                    for l in 0..2 {
                        let a = t.mv[(y / 4) * 4 + x / 4][l];
                        let b = t.mv[((y + h) / 4 - 1) * 4 + (x + w) / 4 - 1][l];
                        let (mv, _, k) = search(
                            l,
                            br[l],
                            x,
                            y,
                            w,
                            h,
                            p[l],
                            &[a, b, m16[l], p[l]],
                            &cfg.me_sub,
                        );
                        m[l] = mv;
                        cc[l] = k;
                    }
                    let mut bp = (f32::MAX, PRED_L0);
                    let (mb, cb) = bi_refine(
                        (x, y, w, h),
                        m,
                        p,
                        (cc[0].min(cc[1]) as f32 * cfg.bi_part_ratio) as u32,
                    );
                    for dir in DIRS {
                        let e = match dir {
                            PRED_L0 => cc[0] as f32,
                            PRED_L1 => cc[1] as f32,
                            _ => cb as f32,
                        };
                        if e < bp.0 {
                            bp = (e, dir);
                        }
                    }
                    let m = if bp.1 == PRED_BI { mb } else { m };
                    c.est += bp.0;
                    c.fill(
                        (x, y, w, h),
                        bp.1,
                        m,
                        [sub(m[0], p[0]), sub(m[1], p[1])],
                        br,
                    );
                    let used = lists(bp.1);
                    st.commit_part_b(
                        x,
                        y,
                        w,
                        h,
                        [used[0].then_some(m[0]), used[1].then_some(m[1])],
                        br,
                        refs.ids_at(br),
                    );
                }
                let slot = if kind == BMbKind::B16x8 { 3 } else { 2 };
                if shapes[slot].is_none_or(|s| c.est < s.est) {
                    shapes[slot] = Some(c);
                }
            }
        }
    }
    let best_est = shapes
        .iter()
        .flatten()
        .map(|c| c.est)
        .fold(f32::MAX, f32::min);
    let i16 = intra_estimate(ctx, rec, mb_x, mb_y, src, nb.avail);
    let i_est = i16.0;

    if !cfg.rd {
        let best = *shapes
            .iter()
            .flatten()
            .min_by(|a, b| a.est.total_cmp(&b.est))
            .expect("direct is always a candidate");
        let tr = an.trellis().filter(|_| !ctx.c444);
        let tctx_store;
        let fctx: &IntraCtx<S> = match tr {
            Some(t) => {
                tctx_store = IntraCtx {
                    trellis: Some(t),
                    ..*ctx
                };
                &tctx_store
            }
            None => ctx,
        };
        if i_est < best.est * cfg.b_intra_ratio {
            let (idec, modes, e) = intra_mb(
                &cfg,
                ctx,
                rec,
                mb_x,
                mb_y,
                src,
                nb,
                qp_pred,
                tr,
                Some(i16),
                f64::from(best.est),
                &mut |_: &MbDecision| 0.0,
            );
            if (e as f32) < best.est {
                st.reset_mb();
                return MbChoice::Intra(idec, modes);
            }
        }
        predict_cand(rec, st, &best);
        let d0 = best.decision();
        let allow8 = ctx.t8x8 && d0.no_sub_mb_part_less_than_8x8();
        let force = Some(allow8 && sa8d_prefers_8x8(ctx, rec, px, py, sy, src.ys));
        let r = code_inter_mb_residual(
            fctx, rec, mb_x, mb_y, src.y, src.ys, src.c, src.cs, allow8, force,
        );
        let residual = r.cbp_luma != 0 || r.cbp_chroma != 0;
        let kind = if best.kind == BMbKind::BDirect16 && !residual {
            BMbKind::BSkip
        } else {
            best.kind
        };
        let dec = BDecision {
            kind,
            transform_8x8: r.transform_8x8,
            cbp_luma: r.cbp_luma,
            cbp_chroma: r.cbp_chroma,
            qp_delta: delta(ctx.qp, qp_pred, residual),
            luma: r.luma,
            chroma_dc: r.chroma_dc,
            chroma_ac: r.chroma_ac,
            nz_luma: r.nz_luma,
            nz_chroma: r.nz_chroma,
            ..d0
        };
        if kind != BMbKind::BSkip && direct.est <= best.est * cfg.skip_rd {
            let mb = if kind == BMbKind::BDirect16 {
                BMb::Direct(&dec)
            } else {
                BMb::Explicit(&dec)
            };
            let jc = ssd_mb(ctx, rec, src, mb_x, mb_y) as f64 + lam2 * rate(mb);
            if (skip_ssd as f64) < jc && (skip_ssd as f64) + lam2 * rate(BMb::Skip(&skip_dec)) < jc
            {
                predict_cand(rec, st, &direct);
                return MbChoice::Inter(skip_dec);
            }
        }
        return MbChoice::Inter(dec);
    }

    let rctx_store;
    let rctx: &IntraCtx<S> = match an.trellis().filter(|_| cfg.trellis_rd && !ctx.c444) {
        Some(t) => {
            rctx_store = IntraCtx {
                trellis: Some(t),
                ..*ctx
            };
            &rctx_store
        }
        None => ctx,
    };
    let mut best_j = skip_ssd as f64 + lam2 * rate(BMb::Skip(&skip_dec));
    let mut best: MbChoice<BDecision> = MbChoice::Inter(skip_dec);
    let mut best_pix = MbPix::new();
    let mut best_st = direct_st;
    let mut skip_won = true;
    let mut pred_pix = MbPix::new();
    let mut best_pred = MbPix::new();
    let mut best_t8 = (false, false);
    let (order, n_order) = ranked(&shapes, |c| c.est);
    let order = order[..n_order]
        .iter()
        .map(|&i| shapes[i].as_ref().expect("ranked"));
    for cand in order.take(cfg.rd_max) {
        if cand.est > best_est * cfg.rd_ratio {
            continue;
        }
        predict_cand(rec, st, cand);
        let d0 = cand.decision();
        let allow8 = ctx.t8x8 && d0.no_sub_mb_part_less_than_8x8();
        let tries: &[bool] = if allow8 { &[false, true] } else { &[false] };
        pred_pix.save(ctx, rec, mb_x, mb_y);
        let mut first: Option<([[i16; 16]; 2], [[[i16; 16]; 16]; 2], [[u8; 16]; 2], u8)> = None;
        for (k, &t8) in tries.iter().enumerate() {
            if k > 0 {
                if ctx.c444 {
                    pred_pix.restore(ctx, rec, mb_x, mb_y);
                } else if first.is_none() {
                    break;
                } else {
                    pred_pix.restore_luma(rec, mb_x, mb_y);
                }
            }
            let mut r = code_inter_mb_residual_parts(
                rctx,
                rec,
                mb_x,
                mb_y,
                src.y,
                src.ys,
                src.c,
                src.cs,
                allow8,
                Some(t8),
                k == 0 || ctx.c444,
            );
            if k > 0 && !ctx.c444 {
                if let Some((dc, ac, nz, cbp)) = first {
                    (r.chroma_dc, r.chroma_ac, r.nz_chroma, r.cbp_chroma) = (dc, ac, nz, cbp);
                }
            } else if k == 0 {
                first = Some((r.chroma_dc, r.chroma_ac, r.nz_chroma, r.cbp_chroma));
                if allow8 && r.cbp_luma == 0 && !ctx.c444 {
                    first = None;
                }
            }
            if t8 && r.cbp_luma == 0 {
                continue;
            }
            let residual = r.cbp_luma != 0 || r.cbp_chroma != 0;
            if cand.kind == BMbKind::BDirect16 && !residual {
                continue; // B_Skip, priced above
            }
            let dec = BDecision {
                transform_8x8: r.transform_8x8,
                cbp_luma: r.cbp_luma,
                cbp_chroma: r.cbp_chroma,
                qp_delta: delta(ctx.qp, qp_pred, residual),
                luma: r.luma,
                chroma_dc: r.chroma_dc,
                chroma_ac: r.chroma_ac,
                nz_luma: r.nz_luma,
                nz_chroma: r.nz_chroma,
                ..d0.clone()
            };
            let mb = if cand.kind == BMbKind::BDirect16 {
                BMb::Direct(&dec)
            } else {
                BMb::Explicit(&dec)
            };
            let ssd = ssd_mb(ctx, rec, src, mb_x, mb_y) as f64;
            if ssd >= best_j {
                continue; // cannot win: rate is never negative
            }
            let j = ssd + lam2 * rate(mb);
            if j < best_j {
                best_j = j;
                best = MbChoice::Inter(dec);
                best_pix.save(ctx, rec, mb_x, mb_y);
                best_pred.clone_from(&pred_pix);
                best_t8 = (allow8, t8);
                best_st = *st;
                skip_won = false;
            }
        }
    }

    if i_est < best_est * cfg.b_intra_ratio {
        let (idec, modes, j) = intra_mb(
            &cfg,
            rctx,
            rec,
            mb_x,
            mb_y,
            src,
            nb,
            qp_pred,
            None,
            Some(i16),
            best_j,
            &mut |d: &MbDecision| rate(BMb::Intra(d)),
        );
        let j =
            j + (ssd_mb(ctx, rec, src, mb_x, mb_y) - ssd_luma(ctx, rec, src, mb_x, mb_y)) as f64;
        if j < best_j {
            st.reset_mb();
            let mut idec = idec;
            if let Some(t) = an.trellis().filter(|_| !ctx.c444 && !cfg.trellis_rd) {
                let tctx = IntraCtx {
                    trellis: Some(t),
                    ..*ctx
                };
                requant_intra(&tctx, rec, mb_x, mb_y, src, nb, &mut idec, &modes, qp_pred);
            }
            return MbChoice::Intra(idec, modes);
        }
    }
    *st = best_st;
    if skip_won {
        predict_cand(rec, st, &direct);
        return best;
    }
    if let (Some(t), MbChoice::Inter(dec)) = (
        an.trellis().filter(|_| !ctx.c444 && !cfg.trellis_rd),
        &mut best,
    ) {
        best_pred.restore(ctx, rec, mb_x, mb_y);
        let tctx = IntraCtx {
            trellis: Some(t),
            ..*ctx
        };
        let r = code_inter_mb_residual(
            &tctx,
            rec,
            mb_x,
            mb_y,
            src.y,
            src.ys,
            src.c,
            src.cs,
            best_t8.0,
            Some(best_t8.1),
        );
        let residual = r.cbp_luma != 0 || r.cbp_chroma != 0;
        dec.transform_8x8 = r.transform_8x8;
        dec.cbp_luma = r.cbp_luma;
        dec.cbp_chroma = r.cbp_chroma;
        dec.luma = r.luma;
        dec.nz_luma = r.nz_luma;
        dec.chroma_dc = r.chroma_dc;
        dec.chroma_ac = r.chroma_ac;
        dec.nz_chroma = r.nz_chroma;
        dec.qp_delta = delta(ctx.qp, qp_pred, residual);
        if dec.kind == BMbKind::BDirect16 && !residual {
            dec.kind = BMbKind::BSkip;
        }
    } else {
        best_pix.restore(ctx, rec, mb_x, mb_y);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`sa8d_16x16`] against the 8x8 Hadamard written as a matrix
    /// product (entry `(-1)^popcount(i & j)`), on random blocks at both
    /// sample widths.
    #[test]
    fn sa8d_is_the_hadamard_sum() {
        fn reference(a: &[i32], b: &[i32]) -> u32 {
            let h = |i: usize, j: usize| {
                if (i & j).count_ones().is_multiple_of(2) {
                    1
                } else {
                    -1
                }
            };
            let mut total = 0;
            for blk in 0..4 {
                let (bx, by) = ((blk & 1) * 8, (blk >> 1) * 8);
                let mut sum = 0u32;
                for u in 0..8 {
                    for v in 0..8 {
                        let mut c = 0i32;
                        for y in 0..8 {
                            for x in 0..8 {
                                let o = (by + y) * 16 + bx + x;
                                c += h(u, y) * h(v, x) * (a[o] - b[o]);
                            }
                        }
                        sum += c.unsigned_abs();
                    }
                }
                total += (sum + 2) >> 2;
            }
            total
        }
        let mut seed = 0x1234_5678u32;
        let mut next = |m: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) % m
        };
        for _ in 0..20 {
            let a: Vec<i32> = (0..256).map(|_| next(256) as i32).collect();
            let b: Vec<i32> = (0..256).map(|_| next(256) as i32).collect();
            let a8: Vec<u8> = a.iter().map(|&v| v as u8).collect();
            let b8: Vec<u8> = b.iter().map(|&v| v as u8).collect();
            assert_eq!(sa8d_16x16(&a8, 16, &b8, 16), reference(&a, &b));
            let a16: Vec<u16> = a.iter().map(|&v| (v * 64) as u16).collect();
            let b16: Vec<u16> = b.iter().map(|&v| (v * 64) as u16).collect();
            let r: Vec<i32> = a.iter().map(|&v| v * 64).collect();
            let s: Vec<i32> = b.iter().map(|&v| v * 64).collect();
            assert_eq!(sa8d_16x16(&a16, 16, &b16, 16), reference(&r, &s));
        }
    }
}
