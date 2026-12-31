//! Picture parameter set (H.265 clause 7.3.2.3), including the tile
//! layout it defines.

use crate::bitreader::BitReader;
use crate::{Error, Result};

use super::sps::{ScalingList, Sps, parse_scaling_list_data};

/// A parsed PPS.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "flags of the syntax, each coded by itself"
)]
pub struct Pps {
    /// `pps_pic_parameter_set_id`.
    pub id: u32,
    /// `pps_seq_parameter_set_id`.
    pub sps_id: u32,
    /// `dependent_slice_segments_enabled_flag`.
    pub dependent_slice_segments_enabled: bool,
    /// `output_flag_present_flag`.
    pub output_flag_present: bool,
    /// `num_extra_slice_header_bits`.
    pub num_extra_slice_header_bits: u32,
    /// `sign_data_hiding_enabled_flag`.
    pub sign_data_hiding: bool,
    /// `cabac_init_present_flag`.
    pub cabac_init_present: bool,
    /// `num_ref_idx_l0_default_active_minus1 + 1`.
    pub num_ref_idx_l0_default: u32,
    /// `num_ref_idx_l1_default_active_minus1 + 1`.
    pub num_ref_idx_l1_default: u32,
    /// `init_qp_minus26 + 26`.
    pub init_qp: i32,
    /// `constrained_intra_pred_flag`.
    pub constrained_intra_pred: bool,
    /// `transform_skip_enabled_flag`.
    pub transform_skip_enabled: bool,
    /// `cu_qp_delta_enabled_flag`.
    pub cu_qp_delta_enabled: bool,
    /// `diff_cu_qp_delta_depth`.
    pub diff_cu_qp_delta_depth: u32,
    /// `pps_cb_qp_offset`.
    pub cb_qp_offset: i32,
    /// `pps_cr_qp_offset`.
    pub cr_qp_offset: i32,
    /// `pps_slice_chroma_qp_offsets_present_flag`.
    pub slice_chroma_qp_offsets_present: bool,
    /// `weighted_pred_flag`.
    pub weighted_pred: bool,
    /// `weighted_bipred_flag`.
    pub weighted_bipred: bool,
    /// `transquant_bypass_enabled_flag`.
    pub transquant_bypass_enabled: bool,
    /// `tiles_enabled_flag`.
    pub tiles_enabled: bool,
    /// `entropy_coding_sync_enabled_flag` (WPP).
    pub entropy_coding_sync: bool,
    /// Tile column boundaries in CTBs (`colBd`, `num_tile_columns + 1` entries),
    /// filled in by [`Pps::resolve_tiles`].
    pub col_bd: Vec<u32>,
    /// Tile row boundaries in CTBs.
    pub row_bd: Vec<u32>,
    /// Raw tile signalling: `(num_columns, num_rows, uniform_spacing, column_widths_minus1, row_heights_minus1)`.
    pub tiles_raw: (u32, u32, bool, Vec<u32>, Vec<u32>),
    /// `loop_filter_across_tiles_enabled_flag`.
    pub loop_filter_across_tiles: bool,
    /// `pps_loop_filter_across_slices_enabled_flag`.
    pub loop_filter_across_slices: bool,
    /// `deblocking_filter_override_enabled_flag`.
    pub deblocking_override_enabled: bool,
    /// `pps_deblocking_filter_disabled_flag`.
    pub deblocking_disabled: bool,
    /// `pps_beta_offset_div2 * 2`.
    pub beta_offset: i32,
    /// `pps_tc_offset_div2 * 2`.
    pub tc_offset: i32,
    /// PPS scaling lists, when `pps_scaling_list_data_present_flag`.
    pub scaling_list: Option<ScalingList>,
    /// `lists_modification_present_flag`.
    pub lists_modification_present: bool,
    /// `log2_parallel_merge_level_minus2 + 2`.
    pub log2_parallel_merge_level: u32,
    /// `slice_segment_header_extension_present_flag`.
    pub slice_header_extension_present: bool,
    /// Range extension present.
    pub range_ext: bool,
    /// `Log2MaxTransformSkipSize` (2 without the range extension).
    pub log2_max_transform_skip_size: u32,
    /// `cross_component_prediction_enabled_flag` (refused).
    pub cross_component_prediction: bool,
    /// `chroma_qp_offset_list_enabled_flag`.
    pub chroma_qp_offset_list: bool,
    /// `diff_cu_chroma_qp_offset_depth`.
    pub diff_cu_chroma_qp_offset_depth: u32,
    /// `(cb_qp_offset_list[i], cr_qp_offset_list[i])`.
    pub chroma_qp_offset_lists: Vec<(i32, i32)>,
    /// `log2_sao_offset_scale_luma`, `log2_sao_offset_scale_chroma`.
    pub log2_sao_offset_scale: (u32, u32),
    /// The screen content coding extension (7.3.2.3.3), when present.
    pub scc: Option<PpsScc>,
}

/// `pps_scc_extension()` (7.3.2.3.3 / 7.4.3.3.3).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PpsScc {
    /// `pps_curr_pic_ref_enabled_flag`.
    pub curr_pic_ref: bool,
    /// `residual_adaptive_colour_transform_enabled_flag`.
    pub act: bool,
    /// `pps_slice_act_qp_offsets_present_flag`.
    pub slice_act_qp_offsets_present: bool,
    /// `PpsActQpOffsetY`, `PpsActQpOffsetCb`, `PpsActQpOffsetCr`
    /// (`pps_act_*_qp_offset_plus5 - 5`, `pps_act_cr_qp_offset_plus3 - 3`).
    pub act_qp_offsets: [i32; 3],
    /// `pps_palette_predictor_initializer[comp][i]`, entry-major, when
    /// `pps_palette_predictor_initializers_present_flag` (possibly empty:
    /// `pps_num_palette_predictor_initializers` may be 0).
    pub palette_init: Option<Vec<[u16; 3]>>,
}

impl Pps {
    /// `pps_curr_pic_ref_enabled_flag` (false without the SCC extension).
    #[must_use]
    pub fn curr_pic_ref(&self) -> bool {
        self.scc.as_ref().is_some_and(|s| s.curr_pic_ref)
    }

    /// `residual_adaptive_colour_transform_enabled_flag` (false without the
    /// SCC extension).
    #[must_use]
    pub fn act(&self) -> bool {
        self.scc.as_ref().is_some_and(|s| s.act)
    }

    /// `TwoVersionsOfCurrDecPicFlag` (7-40): the current picture is a
    /// reference of its own slices and the in-loop filters may change it,
    /// so prediction from it reads the samples before filtering.
    #[must_use]
    pub fn two_versions_of_curr_dec_pic(&self, sps: &super::sps::Sps) -> bool {
        self.curr_pic_ref()
            && (sps.sao_enabled || !self.deblocking_disabled || self.deblocking_override_enabled)
    }
}

impl Pps {
    /// Parse a PPS RBSP.
    ///
    /// # Errors
    ///
    /// If it is not one, or asks for what this decoder does not have.
    pub fn parse(rbsp: &[u8]) -> Result<Pps> {
        let mut r = BitReader::new(rbsp);
        let id = r.ue();
        if id > 63 {
            return Err(Error::bitstream("pps_pic_parameter_set_id out of range"));
        }
        let sps_id = r.ue();
        if sps_id > 15 {
            return Err(Error::bitstream("pps_seq_parameter_set_id out of range"));
        }
        let dependent_slice_segments_enabled = r.flag();
        let output_flag_present = r.flag();
        let num_extra_slice_header_bits = r.bits(3);
        let sign_data_hiding = r.flag();
        let cabac_init_present = r.flag();
        let num_ref_idx_l0_default = r.ue() + 1;
        let num_ref_idx_l1_default = r.ue() + 1;
        if num_ref_idx_l0_default > 15 || num_ref_idx_l1_default > 15 {
            return Err(Error::bitstream("num_ref_idx_default_active out of range"));
        }
        let init_qp = r.se() + 26;
        let constrained_intra_pred = r.flag();
        let transform_skip_enabled = r.flag();
        let cu_qp_delta_enabled = r.flag();
        let mut diff_cu_qp_delta_depth = 0;
        if cu_qp_delta_enabled {
            diff_cu_qp_delta_depth = r.ue();
        }
        let cb_qp_offset = r.se();
        let cr_qp_offset = r.se();
        if !(-12..=12).contains(&cb_qp_offset) || !(-12..=12).contains(&cr_qp_offset) {
            return Err(Error::bitstream("pps chroma qp offset out of range"));
        }
        let slice_chroma_qp_offsets_present = r.flag();
        let weighted_pred = r.flag();
        let weighted_bipred = r.flag();
        let transquant_bypass_enabled = r.flag();
        let tiles_enabled = r.flag();
        let entropy_coding_sync = r.flag();
        let mut tiles_raw = (1, 1, true, Vec::new(), Vec::new());
        let mut loop_filter_across_tiles = true;
        if tiles_enabled {
            let cols = r.ue() + 1;
            let rows = r.ue() + 1;
            if cols > 20 || rows > 22 {
                return Err(Error::bitstream("tile count out of range"));
            }
            let uniform = r.flag();
            let mut cw = Vec::new();
            let mut rh = Vec::new();
            if !uniform {
                for _ in 0..cols - 1 {
                    cw.push(r.ue());
                }
                for _ in 0..rows - 1 {
                    rh.push(r.ue());
                }
            }
            loop_filter_across_tiles = r.flag();
            tiles_raw = (cols, rows, uniform, cw, rh);
        }
        let loop_filter_across_slices = r.flag();
        let mut deblocking_override_enabled = false;
        let mut deblocking_disabled = false;
        let mut beta_offset = 0;
        let mut tc_offset = 0;
        if r.flag() {
            // deblocking_filter_control_present_flag
            deblocking_override_enabled = r.flag();
            deblocking_disabled = r.flag();
            if !deblocking_disabled {
                beta_offset = r.se() * 2;
                tc_offset = r.se() * 2;
                if !(-12..=12).contains(&beta_offset) || !(-12..=12).contains(&tc_offset) {
                    return Err(Error::bitstream("pps deblocking offsets out of range"));
                }
            }
        }
        let mut scaling_list = None;
        if r.flag() {
            scaling_list = Some(parse_scaling_list_data(&mut r)?);
        }
        let lists_modification_present = r.flag();
        let log2_parallel_merge_level = r.ue() + 2;
        let slice_header_extension_present = r.flag();
        let mut range_ext = false;
        let mut log2_max_transform_skip_size = 2;
        let mut cross_component_prediction = false;
        let mut chroma_qp_offset_list = false;
        let mut diff_cu_chroma_qp_offset_depth = 0;
        let mut chroma_qp_offset_lists = Vec::new();
        let mut log2_sao_offset_scale = (0, 0);
        let mut scc = None;
        let mut trailing_unparsed = false;
        if r.flag() {
            // pps_extension_present_flag: the extensions follow in the order
            // of their flags (7.3.2.3.1).
            range_ext = r.flag();
            let multilayer = r.flag();
            let ext_3d = r.flag();
            let scc_flag = r.flag();
            let ext_4bits = r.bits(4);
            if range_ext {
                // pps_range_extension()
                if transform_skip_enabled {
                    log2_max_transform_skip_size = r.ue() + 2;
                }
                cross_component_prediction = r.flag();
                chroma_qp_offset_list = r.flag();
                if chroma_qp_offset_list {
                    diff_cu_chroma_qp_offset_depth = r.ue();
                    let len = r.ue() + 1;
                    if len > 6 {
                        return Err(Error::bitstream(
                            "chroma_qp_offset_list_len_minus1 out of range",
                        ));
                    }
                    for _ in 0..len {
                        let cb = r.se();
                        let cr = r.se();
                        if !(-12..=12).contains(&cb) || !(-12..=12).contains(&cr) {
                            return Err(Error::bitstream("cb/cr_qp_offset_list out of range"));
                        }
                        chroma_qp_offset_lists.push((cb, cr));
                    }
                }
                log2_sao_offset_scale = (r.ue(), r.ue());
                if log2_max_transform_skip_size > 5
                    || log2_sao_offset_scale.0 > 6
                    || log2_sao_offset_scale.1 > 6
                {
                    return Err(Error::bitstream("pps_range_extension values out of range"));
                }
            }
            if (multilayer || ext_3d) && scc_flag {
                // pps_multilayer_extension() (F.7.3.2.3.4) and
                // pps_3d_extension() (I.7.3.2.3.7) are not parsed, so the
                // SCC extension behind them cannot be found.
                return Err(Error::unsupported(
                    "PPS multilayer / 3D extension followed by the SCC extension",
                ));
            }
            if scc_flag {
                scc = Some(parse_pps_scc(&mut r)?);
            }
            // The multilayer / 3D extensions and extension data are not
            // parsed: their bits sit before the trailing bits, so do not
            // insist on reading those.
            trailing_unparsed = multilayer || ext_3d || ext_4bits != 0;
        }
        if !trailing_unparsed {
            r.finish("PPS")?;
        }
        Ok(Pps {
            id,
            sps_id,
            dependent_slice_segments_enabled,
            output_flag_present,
            num_extra_slice_header_bits,
            sign_data_hiding,
            cabac_init_present,
            num_ref_idx_l0_default,
            num_ref_idx_l1_default,
            init_qp,
            constrained_intra_pred,
            transform_skip_enabled,
            cu_qp_delta_enabled,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets_present,
            weighted_pred,
            weighted_bipred,
            transquant_bypass_enabled,
            tiles_enabled,
            entropy_coding_sync,
            col_bd: Vec::new(),
            row_bd: Vec::new(),
            tiles_raw,
            loop_filter_across_tiles,
            loop_filter_across_slices,
            deblocking_override_enabled,
            deblocking_disabled,
            beta_offset,
            tc_offset,
            scaling_list,
            lists_modification_present,
            log2_parallel_merge_level,
            slice_header_extension_present,
            range_ext,
            log2_max_transform_skip_size,
            cross_component_prediction,
            chroma_qp_offset_list,
            diff_cu_chroma_qp_offset_depth,
            chroma_qp_offset_lists,
            log2_sao_offset_scale,
            scc,
        })
    }

    /// Resolve the tile boundaries against an SPS (6.5.1): `colBd`, `rowBd`.
    ///
    /// # Errors
    ///
    /// If the tiles are not within the picture.
    pub fn resolve_tiles(&mut self, sps: &Sps) -> Result<()> {
        let wc = sps.pic_width_in_ctbs();
        let hc = sps.pic_height_in_ctbs();
        let (cols, rows, uniform, cw, rh) = &self.tiles_raw;
        let (cols, rows) = (*cols as usize, *rows as usize);
        let mut col_widths = vec![0u32; cols];
        let mut row_heights = vec![0u32; rows];
        if *uniform {
            for i in 0..cols {
                col_widths[i] = ((i as u32 + 1) * wc) / cols as u32 - (i as u32 * wc) / cols as u32;
            }
            for j in 0..rows {
                row_heights[j] =
                    ((j as u32 + 1) * hc) / rows as u32 - (j as u32 * hc) / rows as u32;
            }
        } else {
            let mut sum = 0;
            for i in 0..cols - 1 {
                col_widths[i] = cw[i] + 1;
                sum += col_widths[i];
            }
            if sum >= wc {
                return Err(Error::bitstream("tile columns wider than the picture"));
            }
            col_widths[cols - 1] = wc - sum;
            let mut sum = 0;
            for j in 0..rows - 1 {
                row_heights[j] = rh[j] + 1;
                sum += row_heights[j];
            }
            if sum >= hc {
                return Err(Error::bitstream("tile rows taller than the picture"));
            }
            row_heights[rows - 1] = hc - sum;
        }
        let mut col_bd = vec![0u32; cols + 1];
        for i in 0..cols {
            col_bd[i + 1] = col_bd[i] + col_widths[i];
        }
        let mut row_bd = vec![0u32; rows + 1];
        for j in 0..rows {
            row_bd[j + 1] = row_bd[j] + row_heights[j];
        }
        if col_widths.contains(&0) || row_heights.contains(&0) {
            return Err(Error::bitstream("empty tile"));
        }
        self.col_bd = col_bd;
        self.row_bd = row_bd;
        Ok(())
    }
}

/// `pps_scc_extension()` (7.3.2.3.3), with the 7.4.3.3.3 ranges.
fn parse_pps_scc(r: &mut BitReader) -> Result<PpsScc> {
    let mut s = PpsScc {
        curr_pic_ref: r.flag(),
        act: r.flag(),
        ..PpsScc::default()
    };
    if s.act {
        s.slice_act_qp_offsets_present = r.flag();
        // The semantics print `pps_act_cb_qp_offset_plus5` in the Cr
        // derivation; the Cr element is the one meant.
        s.act_qp_offsets = [r.se() - 5, r.se() - 5, r.se() - 3];
        if s.act_qp_offsets.iter().any(|o| !(-12..=12).contains(o)) {
            return Err(Error::bitstream("PpsActQpOffset out of range"));
        }
    }
    if r.flag() {
        // pps_palette_predictor_initializers_present_flag
        let n = r.ue() as usize;
        if n > 128 {
            return Err(Error::bitstream(
                "pps_num_palette_predictor_initializers out of range",
            ));
        }
        let mut init = vec![[0u16; 3]; n];
        if n > 0 {
            let monochrome = r.flag();
            let bd_luma = r.ue() + 8;
            let bd_chroma = if monochrome { 8 } else { r.ue() + 8 };
            if bd_luma > 16 || bd_chroma > 16 {
                return Err(Error::bitstream("palette entry bit depth out of range"));
            }
            let num_comps = if monochrome { 1 } else { 3 };
            for comp in 0..num_comps {
                let bits = if comp == 0 { bd_luma } else { bd_chroma };
                for e in &mut init {
                    e[comp] = r.bits(bits) as u16;
                }
            }
        }
        s.palette_init = Some(init);
    }
    Ok(s)
}
