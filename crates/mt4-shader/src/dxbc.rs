//! Pure-Rust DXBC SM4.0/SM5.0/SM5.1 shader translator powered by `mt4-dxbc`.

use crate::{
    hash_sha256, PixelShaderOptions, RootDescriptorType, RootParameter, RootSignatureLayout,
    ShaderBytecode, ShaderError, ShaderTranslator, StageInAttribute, StreamOutputPlan,
    TranslatedShader, VertexInputDesc,
};
use mt4_dxbc::{
    DescRangeBinding, DescType, RootBindingPlan, RootParamBinding, StaticSamplerBinding,
};

#[derive(Copy, Clone, Debug, Default)]
pub struct DxbcMslTranslator;

fn map_desc_type(ty: RootDescriptorType) -> DescType {
    match ty {
        RootDescriptorType::Srv => DescType::Srv,
        RootDescriptorType::Uav => DescType::Uav,
        RootDescriptorType::Cbv => DescType::Cbv,
        RootDescriptorType::Sampler => DescType::Sampler,
    }
}

pub fn build_root_binding_plan(root_sig: &RootSignatureLayout) -> RootBindingPlan {
    let params = root_sig
        .params
        .iter()
        .map(|p| match p {
            RootParameter::DescriptorTable { ranges, visibility } => {
                RootParamBinding::DescriptorTable {
                    ranges: ranges
                        .iter()
                        .map(|r| DescRangeBinding {
                            kind: map_desc_type(r.range_type),
                            num_descriptors: r.num_descriptors,
                            base_register: r.base_shader_register,
                            register_space: r.register_space,
                            offset_in_descriptors: r.offset_in_descriptors_from_table_start,
                        })
                        .collect(),
                    visibility: *visibility,
                }
            }
            RootParameter::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
                visibility,
            } => RootParamBinding::Constants32Bit {
                shader_register: *shader_register,
                register_space: *register_space,
                num_32bit_values: *num_32bit_values,
                visibility: *visibility,
            },
            RootParameter::Descriptor {
                kind,
                shader_register,
                register_space,
                visibility,
                ..
            } => RootParamBinding::Descriptor {
                kind: map_desc_type(*kind),
                shader_register: *shader_register,
                register_space: *register_space,
                visibility: *visibility,
            },
        })
        .collect();

    let static_samplers = root_sig
        .static_samplers
        .iter()
        .map(|s| StaticSamplerBinding {
            shader_register: s.shader_register,
            register_space: s.register_space,
            visibility: s.shader_visibility,
        })
        .collect();

    RootBindingPlan {
        params,
        static_samplers,
    }
}

impl DxbcMslTranslator {
    fn translate_dxbc_inner(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        so_plan: Option<&StreamOutputPlan>,
        ps_opts: Option<&PixelShaderOptions>,
    ) -> Result<TranslatedShader, ShaderError> {
        let plan = build_root_binding_plan(root_sig);
        let tr = mt4_dxbc::translate_dxbc_to_msl_with_options(bytes, &plan, so_plan, ps_opts)
            .map_err(|e| {
            match e {
                mt4_dxbc::DxbcError::DxilNotSupported => ShaderError::UnsupportedBytecode(
                    "DXIL (SM6+) translation requires MT4_IRCONVERTER_PATH (pure-Rust mt4-dxbc handles SM4.0/SM5.0/SM5.1)",
                ),
                other => ShaderError::TranslationFailed(other.to_string()),
            }
        })?;
        if let Ok(dest) = std::env::var("MT4_DUMP_DXBC_MSL") {
            let dump = format!(
                "=== [mt4-dxbc] stage={:?} entry={} so={:?} ===\n{}\n=== end ===\n",
                tr.stage, tr.entry_point, tr.so_entry_point, tr.msl_source
            );
            if dest == "1" {
                eprint!("{dump}");
            } else if !dest.is_empty() {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&dest)
                {
                    let _ = f.write_all(dump.as_bytes());
                }
            }
        }

        let content_hash = hash_sha256(&[
            b"DXBC_MSL:",
            tr.entry_point.as_bytes(),
            b"\0",
            tr.so_entry_point.as_deref().unwrap_or("").as_bytes(),
            b"\0",
            tr.msl_source.as_bytes(),
        ]);

        let stage_in_attributes = tr
            .stage_in_attributes
            .into_iter()
            .map(|a| StageInAttribute {
                name: a.name,
                attribute_index: a.attribute_index,
            })
            .collect();

        Ok(TranslatedShader {
            metallib: Vec::new(),
            msl_source: Some(tr.msl_source),
            entry_point: tr.entry_point,
            so_entry_point: tr.so_entry_point,
            content_hash,
            stage_in_attributes,
            stage_out_vars: tr.stage_out_vars,
            threads_per_threadgroup: tr.threads_per_threadgroup,
        })
    }
}

impl ShaderTranslator for DxbcMslTranslator {
    fn translate(
        &self,
        input: ShaderBytecode<'_>,
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        let bytes = match input {
            ShaderBytecode::Dxbc(b) => b,
            ShaderBytecode::Dxil(_) => {
                return Err(ShaderError::UnsupportedBytecode(
                    "DxbcMslTranslator does not translate DXIL (SM6+); configure MT4_IRCONVERTER_PATH",
                ));
            }
            _ => {
                return Err(ShaderError::UnsupportedBytecode(
                    "DxbcMslTranslator only translates DXBC SM4/SM5 bytecode",
                ));
            }
        };
        self.translate_dxbc_inner(bytes, root_sig, None, None)
    }

    fn translate_graphics_vs(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _input_elements: &[VertexInputDesc],
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_dxbc_inner(bytes, root_sig, None, None)
    }

    fn translate_graphics_vs_with_so(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _input_elements: &[VertexInputDesc],
        so_plan: Option<&StreamOutputPlan>,
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_dxbc_inner(bytes, root_sig, so_plan, None)
    }

    fn translate_graphics_ps(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        ps_opts: Option<&PixelShaderOptions>,
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_dxbc_inner(bytes, root_sig, None, ps_opts)
    }
}
