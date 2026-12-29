//! Pure-Rust DXIL (SM6.0-6.6) shader translator powered by `mt4-dxil`.

use crate::dxbc::build_root_binding_plan;
use crate::{
    hash_sha256, PixelShaderOptions, RootSignatureLayout, ShaderBytecode, ShaderError,
    ShaderTranslator, StageInAttribute, StreamOutputPlan, TranslatedShader, VertexInputDesc,
};

#[derive(Copy, Clone, Debug, Default)]
pub struct DxilMslTranslator;

impl DxilMslTranslator {
    fn translate_dxil_inner(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        so_plan: Option<&StreamOutputPlan>,
        ps_opts: Option<&PixelShaderOptions>,
    ) -> Result<TranslatedShader, ShaderError> {
        let plan = build_root_binding_plan(root_sig);
        let tr = mt4_dxil::translate_dxil_to_msl_with_options(bytes, &plan, so_plan, ps_opts)
            .map_err(|e| ShaderError::TranslationFailed(e.to_string()))?;

        if let Ok(dest) = std::env::var("MT4_DUMP_DXIL_MSL") {
            let dump = format!(
                "=== [mt4-dxil] stage={:?} entry={} so={:?} ===\n{}\n=== end ===\n",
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
            b"DXIL_MSL:",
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

impl ShaderTranslator for DxilMslTranslator {
    fn translate(
        &self,
        input: ShaderBytecode<'_>,
        root_sig: &RootSignatureLayout,
    ) -> Result<TranslatedShader, ShaderError> {
        let bytes = match input {
            ShaderBytecode::Dxil(b) => b,
            _ => {
                return Err(ShaderError::UnsupportedBytecode(
                    "DxilMslTranslator only translates DXIL (SM6+) bytecode",
                ));
            }
        };
        self.translate_dxil_inner(bytes, root_sig, None, None)
    }

    fn translate_graphics_vs(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _input_elements: &[VertexInputDesc],
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_dxil_inner(bytes, root_sig, None, None)
    }

    fn translate_graphics_vs_with_so(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        _input_elements: &[VertexInputDesc],
        so_plan: Option<&StreamOutputPlan>,
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_dxil_inner(bytes, root_sig, so_plan, None)
    }

    fn translate_graphics_ps(
        &self,
        bytes: &[u8],
        root_sig: &RootSignatureLayout,
        ps_opts: Option<&PixelShaderOptions>,
    ) -> Result<TranslatedShader, ShaderError> {
        self.translate_dxil_inner(bytes, root_sig, None, ps_opts)
    }
}
