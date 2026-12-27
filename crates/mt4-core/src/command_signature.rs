//! D3D12 `ID3D12CommandSignature` for `ExecuteIndirect` (`Draw`, `DrawIndexed`, `Dispatch`).

use std::sync::Arc;

use mt4_wire::IndirectArgumentWire;

use crate::root_signature::RootSignatureState;
use crate::status::{Mt4Error, Mt4Result};

pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: u32 = 0;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: u32 = 1;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: u32 = 2;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: u32 = 3;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: u32 = 4;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT: u32 = 5;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW: u32 = 6;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW: u32 = 7;
pub const D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: u32 = 8;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum IndirectActionKind {
    Draw,
    DrawIndexed,
    Dispatch,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum IndirectArgKind {
    Draw,
    DrawIndexed,
    Dispatch,
    VertexBufferView { slot: u32 },
    IndexBufferView,
    Constant {
        root_param: u32,
        dest_offset: u32,
        num_32bit: u32,
    },
    Cbv { root_param: u32 },
    Srv { root_param: u32 },
    Uav { root_param: u32 },
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IndirectArgEntry {
    pub kind: IndirectArgKind,
    pub offset_in_struct: u32,
    pub size_bytes: u32,
}

pub struct CommandSignatureState {
    pub byte_stride: u32,
    pub node_mask: u32,
    pub root_signature: Option<Arc<RootSignatureState>>,
    pub arguments: Vec<IndirectArgEntry>,
    pub action: IndirectActionKind,
    pub action_offset: u32,
}

impl CommandSignatureState {
    pub fn from_wire(
        byte_stride: u32,
        node_mask: u32,
        root_signature: Option<Arc<RootSignatureState>>,
        args: &[IndirectArgumentWire],
    ) -> Mt4Result<Self> {
        if args.is_empty() {
            return Err(Mt4Error::InvalidArg(
                "CommandSignature requires at least 1 argument".into(),
            ));
        }

        let mut parsed = Vec::with_capacity(args.len());
        let mut cursor = 0u32;
        let mut action: Option<(IndirectActionKind, u32)> = None;
        let mut needs_root_sig = false;

        for (idx, w) in args.iter().enumerate() {
            let (kind, sz) = match w.arg_type {
                D3D12_INDIRECT_ARGUMENT_TYPE_DRAW => {
                    if idx + 1 != args.len() {
                        return Err(Mt4Error::InvalidArg(
                            "DRAW argument must be last in CommandSignature".into(),
                        ));
                    }
                    action = Some((IndirectActionKind::Draw, cursor));
                    (IndirectArgKind::Draw, 16u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED => {
                    if idx + 1 != args.len() {
                        return Err(Mt4Error::InvalidArg(
                            "DRAW_INDEXED argument must be last in CommandSignature".into(),
                        ));
                    }
                    action = Some((IndirectActionKind::DrawIndexed, cursor));
                    (IndirectArgKind::DrawIndexed, 20u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH => {
                    if idx + 1 != args.len() {
                        return Err(Mt4Error::InvalidArg(
                            "DISPATCH argument must be last in CommandSignature".into(),
                        ));
                    }
                    action = Some((IndirectActionKind::Dispatch, cursor));
                    (IndirectArgKind::Dispatch, 12u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW => {
                    (IndirectArgKind::VertexBufferView { slot: w.u0 }, 16u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW => {
                    (IndirectArgKind::IndexBufferView, 16u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT => {
                    needs_root_sig = true;
                    (
                        IndirectArgKind::Constant {
                            root_param: w.u0,
                            dest_offset: w.u1,
                            num_32bit: w.u2,
                        },
                        w.u2.saturating_mul(4),
                    )
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW => {
                    needs_root_sig = true;
                    (IndirectArgKind::Cbv { root_param: w.u0 }, 8u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW => {
                    needs_root_sig = true;
                    (IndirectArgKind::Srv { root_param: w.u0 }, 8u32)
                }
                D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW => {
                    needs_root_sig = true;
                    (IndirectArgKind::Uav { root_param: w.u0 }, 8u32)
                }
                other => {
                    return Err(Mt4Error::InvalidArg(format!(
                        "unsupported D3D12_INDIRECT_ARGUMENT_TYPE {other}"
                    )));
                }
            };
            parsed.push(IndirectArgEntry {
                kind,
                offset_in_struct: cursor,
                size_bytes: sz,
            });
            cursor = cursor.saturating_add(sz);
        }

        let (action, action_offset) = action.ok_or_else(|| {
            Mt4Error::InvalidArg(
                "CommandSignature missing Draw/DrawIndexed/Dispatch action".into(),
            )
        })?;

        if needs_root_sig && root_signature.is_none() {
            return Err(Mt4Error::InvalidArg(
                "CommandSignature with root arguments requires a RootSignature".into(),
            ));
        }

        if byte_stride < cursor {
            return Err(Mt4Error::InvalidArg(format!(
                "CommandSignature ByteStride ({byte_stride}) < packed argument size ({cursor})"
            )));
        }

        Ok(Self {
            byte_stride,
            node_mask,
            root_signature,
            arguments: parsed,
            action,
            action_offset,
        })
    }

    #[inline]
    pub fn is_graphics(&self) -> bool {
        matches!(
            self.action,
            IndirectActionKind::Draw | IndirectActionKind::DrawIndexed
        )
    }

    #[inline]
    pub fn has_root_state_args(&self) -> bool {
        self.arguments.iter().any(|a| {
            matches!(
                a.kind,
                IndirectArgKind::Constant { .. }
                    | IndirectArgKind::Cbv { .. }
                    | IndirectArgKind::Srv { .. }
                    | IndirectArgKind::Uav { .. }
            )
        })
    }
}
