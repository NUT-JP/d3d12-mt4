//! Bounds- and alignment-checked POD stream decoder for `mt4-wire` command chunks.

use core::fmt;
use core::mem::size_of;

use mt4_wire::{
    BufferBarrierWire, CmdClearDepthStencilView, CmdClearRenderTargetView,
    CmdClearUnorderedAccessView, CmdCopyBufferRegion, CmdCopyTextureRegion, CmdDispatch,
    CmdDrawIndexedInstanced, CmdDrawInstanced, CmdEnhancedBarrier, CmdExecuteIndirect, CmdHeader,
    CmdIaSetIndexBuffer, CmdIaSetPrimitiveTopology, CmdIaSetVertexBuffers, CmdOmSetBlendFactor,
    CmdOmSetRenderTargets, CmdOmSetStencilRef, CmdOp, CmdQueryOp, CmdResolveQueryData,
    CmdResolveSubresource, CmdResourceBarrier, CmdRsSetScissorRects, CmdRsSetViewports,
    CmdSetDescriptorHeaps, CmdSetHandle, CmdSetPredication, CmdSetRoot32BitConstants,
    CmdSetRootCbvSrvUav, CmdSetRootDescriptorTable, CmdSoSetTargets, CmdWriteBufferImmediate,
    EnhancedBarrierGroupWire, GlobalBarrierWire, LegacyBarrierWire, ScissorWire,
    StreamOutputViewWire, TextureBarrierWire, VertexBufferViewWire, ViewportWire,
    WriteBufferImmediateParamWire, ENHANCED_BARRIER_BUFFER, ENHANCED_BARRIER_GLOBAL,
    ENHANCED_BARRIER_TEXTURE,
};

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum DecodeError {
    TruncatedHeader { chunk: usize, offset: usize },
    InvalidByteLen { chunk: usize, offset: usize, byte_len: u32 },
    AlignmentViolation { chunk: usize, offset: usize, byte_len: u32 },
    TruncatedPayload { chunk: usize, offset: usize, expected: usize, available: usize },
    UnknownOp { chunk: usize, offset: usize, op: u16 },
    InvalidCount { chunk: usize, offset: usize, detail: &'static str },
    UnknownEnhancedBarrierType { chunk: usize, offset: usize, barrier_type: u32 },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { chunk, offset } => {
                write!(f, "truncated CmdHeader at chunk {chunk} offset {offset}")
            }
            Self::InvalidByteLen { chunk, offset, byte_len } => {
                write!(f, "invalid byte_len {byte_len} at chunk {chunk} offset {offset}")
            }
            Self::AlignmentViolation { chunk, offset, byte_len } => {
                write!(f, "unaligned byte_len {byte_len} at chunk {chunk} offset {offset}")
            }
            Self::TruncatedPayload { chunk, offset, expected, available } => {
                write!(
                    f,
                    "truncated payload at chunk {chunk} offset {offset}: expected {expected}B, got {available}B"
                )
            }
            Self::UnknownOp { chunk, offset, op } => {
                write!(f, "unknown CmdOp {op} at chunk {chunk} offset {offset}")
            }
            Self::InvalidCount { chunk, offset, detail } => {
                write!(f, "invalid count ({detail}) at chunk {chunk} offset {offset}")
            }
            Self::UnknownEnhancedBarrierType { chunk, offset, barrier_type } => {
                write!(f, "unknown enhanced barrier type {barrier_type} at chunk {chunk} offset {offset}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

#[derive(Debug, Clone)]
pub enum DecodedCmd {
    SetPipelineState(u64),
    SetGraphicsRootSignature(u64),
    SetComputeRootSignature(u64),
    SetDescriptorHeaps(Vec<u64>),
    SetGraphicsRoot32BitConstants {
        root_param: u32,
        dest_offset: u32,
        words: Vec<u32>,
    },
    SetComputeRoot32BitConstants {
        root_param: u32,
        dest_offset: u32,
        words: Vec<u32>,
    },
    SetGraphicsRootDescriptorTable {
        root_param: u32,
        base_gpu_ptr: u64,
    },
    SetComputeRootDescriptorTable {
        root_param: u32,
        base_gpu_ptr: u64,
    },
    SetGraphicsRootCbvSrvUav {
        root_param: u32,
        kind: u32,
        gpu_va: u64,
    },
    SetComputeRootCbvSrvUav {
        root_param: u32,
        kind: u32,
        gpu_va: u64,
    },
    OmSetRenderTargets {
        rtv_handles: Vec<u64>,
        dsv_handle: Option<u64>,
    },
    ClearRenderTargetView {
        rtv_handle: u64,
        color: [f32; 4],
        rects: Vec<ScissorWire>,
    },
    ClearDepthStencilView {
        dsv_handle: u64,
        flags: u32,
        stencil: u8,
        depth: f32,
        rects: Vec<ScissorWire>,
    },
    IaSetPrimitiveTopology(u32),
    IaSetVertexBuffers {
        start_slot: u32,
        views: Vec<VertexBufferViewWire>,
    },
    IaSetIndexBuffer {
        gpu_va: u64,
        size_bytes: u32,
        format: u32,
    },
    RsSetViewports(Vec<ViewportWire>),
    RsSetScissorRects(Vec<ScissorWire>),
    OmSetBlendFactor([f32; 4]),
    OmSetStencilRef(u32),
    DrawInstanced(CmdDrawInstanced),
    DrawIndexedInstanced(CmdDrawIndexedInstanced),
    Dispatch(CmdDispatch),
    ExecuteIndirect(CmdExecuteIndirect),
    CopyBufferRegion(CmdCopyBufferRegion),
    CopyTextureRegion(CmdCopyTextureRegion),
    ResourceBarrier(Vec<LegacyBarrierWire>),
    EnhancedBarrier {
        global: Vec<GlobalBarrierWire>,
        buffer: Vec<BufferBarrierWire>,
        texture: Vec<TextureBarrierWire>,
    },
    BeginQuery(CmdQueryOp),
    EndQuery(CmdQueryOp),
    ResolveQueryData(CmdResolveQueryData),
    ClearUnorderedAccessView {
        resource: u64,
        cpu_handle: u64,
        values: [u32; 4],
        is_float: bool,
        rects: Vec<ScissorWire>,
    },
    ResolveSubresource(CmdResolveSubresource),
    SetPredication(CmdSetPredication),
    SoSetTargets(CmdSoSetTargets),
    EndRenderPass,
    WriteBufferImmediate(Vec<WriteBufferImmediateParamWire>),
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    chunk: usize,
    cmd_offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8], chunk: usize, cmd_offset: usize) -> Self {
        Self { bytes, pos: 0, chunk, cmd_offset }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let end = self.pos.checked_add(n).ok_or(DecodeError::TruncatedPayload {
            chunk: self.chunk,
            offset: self.cmd_offset,
            expected: n,
            available: self.remaining(),
        })?;
        if end > self.bytes.len() {
            return Err(DecodeError::TruncatedPayload {
                chunk: self.chunk,
                offset: self.cmd_offset,
                expected: n,
                available: self.remaining(),
            });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, DecodeError> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, DecodeError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, DecodeError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, DecodeError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn read_f32(&mut self) -> Result<f32, DecodeError> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f32x4(&mut self) -> Result<[f32; 4], DecodeError> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }
}

fn read_header(chunk_bytes: &[u8], chunk: usize, offset: usize) -> Result<CmdHeader, DecodeError> {
    let end = offset.checked_add(size_of::<CmdHeader>()).ok_or(DecodeError::TruncatedHeader {
        chunk,
        offset,
    })?;
    if end > chunk_bytes.len() {
        return Err(DecodeError::TruncatedHeader { chunk, offset });
    }
    let b = &chunk_bytes[offset..end];
    Ok(CmdHeader {
        op: u16::from_le_bytes([b[0], b[1]]),
        flags: u16::from_le_bytes([b[2], b[3]]),
        byte_len: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
    })
}

/// Decodes a sequence of 64 KB POD command stream chunks with strict bounds and 8-byte alignment checks.
pub fn decode_command_chunks(chunks: &[&[u8]]) -> Result<Vec<DecodedCmd>, DecodeError> {
    let mut cmds = Vec::new();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let mut offset = 0usize;
        while offset < chunk.len() {
            let hdr = read_header(chunk, chunk_idx, offset)?;
            if (hdr.byte_len as usize) < size_of::<CmdHeader>() {
                return Err(DecodeError::InvalidByteLen {
                    chunk: chunk_idx,
                    offset,
                    byte_len: hdr.byte_len,
                });
            }
            if hdr.byte_len % 8 != 0 {
                return Err(DecodeError::AlignmentViolation {
                    chunk: chunk_idx,
                    offset,
                    byte_len: hdr.byte_len,
                });
            }
            let cmd_end = offset.checked_add(hdr.byte_len as usize).ok_or(
                DecodeError::InvalidByteLen {
                    chunk: chunk_idx,
                    offset,
                    byte_len: hdr.byte_len,
                },
            )?;
            if cmd_end > chunk.len() {
                return Err(DecodeError::TruncatedPayload {
                    chunk: chunk_idx,
                    offset,
                    expected: hdr.byte_len as usize,
                    available: chunk.len().saturating_sub(offset),
                });
            }

            let op = CmdOp::from_u16(hdr.op).ok_or(DecodeError::UnknownOp {
                chunk: chunk_idx,
                offset,
                op: hdr.op,
            })?;

            let payload = &chunk[offset + size_of::<CmdHeader>()..cmd_end];
            let mut cur = Cursor::new(payload, chunk_idx, offset);
            let cmd = decode_single(op, &mut cur)?;
            cmds.push(cmd);

            offset = cmd_end;
        }
    }
    Ok(cmds)
}

fn decode_single(op: CmdOp, cur: &mut Cursor<'_>) -> Result<DecodedCmd, DecodeError> {
    let chunk = cur.chunk;
    let offset = cur.cmd_offset;
    match op {
        CmdOp::SetPipelineState => {
            let _ = size_of::<CmdSetHandle>();
            Ok(DecodedCmd::SetPipelineState(cur.read_u64()?))
        }
        CmdOp::SetGraphicsRootSignature => {
            let _ = size_of::<CmdSetHandle>();
            Ok(DecodedCmd::SetGraphicsRootSignature(cur.read_u64()?))
        }
        CmdOp::SetComputeRootSignature => {
            let _ = size_of::<CmdSetHandle>();
            Ok(DecodedCmd::SetComputeRootSignature(cur.read_u64()?))
        }
        CmdOp::SetDescriptorHeaps => {
            let _ = size_of::<CmdSetDescriptorHeaps>();
            let count = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let h0 = cur.read_u64()?;
            let h1 = cur.read_u64()?;
            if count > 2 {
                return Err(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "SetDescriptorHeaps count > 2",
                });
            }
            let handles = match count {
                0 => Vec::new(),
                1 => vec![h0],
                2 => vec![h0, h1],
                _ => unreachable!(),
            };
            Ok(DecodedCmd::SetDescriptorHeaps(handles))
        }
        CmdOp::SetGraphicsRoot32BitConstants | CmdOp::SetComputeRoot32BitConstants => {
            let _ = size_of::<CmdSetRoot32BitConstants>();
            let root_param = cur.read_u32()?;
            let num_32bit = cur.read_u32()?;
            let dest_offset = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            if dest_offset > 64
                || dest_offset
                    .checked_add(num_32bit)
                    .is_none_or(|end| end > 64)
            {
                return Err(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "root constants exceed 64 DWORD limit",
                });
            }
            let byte_count = (num_32bit as usize).checked_mul(4).ok_or(DecodeError::InvalidCount {
                chunk,
                offset,
                detail: "root constants overflow",
            })?;
            if byte_count > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: byte_count,
                    available: cur.remaining(),
                });
            }
            let mut words = Vec::with_capacity(num_32bit as usize);
            for _ in 0..num_32bit {
                words.push(cur.read_u32()?);
            }
            if op == CmdOp::SetGraphicsRoot32BitConstants {
                Ok(DecodedCmd::SetGraphicsRoot32BitConstants {
                    root_param,
                    dest_offset,
                    words,
                })
            } else {
                Ok(DecodedCmd::SetComputeRoot32BitConstants {
                    root_param,
                    dest_offset,
                    words,
                })
            }
        }
        CmdOp::SetGraphicsRootDescriptorTable | CmdOp::SetComputeRootDescriptorTable => {
            let _ = size_of::<CmdSetRootDescriptorTable>();
            let root_param = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let base_gpu_ptr = cur.read_u64()?;
            if op == CmdOp::SetGraphicsRootDescriptorTable {
                Ok(DecodedCmd::SetGraphicsRootDescriptorTable {
                    root_param,
                    base_gpu_ptr,
                })
            } else {
                Ok(DecodedCmd::SetComputeRootDescriptorTable {
                    root_param,
                    base_gpu_ptr,
                })
            }
        }
        CmdOp::SetGraphicsRootCbvSrvUav | CmdOp::SetComputeRootCbvSrvUav => {
            let _ = size_of::<CmdSetRootCbvSrvUav>();
            let root_param = cur.read_u32()?;
            let kind = cur.read_u32()?;
            let gpu_va = cur.read_u64()?;
            if op == CmdOp::SetGraphicsRootCbvSrvUav {
                Ok(DecodedCmd::SetGraphicsRootCbvSrvUav {
                    root_param,
                    kind,
                    gpu_va,
                })
            } else {
                Ok(DecodedCmd::SetComputeRootCbvSrvUav {
                    root_param,
                    kind,
                    gpu_va,
                })
            }
        }
        CmdOp::OmSetRenderTargets => {
            let _ = size_of::<CmdOmSetRenderTargets>();
            let num_rtvs = cur.read_u32()?;
            let has_dsv = cur.read_u32()?;
            if num_rtvs > 8 {
                return Err(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "num_rtvs > 8",
                });
            }
            let mut rtv_all = [0u64; 8];
            for r in &mut rtv_all {
                *r = cur.read_u64()?;
            }
            let dsv = cur.read_u64()?;
            let rtv_handles = rtv_all[..num_rtvs as usize].to_vec();
            let dsv_handle = if has_dsv != 0 && dsv != 0 { Some(dsv) } else { None };
            Ok(DecodedCmd::OmSetRenderTargets {
                rtv_handles,
                dsv_handle,
            })
        }
        CmdOp::ClearRenderTargetView => {
            let _ = size_of::<CmdClearRenderTargetView>();
            let rtv_handle = cur.read_u64()?;
            let color = cur.read_f32x4()?;
            let rect_count = cur.read_u32()?;
            let _pad_rect = cur.read_u32()?;
            let need = (rect_count as usize)
                .checked_mul(size_of::<ScissorWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "ClearRenderTargetView rect count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut rects = Vec::with_capacity(rect_count as usize);
            for _ in 0..rect_count {
                rects.push(ScissorWire {
                    left: cur.read_i32()?,
                    top: cur.read_i32()?,
                    right: cur.read_i32()?,
                    bottom: cur.read_i32()?,
                });
            }
            Ok(DecodedCmd::ClearRenderTargetView {
                rtv_handle,
                color,
                rects,
            })
        }
        CmdOp::ClearDepthStencilView => {
            let _ = size_of::<CmdClearDepthStencilView>();
            let dsv_handle = cur.read_u64()?;
            let flags = cur.read_u32()?;
            let stencil = cur.read_u8()?;
            let _p0 = cur.read_u8()?;
            let _p1 = cur.read_u8()?;
            let _p2 = cur.read_u8()?;
            let depth = cur.read_f32()?;
            let rect_count = cur.read_u32()?;
            let need = (rect_count as usize)
                .checked_mul(size_of::<ScissorWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "ClearDepthStencilView rect count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut rects = Vec::with_capacity(rect_count as usize);
            for _ in 0..rect_count {
                rects.push(ScissorWire {
                    left: cur.read_i32()?,
                    top: cur.read_i32()?,
                    right: cur.read_i32()?,
                    bottom: cur.read_i32()?,
                });
            }
            Ok(DecodedCmd::ClearDepthStencilView {
                dsv_handle,
                flags,
                stencil,
                depth,
                rects,
            })
        }
        CmdOp::IaSetPrimitiveTopology => {
            let _ = size_of::<CmdIaSetPrimitiveTopology>();
            let topology = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            Ok(DecodedCmd::IaSetPrimitiveTopology(topology))
        }
        CmdOp::IaSetVertexBuffers => {
            let _ = size_of::<CmdIaSetVertexBuffers>();
            let start_slot = cur.read_u32()?;
            let num_views = cur.read_u32()?;
            let need = (num_views as usize)
                .checked_mul(size_of::<VertexBufferViewWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "vertex buffer view count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut views = Vec::with_capacity(num_views as usize);
            for _ in 0..num_views {
                views.push(VertexBufferViewWire {
                    gpu_va: cur.read_u64()?,
                    size_bytes: cur.read_u32()?,
                    stride_bytes: cur.read_u32()?,
                });
            }
            Ok(DecodedCmd::IaSetVertexBuffers { start_slot, views })
        }
        CmdOp::IaSetIndexBuffer => {
            let _ = size_of::<CmdIaSetIndexBuffer>();
            Ok(DecodedCmd::IaSetIndexBuffer {
                gpu_va: cur.read_u64()?,
                size_bytes: cur.read_u32()?,
                format: cur.read_u32()?,
            })
        }
        CmdOp::RsSetViewports => {
            let _ = size_of::<CmdRsSetViewports>();
            let count = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let need = (count as usize)
                .checked_mul(size_of::<ViewportWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "viewport count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut vps = Vec::with_capacity(count as usize);
            for _ in 0..count {
                vps.push(ViewportWire {
                    x: cur.read_f32()?,
                    y: cur.read_f32()?,
                    w: cur.read_f32()?,
                    h: cur.read_f32()?,
                    min_z: cur.read_f32()?,
                    max_z: cur.read_f32()?,
                });
            }
            Ok(DecodedCmd::RsSetViewports(vps))
        }
        CmdOp::RsSetScissorRects => {
            let _ = size_of::<CmdRsSetScissorRects>();
            let count = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let need = (count as usize)
                .checked_mul(size_of::<ScissorWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "scissor count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut rects = Vec::with_capacity(count as usize);
            for _ in 0..count {
                rects.push(ScissorWire {
                    left: cur.read_i32()?,
                    top: cur.read_i32()?,
                    right: cur.read_i32()?,
                    bottom: cur.read_i32()?,
                });
            }
            Ok(DecodedCmd::RsSetScissorRects(rects))
        }
        CmdOp::OmSetBlendFactor => {
            let _ = size_of::<CmdOmSetBlendFactor>();
            Ok(DecodedCmd::OmSetBlendFactor(cur.read_f32x4()?))
        }
        CmdOp::OmSetStencilRef => {
            let _ = size_of::<CmdOmSetStencilRef>();
            let stencil_ref = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            Ok(DecodedCmd::OmSetStencilRef(stencil_ref))
        }
        CmdOp::DrawInstanced => {
            let _ = size_of::<CmdDrawInstanced>();
            Ok(DecodedCmd::DrawInstanced(CmdDrawInstanced {
                vertex_count: cur.read_u32()?,
                instance_count: cur.read_u32()?,
                start_vertex: cur.read_u32()?,
                start_instance: cur.read_u32()?,
            }))
        }
        CmdOp::DrawIndexedInstanced => {
            let _ = size_of::<CmdDrawIndexedInstanced>();
            let cmd = CmdDrawIndexedInstanced {
                index_count: cur.read_u32()?,
                instance_count: cur.read_u32()?,
                start_index: cur.read_u32()?,
                base_vertex: cur.read_i32()?,
                start_instance: cur.read_u32()?,
                _pad: cur.read_u32()?,
            };
            Ok(DecodedCmd::DrawIndexedInstanced(cmd))
        }
        CmdOp::Dispatch => {
            let _ = size_of::<CmdDispatch>();
            let cmd = CmdDispatch {
                x: cur.read_u32()?,
                y: cur.read_u32()?,
                z: cur.read_u32()?,
                _pad: cur.read_u32()?,
            };
            Ok(DecodedCmd::Dispatch(cmd))
        }
        CmdOp::ExecuteIndirect => {
            let _ = size_of::<CmdExecuteIndirect>();
            let cmd = CmdExecuteIndirect {
                cmd_sig_handle: cur.read_u64()?,
                max_count: cur.read_u32()?,
                _pad: cur.read_u32()?,
                arg_buf: cur.read_u64()?,
                arg_off: cur.read_u64()?,
                count_buf: cur.read_u64()?,
                count_off: cur.read_u64()?,
            };
            Ok(DecodedCmd::ExecuteIndirect(cmd))
        }
        CmdOp::CopyBufferRegion => {
            let _ = size_of::<CmdCopyBufferRegion>();
            Ok(DecodedCmd::CopyBufferRegion(CmdCopyBufferRegion {
                dst: cur.read_u64()?,
                dst_off: cur.read_u64()?,
                src: cur.read_u64()?,
                src_off: cur.read_u64()?,
                num_bytes: cur.read_u64()?,
            }))
        }
        CmdOp::CopyTextureRegion => {
            let _ = size_of::<CmdCopyTextureRegion>();
            Ok(DecodedCmd::CopyTextureRegion(CmdCopyTextureRegion {
                dst: cur.read_u64()?,
                src: cur.read_u64()?,
                dst_subresource: cur.read_u32()?,
                src_subresource: cur.read_u32()?,
                dst_x: cur.read_u32()?,
                dst_y: cur.read_u32()?,
                dst_z: cur.read_u32()?,
                src_x: cur.read_u32()?,
                src_y: cur.read_u32()?,
                src_z: cur.read_u32()?,
                width: cur.read_u32()?,
                height: cur.read_u32()?,
                depth: cur.read_u32()?,
                has_src_box: cur.read_u32()?,
                dst_kind: cur.read_u32()?,
                src_kind: cur.read_u32()?,
                footprint_offset: cur.read_u64()?,
                footprint_row_pitch: cur.read_u32()?,
                footprint_format: cur.read_u32()?,
                footprint_width: cur.read_u32()?,
                footprint_height: cur.read_u32()?,
                footprint_depth: cur.read_u32()?,
                _pad_end: cur.read_u32()?,
            }))
        }
        CmdOp::ResourceBarrier => {
            let _ = size_of::<CmdResourceBarrier>();
            let count = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let need = (count as usize)
                .checked_mul(size_of::<LegacyBarrierWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "barrier count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut barriers = Vec::with_capacity(count as usize);
            for _ in 0..count {
                barriers.push(LegacyBarrierWire {
                    kind: cur.read_u32()?,
                    flags: cur.read_u32()?,
                    resource: cur.read_u64()?,
                    resource_after: cur.read_u64()?,
                    subresource: cur.read_u32()?,
                    state_before: cur.read_u32()?,
                    state_after: cur.read_u32()?,
                    _pad: cur.read_u32()?,
                });
            }
            Ok(DecodedCmd::ResourceBarrier(barriers))
        }
        CmdOp::EnhancedBarrier => {
            let _ = size_of::<CmdEnhancedBarrier>();
            let num_groups = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let mut global = Vec::new();
            let mut buffer = Vec::new();
            let mut texture = Vec::new();
            for _ in 0..num_groups {
                let _ = size_of::<EnhancedBarrierGroupWire>();
                let barrier_type = cur.read_u32()?;
                let num_barriers = cur.read_u32()?;
                match barrier_type {
                    ENHANCED_BARRIER_GLOBAL => {
                        let need = (num_barriers as usize)
                            .checked_mul(size_of::<GlobalBarrierWire>())
                            .ok_or(DecodeError::InvalidCount {
                                chunk,
                                offset,
                                detail: "global barrier count overflow",
                            })?;
                        if need > cur.remaining() {
                            return Err(DecodeError::TruncatedPayload {
                                chunk,
                                offset,
                                expected: need,
                                available: cur.remaining(),
                            });
                        }
                        for _ in 0..num_barriers {
                            global.push(GlobalBarrierWire {
                                sync_before: cur.read_u32()?,
                                sync_after: cur.read_u32()?,
                                access_before: cur.read_u32()?,
                                access_after: cur.read_u32()?,
                            });
                        }
                    }
                    ENHANCED_BARRIER_BUFFER => {
                        let need = (num_barriers as usize)
                            .checked_mul(size_of::<BufferBarrierWire>())
                            .ok_or(DecodeError::InvalidCount {
                                chunk,
                                offset,
                                detail: "buffer barrier count overflow",
                            })?;
                        if need > cur.remaining() {
                            return Err(DecodeError::TruncatedPayload {
                                chunk,
                                offset,
                                expected: need,
                                available: cur.remaining(),
                            });
                        }
                        for _ in 0..num_barriers {
                            buffer.push(BufferBarrierWire {
                                sync_before: cur.read_u32()?,
                                sync_after: cur.read_u32()?,
                                access_before: cur.read_u32()?,
                                access_after: cur.read_u32()?,
                                resource: cur.read_u64()?,
                                offset: cur.read_u64()?,
                                size: cur.read_u64()?,
                            });
                        }
                    }
                    ENHANCED_BARRIER_TEXTURE => {
                        let need = (num_barriers as usize)
                            .checked_mul(size_of::<TextureBarrierWire>())
                            .ok_or(DecodeError::InvalidCount {
                                chunk,
                                offset,
                                detail: "texture barrier count overflow",
                            })?;
                        if need > cur.remaining() {
                            return Err(DecodeError::TruncatedPayload {
                                chunk,
                                offset,
                                expected: need,
                                available: cur.remaining(),
                            });
                        }
                        for _ in 0..num_barriers {
                            texture.push(TextureBarrierWire {
                                sync_before: cur.read_u32()?,
                                sync_after: cur.read_u32()?,
                                access_before: cur.read_u32()?,
                                access_after: cur.read_u32()?,
                                layout_before: cur.read_u32()?,
                                layout_after: cur.read_u32()?,
                                resource: cur.read_u64()?,
                                first_mip: cur.read_u32()?,
                                num_mips: cur.read_u32()?,
                                first_slice: cur.read_u32()?,
                                num_slices: cur.read_u32()?,
                                first_plane: cur.read_u32()?,
                                num_planes: cur.read_u32()?,
                                flags: cur.read_u32()?,
                                _pad: cur.read_u32()?,
                            });
                        }
                    }
                    other => {
                        return Err(DecodeError::UnknownEnhancedBarrierType {
                            chunk,
                            offset,
                            barrier_type: other,
                        });
                    }
                }
            }
            Ok(DecodedCmd::EnhancedBarrier {
                global,
                buffer,
                texture,
            })
        }
        CmdOp::BeginQuery => {
            let _ = size_of::<CmdQueryOp>();
            Ok(DecodedCmd::BeginQuery(CmdQueryOp {
                query_heap: cur.read_u64()?,
                query_type: cur.read_u32()?,
                index: cur.read_u32()?,
            }))
        }
        CmdOp::EndQuery => {
            let _ = size_of::<CmdQueryOp>();
            Ok(DecodedCmd::EndQuery(CmdQueryOp {
                query_heap: cur.read_u64()?,
                query_type: cur.read_u32()?,
                index: cur.read_u32()?,
            }))
        }
        CmdOp::ResolveQueryData => {
            let _ = size_of::<CmdResolveQueryData>();
            Ok(DecodedCmd::ResolveQueryData(CmdResolveQueryData {
                query_heap: cur.read_u64()?,
                query_type: cur.read_u32()?,
                start_index: cur.read_u32()?,
                count: cur.read_u32()?,
                _pad: cur.read_u32()?,
                dst_resource: cur.read_u64()?,
                aligned_dst_offset: cur.read_u64()?,
            }))
        }
        CmdOp::ClearUnorderedAccessView => {
            let _ = size_of::<CmdClearUnorderedAccessView>();
            let resource = cur.read_u64()?;
            let cpu_handle = cur.read_u64()?;
            let values = [
                cur.read_u32()?,
                cur.read_u32()?,
                cur.read_u32()?,
                cur.read_u32()?,
            ];
            let is_float = cur.read_u32()? != 0;
            let num_rects = cur.read_u32()?;
            let need = (num_rects as usize)
                .checked_mul(size_of::<ScissorWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "ClearUnorderedAccessView rect count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut rects = Vec::with_capacity(num_rects as usize);
            for _ in 0..num_rects {
                rects.push(ScissorWire {
                    left: cur.read_i32()?,
                    top: cur.read_i32()?,
                    right: cur.read_i32()?,
                    bottom: cur.read_i32()?,
                });
            }
            Ok(DecodedCmd::ClearUnorderedAccessView {
                resource,
                cpu_handle,
                values,
                is_float,
                rects,
            })
        }
        CmdOp::ResolveSubresource => {
            let _ = size_of::<CmdResolveSubresource>();
            Ok(DecodedCmd::ResolveSubresource(CmdResolveSubresource {
                dst: cur.read_u64()?,
                src: cur.read_u64()?,
                dst_subresource: cur.read_u32()?,
                src_subresource: cur.read_u32()?,
                format: cur.read_u32()?,
                _pad: cur.read_u32()?,
            }))
        }
        CmdOp::SetPredication => {
            let _ = size_of::<CmdSetPredication>();
            Ok(DecodedCmd::SetPredication(CmdSetPredication {
                resource: cur.read_u64()?,
                offset: cur.read_u64()?,
                op: cur.read_u32()?,
                _pad: cur.read_u32()?,
            }))
        }
        CmdOp::SoSetTargets => {
            let _ = size_of::<CmdSoSetTargets>();
            let start_slot = cur.read_u32()?;
            let num_views = cur.read_u32()?;
            let mut views = [StreamOutputViewWire::default(); 4];
            for v in &mut views {
                v.buffer_location = cur.read_u64()?;
                v.size_in_bytes = cur.read_u64()?;
                v.buffer_filled_size_location = cur.read_u64()?;
            }
            Ok(DecodedCmd::SoSetTargets(CmdSoSetTargets {
                start_slot,
                num_views,
                views,
            }))
        }
        CmdOp::EndRenderPass => Ok(DecodedCmd::EndRenderPass),
        CmdOp::WriteBufferImmediate => {
            let _ = size_of::<CmdWriteBufferImmediate>();
            let count = cur.read_u32()?;
            let _pad = cur.read_u32()?;
            let need = (count as usize)
                .checked_mul(size_of::<WriteBufferImmediateParamWire>())
                .ok_or(DecodeError::InvalidCount {
                    chunk,
                    offset,
                    detail: "WriteBufferImmediate param count overflow",
                })?;
            if need > cur.remaining() {
                return Err(DecodeError::TruncatedPayload {
                    chunk,
                    offset,
                    expected: need,
                    available: cur.remaining(),
                });
            }
            let mut params = Vec::with_capacity(count as usize);
            for _ in 0..count {
                params.push(WriteBufferImmediateParamWire {
                    dest_gpu_va: cur.read_u64()?,
                    value: cur.read_u32()?,
                    mode: cur.read_u32()?,
                });
            }
            Ok(DecodedCmd::WriteBufferImmediate(params))
        }
    }
}
