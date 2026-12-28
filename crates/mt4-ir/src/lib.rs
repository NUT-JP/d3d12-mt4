//! Pure Safe Rust D3D12 command stream decoder, pass optimizer, and Metal 4 barrier resolver.

#![forbid(unsafe_code)]

pub mod barrier;
pub mod decode;
pub mod pass;

pub use barrier::{
    legacy_state_is_potential_read, resolve_enhanced_barriers, resolve_legacy_barrier,
    stages_from_barrier_access, stages_from_barrier_layout, stages_from_barrier_sync,
    stages_from_legacy_state, BarrierScope, Mt4Barrier, Mt4Stages,
};
pub use decode::{decode_command_chunks, DecodeError, DecodedCmd};
pub use pass::{
    compile_command_stream, ColorAttachmentIR, CompiledComputePass, CompiledPass,
    CompiledRenderPass, ComputeCmd, ComputeStateSnapshot, DepthAttachmentIR,
    GraphicsStateSnapshot, LoadAction, PredicationState, RenderCmd, ResourceKind,
    ResourceLayoutInfo, ResourceLayoutLookup, RootBindingValue, StencilAttachmentIR, StoreAction,
};
