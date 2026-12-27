use core::mem::size_of;
use std::path::Path;

use mt4_wire::*;

#[test]
fn handle_encoding_and_null() {
    let null_h = Handle::<DeviceTag>::null();
    assert!(null_h.is_null());
    assert_eq!(null_h.raw(), 0);
    assert_eq!(null_h.slot_index(), 0);
    assert_eq!(null_h.generation(), 0);

    let h = Handle::<ResourceTag>::from_parts(42, 7);
    assert!(!h.is_null());
    assert_eq!(h.slot_index(), 42);
    assert_eq!(h.generation(), 7);
    assert_eq!(size_of::<Handle<ResourceTag>>(), 8);
}

#[test]
fn command_header_and_payload_alignments() {
    assert_eq!(size_of::<CmdHeader>(), 8);
    assert_eq!(size_of::<ChunkSlice>(), 16);
    assert_eq!(size_of::<CmdSetHandle>() % 8, 0);
    assert_eq!(size_of::<CmdSetDescriptorHeaps>() % 8, 0);
    assert_eq!(size_of::<CmdSetRoot32BitConstants>() % 8, 0);
    assert_eq!(size_of::<CmdSetRootDescriptorTable>() % 8, 0);
    assert_eq!(size_of::<CmdSetRootCbvSrvUav>() % 8, 0);
    assert_eq!(size_of::<CmdOmSetRenderTargets>() % 8, 0);
    assert_eq!(size_of::<CmdClearRenderTargetView>() % 8, 0);
    assert_eq!(size_of::<CmdClearDepthStencilView>() % 8, 0);
    assert_eq!(size_of::<CmdIaSetPrimitiveTopology>() % 8, 0);
    assert_eq!(size_of::<VertexBufferViewWire>() % 8, 0);
    assert_eq!(size_of::<CmdIaSetVertexBuffers>() % 8, 0);
    assert_eq!(size_of::<CmdIaSetIndexBuffer>() % 8, 0);
    assert_eq!(size_of::<ViewportWire>() % 8, 0);
    assert_eq!(size_of::<CmdRsSetViewports>() % 8, 0);
    assert_eq!(size_of::<ScissorWire>() % 8, 0);
    assert_eq!(size_of::<CmdRsSetScissorRects>() % 8, 0);
    assert_eq!(size_of::<CmdOmSetBlendFactor>() % 8, 0);
    assert_eq!(size_of::<CmdOmSetStencilRef>() % 8, 0);
    assert_eq!(size_of::<CmdDrawInstanced>() % 8, 0);
    assert_eq!(size_of::<CmdDrawIndexedInstanced>() % 8, 0);
    assert_eq!(size_of::<CmdDispatch>() % 8, 0);
    assert_eq!(size_of::<CmdExecuteIndirect>() % 8, 0);
    assert_eq!(size_of::<CmdCopyBufferRegion>() % 8, 0);
    assert_eq!(size_of::<CmdCopyTextureRegion>() % 8, 0);
    assert_eq!(size_of::<LegacyBarrierWire>() % 8, 0);
    assert_eq!(size_of::<CmdResourceBarrier>() % 8, 0);
    assert_eq!(size_of::<EnhancedBarrierGroupWire>() % 8, 0);
    assert_eq!(size_of::<GlobalBarrierWire>() % 8, 0);
    assert_eq!(size_of::<BufferBarrierWire>() % 8, 0);
    assert_eq!(size_of::<TextureBarrierWire>() % 8, 0);
    assert_eq!(size_of::<CmdEnhancedBarrier>() % 8, 0);
    assert_eq!(size_of::<CmdQueryOp>() % 8, 0);
    assert_eq!(size_of::<CmdResolveQueryData>() % 8, 0);
}

#[test]
fn wire_h_matches_generator() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wire_h_path = manifest_dir.join("../../pe/include/wire.h");
    let on_disk = std::fs::read_to_string(&wire_h_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", wire_h_path.display()));
    let generated = mt4_wire::generate_c_header();
    assert_eq!(
        on_disk, generated,
        "pe/include/wire.h is out of sync; regenerate with `cargo run -p mt4-wire --bin gen-wire-h > pe/include/wire.h`"
    );
}
