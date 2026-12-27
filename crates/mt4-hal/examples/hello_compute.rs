//! Minimal standalone Metal 4 compute + copy + readback example using `mt4-hal`.

use mt4_hal::{
    ArgumentTableDescriptor, HalError, Mt4Device, Mt4ResourceOptions, Mt4Size, Mt4Stages,
    Mt4VisibilityOptions,
};

const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void iota_square(
    device uint *dst [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = gid * gid + 1u;
}
"#;

fn main() -> Result<(), HalError> {
    let dev = Mt4Device::create_system_default()?;
    println!("Metal 4 device: {}", dev.name());

    let queue = dev.new_command_queue(Some("hello_compute"))?;
    let compiler = dev.new_compiler(None, Some("hello_compiler"))?;
    let lib = compiler.new_library_with_source(MSL_SOURCE, Some("hello_lib"))?;
    let pso = compiler.new_compute_pipeline(&lib, "iota_square", &[])?;

    const N: usize = 64;
    let byte_len = (N * core::mem::size_of::<u32>()) as u64;
    let gpu_buf = dev.new_buffer(byte_len, Mt4ResourceOptions::STORAGE_MODE_PRIVATE)?;
    let readback = dev.new_buffer(byte_len, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;

    let res = dev.new_residency_set(8, Some("hello_residency"))?;
    res.add_allocations(&[&gpu_buf, &readback]);
    res.commit();
    queue.add_residency_set(&res);

    let mut alloc = dev.new_command_allocator(Some("hello_alloc"))?;
    let mut cb = dev.new_command_buffer()?;
    let mut table = dev.new_argument_table(&ArgumentTableDescriptor {
        max_buffer_bind_count: 4,
        ..Default::default()
    })?;
    table.set_address(gpu_buf.gpu_address(), 0);

    // Unified Metal 4 compute + blit encoder with a single intra-encoder barrier.
    cb.begin(&mut alloc);
    {
        let mut enc = cb.compute_encoder()?;
        enc.set_pipeline_state(&pso);
        enc.set_argument_table(Some(&table));
        enc.dispatch_threadgroups(
            Mt4Size { width: 1, height: 1, depth: 1 },
            Mt4Size { width: N as u64, height: 1, depth: 1 },
        );
        enc.barrier_after_encoder_stages(
            Mt4Stages::DISPATCH,
            Mt4Stages::BLIT,
            Mt4VisibilityOptions::DEVICE,
        );
        enc.copy_buffer_to_buffer(&gpu_buf, 0, &readback, 0, byte_len)?;
        enc.end();
    }
    cb.end();

    let ev = dev.new_shared_event()?;
    queue.commit(&[&cb]);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "GPU work timed out");

    let raw = unsafe { readback.as_slice().expect("shared buffer cpu_ptr") };
    let words: &[u32] = unsafe { core::slice::from_raw_parts(raw.as_ptr() as *const u32, N) };
    for (i, &v) in words.iter().enumerate() {
        let expected = (i as u32) * (i as u32) + 1;
        assert_eq!(v, expected, "mismatch at index {i}");
    }
    println!("Verified {N} GPU-computed elements (0..{N}: first={}, last={})", words[0], words[N - 1]);
    Ok(())
}
