//! Lock-free parallel Metal 4 command buffer recording across N worker threads.

use mt4_hal::{ArgumentTableDescriptor, HalError, Mt4Device, Mt4ResourceOptions, Mt4Size};

const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Params { uint lane; };

kernel void write_lane(
    constant Params &p [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    dst[gid] = (p.lane << 16) | gid;
}
"#;

fn main() -> Result<(), HalError> {
    const LANES: usize = 4;
    const ELEMS: usize = 256;
    let byte_len = (ELEMS * core::mem::size_of::<u32>()) as u64;

    let dev = Mt4Device::create_system_default()?;
    let queue = dev.new_command_queue(Some("parallel_queue"))?;
    let compiler = dev.new_compiler(None, Some("parallel_compiler"))?;
    let lib = compiler.new_library_with_source(MSL_SOURCE, Some("parallel_lib"))?;
    let pso = compiler.new_compute_pipeline(&lib, "write_lane", &[])?;

    let mut param_bufs = Vec::with_capacity(LANES);
    let mut out_bufs = Vec::with_capacity(LANES);
    let res = dev.new_residency_set((LANES * 2) as u32, Some("parallel_res"))?;
    for lane in 0..LANES {
        let pbuf = dev.new_buffer_with_bytes(
            &(lane as u32).to_le_bytes(),
            Mt4ResourceOptions::STORAGE_MODE_SHARED,
        )?;
        let obuf = dev.new_buffer(byte_len, Mt4ResourceOptions::STORAGE_MODE_SHARED)?;
        res.add_allocations(&[&pbuf, &obuf]);
        param_bufs.push(pbuf);
        out_bufs.push(obuf);
    }
    res.commit();
    queue.add_residency_set(&res);

    // Record all LANES command buffers concurrently on separate OS threads with zero locks.
    let recorded: Vec<_> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(LANES);
        for lane in 0..LANES {
            let dev_ref = &dev;
            let pso_ref = &pso;
            let p_va = param_bufs[lane].gpu_address();
            let o_va = out_bufs[lane].gpu_address();
            handles.push(s.spawn(move || -> Result<_, HalError> {
                let mut alloc = dev_ref.new_command_allocator(None)?;
                let mut cb = dev_ref.new_command_buffer()?;
                let mut table = dev_ref.new_argument_table(&ArgumentTableDescriptor {
                    max_buffer_bind_count: 4,
                    ..Default::default()
                })?;
                table.set_address(p_va, 0);
                table.set_address(o_va, 1);

                cb.begin(&mut alloc);
                {
                    let mut enc = cb.compute_encoder()?;
                    enc.set_pipeline_state(pso_ref);
                    enc.set_argument_table(Some(&table));
                    enc.dispatch_threadgroups(
                        Mt4Size { width: 4, height: 1, depth: 1 },
                        Mt4Size { width: 64, height: 1, depth: 1 },
                    );
                    enc.end();
                }
                cb.end();
                Ok((alloc, cb, table))
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panic"))
            .collect::<Result<Vec<_>, _>>()
    })?;

    let cb_refs: Vec<_> = recorded.iter().map(|(_, cb, _)| cb).collect();
    let ev = dev.new_shared_event()?;
    queue.commit(&cb_refs);
    queue.signal_event(&ev, 1);
    assert!(ev.wait_until_signaled(1, 5_000), "parallel batch timed out");

    for (lane, buf) in out_bufs.iter().enumerate() {
        let raw = unsafe { buf.as_slice().expect("shared slice") };
        let words: &[u32] = unsafe { core::slice::from_raw_parts(raw.as_ptr() as *const u32, ELEMS) };
        for (i, &v) in words.iter().enumerate() {
            assert_eq!(v, ((lane as u32) << 16) | (i as u32));
        }
    }
    println!("Recorded and verified {LANES} parallel Metal 4 command buffers ({} total elements).", LANES * ELEMS);
    Ok(())
}
