//! D3D12 CommandQueue backed by `MTL4CommandQueue` + monotonic `MTLSharedEvent` epochs.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use mt4_hal::{Mt4CommandBuffer, Mt4CommandQueue, Mt4Drawable};

use crate::command_list::{CmdListPhase, CommandListState};
use crate::device::DeviceState;
use crate::fence::FenceState;
use crate::retire::QueueTracker;
use crate::status::{Mt4Error, Mt4Result};

static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(1);

pub struct CommandQueueState {
    pub device: Arc<DeviceState>,
    pub hal: Mt4CommandQueue,
    pub queue_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub tracker: Arc<QueueTracker>,
    execute_lock: Mutex<()>,
}

impl CommandQueueState {
    pub fn new(
        device: Arc<DeviceState>,
        queue_type: u32,
        priority: i32,
        flags: u32,
    ) -> Mt4Result<Self> {
        let hal = device.hal.new_command_queue(Some("mt4_cmd_queue"))?;
        hal.add_residency_set(device.residency.residency_set());

        let event = device.hal.new_shared_event()?;
        let id = NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed);
        let tracker = Arc::new(QueueTracker::new(id, event));
        device.register_queue(tracker.clone());

        Ok(Self {
            device,
            hal,
            queue_type,
            priority,
            flags,
            tracker,
            execute_lock: Mutex::new(()),
        })
    }

    pub fn execute_command_lists(&self, lists: &[Arc<CommandListState>]) -> Mt4Result<()> {
        if lists.is_empty() {
            return Ok(());
        }

        // Reject duplicate command lists in a single ExecuteCommandLists batch to prevent mutex deadlock.
        let mut seen = HashSet::with_capacity(lists.len());
        for l in lists {
            let ptr = Arc::as_ptr(l) as usize;
            if !seen.insert(ptr) {
                return Err(Mt4Error::InvalidArg(
                    "duplicate command list in ExecuteCommandLists".into(),
                ));
            }
        }

        let _exec_guard = self.execute_lock.lock().unwrap();

        // Commit residency updates and reclaim retired GPU resources before commit.
        self.device.residency.commit_pending();
        self.device.retirement.collect();

        // Acquire list mutexes in canonical pointer order (prevents AB/BA deadlock across threads),
        // then restore original batch order for GPU submission.
        let mut order: Vec<usize> = (0..lists.len()).collect();
        order.sort_by_key(|&i| Arc::as_ptr(&lists[i]) as usize);

        let mut locked = Vec::with_capacity(lists.len());
        for idx in order {
            let l = &lists[idx];
            let mut g = l.inner.lock().unwrap();
            if g.phase != CmdListPhase::Closed {
                return Err(Mt4Error::InvalidArg(
                    "ExecuteCommandLists called on unclosed CommandList".into(),
                ));
            }
            if g.active_bundle.as_ref().is_some_and(|b| b.committed) {
                l.re_encode_locked(&mut g)?;
            }
            if g.active_bundle.is_none() {
                return Err(Mt4Error::Fail("closed CommandList missing command buffer".into()));
            }
            locked.push((idx, g));
        }
        locked.sort_by_key(|(idx, _)| *idx);

        // Commit any scratch buffer additions produced by re-encoding before queue commit.
        self.device.residency.commit_pending();

        let cb_refs: Vec<&Mt4CommandBuffer> = locked
            .iter()
            .map(|(_, g)| &g.active_bundle.as_ref().unwrap().cmd_buf)
            .collect();

        let epoch = self.tracker.next_epoch();
        self.hal.commit(&cb_refs);
        self.hal.signal_event(&self.tracker.event, epoch);
        self.tracker.mark_submitted(epoch);

        for (_, g) in &mut locked {
            let alloc = g.allocator.clone();
            if let Some(bundle) = g.active_bundle.as_mut() {
                bundle.committed = true;
                bundle.tag_in_flight(&self.tracker, epoch);
            }
            alloc.record_epoch(&self.tracker, epoch);
        }

        Ok(())
    }

    pub fn execute_present(&self, drawable: &Mt4Drawable, cmd_buf: &Mt4CommandBuffer) -> u64 {
        let _exec_guard = self.execute_lock.lock().unwrap();
        self.device.residency.commit_pending();
        self.hal.wait_drawable(drawable);
        self.hal.commit(&[cmd_buf]);
        self.hal.signal_drawable(drawable);

        let epoch = self.tracker.next_epoch();
        self.hal.signal_event(&self.tracker.event, epoch);
        self.tracker.mark_submitted(epoch);
        epoch
    }

    pub fn execute_internal(&self, cmd_buf: &Mt4CommandBuffer) -> u64 {
        let _exec_guard = self.execute_lock.lock().unwrap();
        self.device.residency.commit_pending();
        self.hal.commit(&[cmd_buf]);

        let epoch = self.tracker.next_epoch();
        self.hal.signal_event(&self.tracker.event, epoch);
        self.tracker.mark_submitted(epoch);
        epoch
    }

    pub fn signal(&self, fence: &Arc<FenceState>, value: u64) {
        let _exec_guard = self.execute_lock.lock().unwrap();
        let epoch = self.tracker.next_epoch();
        self.hal.signal_event(&self.tracker.event, epoch);
        self.tracker.mark_submitted(epoch);
        fence.queue_signal_on_tracker(&self.tracker, epoch, value);
    }

    pub fn wait(&self, fence: &Arc<FenceState>, value: u64) -> Mt4Result<()> {
        let _exec_guard = self.execute_lock.lock().unwrap();
        fence.queue_wait(&self.device.hal, &self.hal, value)
    }
}

impl Drop for CommandQueueState {
    fn drop(&mut self) {
        self.device.unregister_queue(&self.tracker);
    }
}
