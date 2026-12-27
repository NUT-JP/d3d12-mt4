//! `MTLResidencySet` manager with deduplicated refcounting and multi-queue epoch-deferred removal.

use core::any::Any;
use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mt4_hal::{Mt4Allocation, Mt4Device, Mt4ResidencySet};

use crate::retire::{snapshot_active_epochs, QueueTracker};
use crate::status::Mt4Result;

struct RetiredAllocation {
    epochs: Vec<(Arc<QueueTracker>, u64)>,
    raw: usize,
    keep_alive: Box<dyn Any + Send + Sync>,
}

#[derive(Default)]
struct AllocEntry {
    active_refs: usize,
    resident_in_set: bool,
    pending_add: bool,
}

#[derive(Default)]
struct ResidencyState {
    entries: HashMap<usize, AllocEntry>,
    pending_adds: Vec<usize>,
    pending_removes: Vec<RetiredAllocation>,
}

pub struct ResidencyManager {
    set: Mt4ResidencySet,
    set_lock: Mutex<()>,
    state: Mutex<ResidencyState>,
}

impl ResidencyManager {
    pub fn new(device: &Mt4Device, initial_capacity: u32) -> Mt4Result<Self> {
        let set = device.new_residency_set(initial_capacity, Some("mt4_global_residency"))?;
        Ok(Self {
            set,
            set_lock: Mutex::new(()),
            state: Mutex::new(ResidencyState::default()),
        })
    }

    pub fn residency_set(&self) -> &Mt4ResidencySet {
        &self.set
    }

    /// Registers an allocation for residency on the next `commit_pending()`.
    /// Repeated calls for the same Metal allocation deduplicate the `MTLResidencySet` add
    /// and increment an internal reference count.
    pub fn add_allocation(&self, alloc: &dyn Mt4Allocation) {
        self.add_raw_allocation(alloc.allocation_raw() as usize);
    }

    /// Raw-pointer equivalent of `add_allocation` for internal wrappers.
    pub fn add_raw_allocation(&self, raw: usize) {
        if raw == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap();
        let queue_add = {
            let entry = st.entries.entry(raw).or_default();
            entry.active_refs += 1;
            if !entry.resident_in_set && !entry.pending_add {
                entry.pending_add = true;
                true
            } else {
                false
            }
        };
        if queue_add {
            st.pending_adds.push(raw);
        }
    }

    /// Defers release of one reference (and drop of `keep_alive`) until all active queues
    /// complete their currently submitted epochs. Removes from `MTLResidencySet` only once
    /// the allocation's active reference count reaches zero.
    pub fn retire_allocation(
        &self,
        queues: &[Arc<QueueTracker>],
        raw: usize,
        keep_alive: Box<dyn Any + Send + Sync>,
    ) {
        if raw == 0 {
            drop(keep_alive);
            return;
        }
        let epochs = snapshot_active_epochs(queues);

        let mut st = self.state.lock().unwrap();
        st.pending_removes.push(RetiredAllocation {
            epochs,
            raw,
            keep_alive,
        });
    }

    /// Flushes deduplicated additions and matured removals to `MTLResidencySet` in a single
    /// mutex-guarded batch per `ExecuteCommandLists`.
    pub fn commit_pending(&self) {
        let mut adds: Vec<*mut c_void> = Vec::new();
        let mut removes: Vec<*mut c_void> = Vec::new();
        let mut ready_keep_alives: Vec<Box<dyn Any + Send + Sync>> = Vec::new();

        // Lock order: always `set_lock` -> `state` so concurrent `commit_pending()` calls
        // never reorder `addAllocations:` vs `removeAllocations:` on the underlying set.
        {
            let _set_guard = self.set_lock.lock().unwrap();
            {
                let mut st = self.state.lock().unwrap();

                // 1. Drain matured retirements first so allocations retired before ever being
                // committed cancel cleanly without touching MTLResidencySet.
                if !st.pending_removes.is_empty() {
                    let existing = core::mem::take(&mut st.pending_removes);
                    let mut still_waiting = Vec::with_capacity(existing.len());
                    for item in existing {
                        if item
                            .epochs
                            .iter()
                            .all(|(q, epoch)| q.is_epoch_complete(*epoch))
                        {
                            ready_keep_alives.push(item.keep_alive);
                            if let Some(entry) = st.entries.get_mut(&item.raw) {
                                entry.active_refs = entry.active_refs.saturating_sub(1);
                                if entry.active_refs == 0 {
                                    if entry.resident_in_set {
                                        removes.push(item.raw as *mut c_void);
                                    }
                                    st.entries.remove(&item.raw);
                                }
                            }
                        } else {
                            still_waiting.push(item);
                        }
                    }
                    st.pending_removes = still_waiting;
                }

                // 2. Collect deduplicated additions that are still live.
                if !st.pending_adds.is_empty() {
                    let raw_adds = core::mem::take(&mut st.pending_adds);
                    for raw in raw_adds {
                        if let Some(entry) = st.entries.get_mut(&raw) {
                            if entry.pending_add && !entry.resident_in_set && entry.active_refs > 0
                            {
                                entry.pending_add = false;
                                entry.resident_in_set = true;
                                adds.push(raw as *mut c_void);
                            } else {
                                entry.pending_add = false;
                            }
                        }
                    }
                }
            }

            if !adds.is_empty() || !removes.is_empty() {
                if !adds.is_empty() {
                    self.set.add_raw_allocations(&adds);
                }
                if !removes.is_empty() {
                    self.set.remove_raw_allocations(&removes);
                }
                self.set.commit();
            }
        }

        // Only drop underlying MTLBuffer/MTLTexture AFTER remove_allocations + commit finished.
        drop(ready_keep_alives);
    }

    pub fn allocation_count(&self) -> u64 {
        let _guard = self.set_lock.lock().unwrap();
        self.set.allocation_count()
    }

    pub fn active_ref_count(&self, raw: usize) -> usize {
        self.state
            .lock()
            .unwrap()
            .entries
            .get(&raw)
            .map_or(0, |e| e.active_refs)
    }

    pub fn is_resident(&self, raw: usize) -> bool {
        self.state
            .lock()
            .unwrap()
            .entries
            .get(&raw)
            .is_some_and(|e| e.resident_in_set)
    }

    pub fn pending_add_count(&self) -> usize {
        self.state.lock().unwrap().pending_adds.len()
    }

    pub fn pending_remove_count(&self) -> usize {
        self.state.lock().unwrap().pending_removes.len()
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use mt4_hal::{Mt4Device, Mt4ResourceOptions};

    use super::*;

    struct DropFlag {
        _keep: Mt4BufferKeepAlive,
        dropped: Arc<AtomicBool>,
    }

    struct Mt4BufferKeepAlive(#[allow(dead_code)] mt4_hal::Mt4Buffer);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    #[test]
    fn residency_deduplication_and_alias_refcounting() {
        let dev = Mt4Device::create_system_default().unwrap();
        let mgr = ResidencyManager::new(&dev, 16).unwrap();

        let buf = dev
            .new_buffer(256, Mt4ResourceOptions::STORAGE_MODE_SHARED)
            .unwrap();
        let raw = buf.allocation_raw() as usize;

        // Add same allocation twice (two aliases).
        mgr.add_allocation(&buf);
        mgr.add_allocation(&buf);
        assert_eq!(mgr.active_ref_count(raw), 2);
        assert_eq!(mgr.pending_add_count(), 1);

        mgr.commit_pending();
        assert_eq!(mgr.allocation_count(), 1);
        assert!(mgr.is_resident(raw));

        // Retire first alias with no pending queues -> keep_alive drops, but allocation stays resident.
        let dropped_1 = Arc::new(AtomicBool::new(false));
        mgr.retire_allocation(
            &[],
            raw,
            Box::new(DropFlag {
                _keep: Mt4BufferKeepAlive(buf.clone()),
                dropped: dropped_1.clone(),
            }),
        );
        mgr.commit_pending();
        assert!(dropped_1.load(Ordering::Acquire));
        assert_eq!(mgr.active_ref_count(raw), 1);
        assert_eq!(mgr.allocation_count(), 1);
        assert!(mgr.is_resident(raw));

        // Retire second (last) alias -> removed from MTLResidencySet and dropped.
        let dropped_2 = Arc::new(AtomicBool::new(false));
        mgr.retire_allocation(
            &[],
            raw,
            Box::new(DropFlag {
                _keep: Mt4BufferKeepAlive(buf),
                dropped: dropped_2.clone(),
            }),
        );
        mgr.commit_pending();
        assert!(dropped_2.load(Ordering::Acquire));
        assert_eq!(mgr.active_ref_count(raw), 0);
        assert_eq!(mgr.allocation_count(), 0);
        assert!(!mgr.is_resident(raw));
    }

    #[test]
    fn residency_multi_queue_epoch_deferral_on_real_metal4() {
        let dev = Mt4Device::create_system_default().unwrap();
        let mgr = ResidencyManager::new(&dev, 16).unwrap();

        let queue_a = dev.new_command_queue(Some("res_test_qa")).unwrap();
        let queue_b = dev.new_command_queue(Some("res_test_qb")).unwrap();
        queue_a.add_residency_set(mgr.residency_set());
        queue_b.add_residency_set(mgr.residency_set());

        let ev_a = dev.new_shared_event().unwrap();
        let ev_b = dev.new_shared_event().unwrap();
        let tracker_a = Arc::new(QueueTracker::new(1, ev_a.clone()));
        let tracker_b = Arc::new(QueueTracker::new(2, ev_b.clone()));
        let queues = vec![tracker_a.clone(), tracker_b.clone()];

        // Gate Queue B on a fence so epoch B stays incomplete on the real GPU until we release it.
        let gate = dev.new_shared_event().unwrap();
        let buf = dev
            .new_buffer(4096, Mt4ResourceOptions::STORAGE_MODE_SHARED)
            .unwrap();
        let raw = buf.allocation_raw() as usize;
        mgr.add_allocation(&buf);
        mgr.commit_pending();
        assert_eq!(mgr.allocation_count(), 1);

        // Execute minimal empty command buffers on Queue A (unblocked) and Queue B (gated).
        let mut alloc_a = dev.new_command_allocator(Some("alloc_a")).unwrap();
        let mut cb_a = dev.new_command_buffer().unwrap();
        cb_a.begin(&mut alloc_a);
        cb_a.use_residency_set(mgr.residency_set());
        cb_a.end();

        let mut alloc_b = dev.new_command_allocator(Some("alloc_b")).unwrap();
        let mut cb_b = dev.new_command_buffer().unwrap();
        cb_b.begin(&mut alloc_b);
        cb_b.use_residency_set(mgr.residency_set());
        cb_b.end();

        let epoch_a = tracker_a.next_epoch();
        queue_a.commit(&[&cb_a]);
        queue_a.signal_event(&ev_a, epoch_a);
        tracker_a.mark_submitted(epoch_a);

        let epoch_b = tracker_b.next_epoch();
        queue_b.wait_event(&gate, 1);
        queue_b.commit(&[&cb_b]);
        queue_b.signal_event(&ev_b, epoch_b);
        tracker_b.mark_submitted(epoch_b);

        // Wait for Queue A to finish while Queue B is still blocked on `gate`.
        assert!(tracker_a.wait_epoch(epoch_a, 5_000));
        assert!(!tracker_b.is_epoch_complete(epoch_b));

        // Retire allocation across both queues.
        let dropped = Arc::new(AtomicBool::new(false));
        mgr.retire_allocation(
            &queues,
            raw,
            Box::new(DropFlag {
                _keep: Mt4BufferKeepAlive(buf),
                dropped: dropped.clone(),
            }),
        );

        // Commit while Queue A is complete but Queue B is STILL incomplete -> must remain resident!
        mgr.commit_pending();
        assert_eq!(mgr.allocation_count(), 1);
        assert_eq!(mgr.pending_remove_count(), 1);
        assert!(mgr.is_resident(raw));
        assert!(!dropped.load(Ordering::Acquire));

        // Unblock Queue B and wait for GPU completion.
        gate.set_signaled_value(1);
        assert!(tracker_b.wait_epoch(epoch_b, 5_000));

        // Now both queues completed -> commit_pending removes from MTLResidencySet and drops keep_alive.
        mgr.commit_pending();
        assert_eq!(mgr.allocation_count(), 0);
        assert_eq!(mgr.pending_remove_count(), 0);
        assert!(!mgr.is_resident(raw));
        assert!(dropped.load(Ordering::Acquire));
    }
}
