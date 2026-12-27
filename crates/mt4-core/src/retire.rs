//! Monotonic queue epoch tracking and fence-deferred resource reclamation.

use core::any::Any;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mt4_hal::Mt4SharedEvent;

/// Per-queue monotonic GPU epoch tracker backed by an internal `MTLSharedEvent`.
pub struct QueueTracker {
    pub id: u64,
    pub event: Mt4SharedEvent,
    next_epoch: AtomicU64,
    last_submitted: AtomicU64,
}

impl QueueTracker {
    pub fn new(id: u64, event: Mt4SharedEvent) -> Self {
        let current = event.signaled_value();
        Self {
            id,
            event,
            next_epoch: AtomicU64::new(current.saturating_add(1).max(1)),
            last_submitted: AtomicU64::new(current),
        }
    }

    #[inline]
    pub fn next_epoch(&self) -> u64 {
        self.next_epoch.fetch_add(1, Ordering::AcqRel)
    }

    #[inline]
    pub fn mark_submitted(&self, epoch: u64) {
        self.last_submitted.fetch_max(epoch, Ordering::AcqRel);
    }

    #[inline]
    pub fn last_submitted(&self) -> u64 {
        self.last_submitted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn completed_value(&self) -> u64 {
        self.event.signaled_value()
    }

    #[inline]
    pub fn is_epoch_complete(&self, epoch: u64) -> bool {
        epoch == 0 || self.event.signaled_value() >= epoch
    }

    pub fn wait_epoch(&self, epoch: u64, timeout_ms: u64) -> bool {
        if epoch == 0 || self.event.signaled_value() >= epoch {
            return true;
        }
        self.event.wait_until_signaled(epoch, timeout_ms)
    }
}

/// Captures all incomplete `(QueueTracker, epoch)` pairs across active queues.
pub fn snapshot_active_epochs(queues: &[Arc<QueueTracker>]) -> Vec<(Arc<QueueTracker>, u64)> {
    queues
        .iter()
        .filter_map(|q| {
            let last = q.last_submitted();
            if last > 0 && !q.is_epoch_complete(last) {
                Some((q.clone(), last))
            } else {
                None
            }
        })
        .collect()
}

struct RetiredItem {
    epochs: Vec<(Arc<QueueTracker>, u64)>,
    payload: Box<dyn Any + Send + Sync>,
}

/// Defers `Drop` of retired GPU-adjacent objects until all active queues pass their retirement epoch.
pub struct RetirementQueue {
    pending: Mutex<Vec<RetiredItem>>,
    retired_total: AtomicU64,
    reclaimed_total: AtomicU64,
}

impl Default for RetirementQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl RetirementQueue {
    pub fn new() -> Self {
        Self {
            pending: Mutex::new(Vec::new()),
            retired_total: AtomicU64::new(0),
            reclaimed_total: AtomicU64::new(0),
        }
    }

    pub fn retire(&self, queues: &[Arc<QueueTracker>], payload: Box<dyn Any + Send + Sync>) {
        self.retired_total.fetch_add(1, Ordering::Relaxed);
        let epochs = snapshot_active_epochs(queues);

        if epochs.is_empty() {
            drop(payload);
            self.reclaimed_total.fetch_add(1, Ordering::Relaxed);
            return;
        }

        self.pending
            .lock()
            .unwrap()
            .push(RetiredItem { epochs, payload });
    }

    /// Reclaims any retired items whose GPU epochs have completed. Drops payloads outside lock.
    pub fn collect(&self) -> usize {
        self.collect_up_to(usize::MAX)
    }

    /// Reclaims up to `max_items` matured retired items. Drops payloads outside lock.
    pub fn collect_up_to(&self, max_items: usize) -> usize {
        if max_items == 0 {
            return 0;
        }
        let ready: Vec<Box<dyn Any + Send + Sync>> = {
            let mut guard = self.pending.lock().unwrap();
            if guard.is_empty() {
                return 0;
            }
            let mut remaining = Vec::with_capacity(guard.len());
            let mut ready = Vec::new();
            for item in guard.drain(..) {
                if ready.len() < max_items
                    && item
                        .epochs
                        .iter()
                        .all(|(q, epoch)| q.is_epoch_complete(*epoch))
                {
                    ready.push(item.payload);
                } else {
                    remaining.push(item);
                }
            }
            *guard = remaining;
            ready
        };
        let count = ready.len();
        drop(ready);
        if count > 0 {
            self.reclaimed_total
                .fetch_add(count as u64, Ordering::Relaxed);
        }
        count
    }

    /// Waits for all currently pending retirement epochs (up to `timeout_ms` per epoch)
    /// and reclaims completed items. Returns `true` if `pending_count() == 0` afterward.
    pub fn drain_wait(&self, timeout_ms: u64) -> bool {
        let epochs_to_wait: Vec<(Arc<QueueTracker>, u64)> = {
            let guard = self.pending.lock().unwrap();
            let mut out = Vec::new();
            for item in guard.iter() {
                for (q, epoch) in &item.epochs {
                    if let Some((_, existing)) = out.iter_mut().find(|(oq, _): &&mut (Arc<QueueTracker>, u64)| oq.id == q.id) {
                        if *epoch > *existing {
                            *existing = *epoch;
                        }
                    } else {
                        out.push((q.clone(), *epoch));
                    }
                }
            }
            out
        };
        for (q, epoch) in epochs_to_wait {
            q.wait_epoch(epoch, timeout_ms);
        }
        self.collect();
        self.pending_count() == 0
    }

    #[inline]
    pub fn pending_count(&self) -> usize {
        self.pending.lock().unwrap().len()
    }

    #[inline]
    pub fn pending_len(&self) -> usize {
        self.pending_count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending_count() == 0
    }

    #[inline]
    pub fn total_retired(&self) -> u64 {
        self.retired_total.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn total_reclaimed(&self) -> u64 {
        self.reclaimed_total.load(Ordering::Relaxed)
    }

    /// Collects matured items and reports whether pending count still meets/exceeds `high_watermark`.
    pub fn needs_backpressure(&self, high_watermark: usize) -> bool {
        if self.pending_count() < high_watermark {
            return false;
        }
        self.collect();
        self.pending_count() >= high_watermark
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread;

    use mt4_hal::Mt4Device;

    use super::*;

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn retirement_queue_multi_queue_deferral_and_backpressure() {
        let dev = Mt4Device::create_system_default().unwrap();
        let ev_a = dev.new_shared_event().unwrap();
        let ev_b = dev.new_shared_event().unwrap();
        let qa = Arc::new(QueueTracker::new(1, ev_a.clone()));
        let qb = Arc::new(QueueTracker::new(2, ev_b.clone()));
        let queues = vec![qa.clone(), qb.clone()];

        let rq = RetirementQueue::new();
        let dropped = Arc::new(AtomicUsize::new(0));

        // No pending GPU work -> immediate reclamation.
        rq.retire(&queues, Box::new(DropCounter(dropped.clone())));
        assert_eq!(dropped.load(Ordering::Acquire), 1);
        assert_eq!(rq.pending_count(), 0);
        assert_eq!(rq.total_retired(), 1);
        assert_eq!(rq.total_reclaimed(), 1);

        // Submit epoch 1 on both queues.
        let ea = qa.next_epoch();
        let eb = qb.next_epoch();
        qa.mark_submitted(ea);
        qb.mark_submitted(eb);

        rq.retire(&queues, Box::new(DropCounter(dropped.clone())));
        rq.retire(&queues, Box::new(DropCounter(dropped.clone())));
        assert_eq!(rq.pending_count(), 2);
        assert!(rq.needs_backpressure(2));
        assert_eq!(dropped.load(Ordering::Acquire), 1);

        // Only Queue A completes -> item must remain retained because Queue B is incomplete.
        ev_a.set_signaled_value(ea);
        assert_eq!(rq.collect(), 0);
        assert_eq!(rq.pending_count(), 2);
        assert_eq!(dropped.load(Ordering::Acquire), 1);

        // Queue B completes -> bounded collect_up_to(1), then remaining collect().
        ev_b.set_signaled_value(eb);
        assert_eq!(rq.collect_up_to(1), 1);
        assert_eq!(rq.pending_count(), 1);
        assert_eq!(dropped.load(Ordering::Acquire), 2);
        assert!(!rq.needs_backpressure(2));

        assert_eq!(rq.collect(), 1);
        assert_eq!(rq.pending_count(), 0);
        assert!(rq.is_empty());
        assert_eq!(dropped.load(Ordering::Acquire), 3);
        assert_eq!(rq.total_retired(), 3);
        assert_eq!(rq.total_reclaimed(), 3);
    }

    #[test]
    fn retirement_queue_concurrent_stress_leak_free() {
        let dev = Mt4Device::create_system_default().unwrap();
        let ev = dev.new_shared_event().unwrap();
        let q = Arc::new(QueueTracker::new(10, ev.clone()));
        let rq = Arc::new(RetirementQueue::new());
        let dropped = Arc::new(AtomicUsize::new(0));

        let epoch = q.next_epoch();
        q.mark_submitted(epoch);

        let mut handles = Vec::new();
        for _ in 0..4 {
            let rq_c = rq.clone();
            let q_c = q.clone();
            let d_c = dropped.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..50 {
                    rq_c.retire(core::slice::from_ref(&q_c), Box::new(DropCounter(d_c.clone())));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(rq.pending_count(), 200);
        assert_eq!(dropped.load(Ordering::Acquire), 0);

        ev.set_signaled_value(epoch);
        assert!(rq.drain_wait(1_000));
        assert_eq!(rq.pending_count(), 0);
        assert_eq!(dropped.load(Ordering::Acquire), 200);
        assert_eq!(rq.total_retired(), 200);
        assert_eq!(rq.total_reclaimed(), 200);
    }
}
