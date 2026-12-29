//! D3D12 Fence backed by `MTLSharedEvent` with full non-monotonic (rewindable) D3D12 semantics.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use mt4_hal::{Mt4CommandQueue, Mt4Device, Mt4SharedEvent};

use crate::retire::QueueTracker;
use crate::status::Mt4Result;

enum SignalSource {
    OwnEvent(u64),
    QueueTracker(Arc<QueueTracker>, u64),
}

struct FenceInner {
    destroyed: bool,
    next_hw_seq: u64,
    pending_gpu_signals: VecDeque<(SignalSource, u64)>, // (source, D3D12 target value)
    pending_gpu_waits: Vec<(u64, Mt4SharedEvent)>, // (D3D12 target value, per-wait event signaled to 1)
}

pub struct FenceState {
    current_value: AtomicU64,
    hw_event: Mt4SharedEvent,
    inner: Mutex<FenceInner>,
    cvar: Condvar,
    pub flags: u32,
}

impl FenceState {
    pub fn new(device: &Mt4Device, initial_value: u64, flags: u32) -> Mt4Result<Self> {
        let hw_event = device.new_shared_event()?;
        Ok(Self {
            current_value: AtomicU64::new(initial_value),
            hw_event,
            inner: Mutex::new(FenceInner {
                destroyed: false,
                next_hw_seq: 0,
                pending_gpu_signals: VecDeque::new(),
                pending_gpu_waits: Vec::new(),
            }),
            cvar: Condvar::new(),
            flags,
        })
    }

    fn satisfy_gpu_waits_locked(&self, inner: &mut FenceInner, val: u64) {
        if inner.pending_gpu_waits.is_empty() {
            return;
        }
        let mut i = 0;
        while i < inner.pending_gpu_waits.len() {
            if val >= inner.pending_gpu_waits[i].0 {
                let (_, ev) = inner.pending_gpu_waits.swap_remove(i);
                ev.set_signaled_value(1);
            } else {
                i += 1;
            }
        }
    }

    fn poll_locked(&self, inner: &mut FenceInner) -> u64 {
        if inner.destroyed {
            return u64::MAX;
        }
        let mut own_done: Option<u64> = None;
        let mut updated = false;
        let mut cur_val = self.current_value.load(Ordering::Acquire);
        let mut blocked_own = false;
        let mut blocked_trackers: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < inner.pending_gpu_signals.len() {
            let (done, is_blocked) = match &inner.pending_gpu_signals[i].0 {
                SignalSource::OwnEvent(seq) => {
                    if blocked_own {
                        (false, true)
                    } else {
                        let hw = *own_done.get_or_insert_with(|| self.hw_event.signaled_value());
                        if *seq <= hw {
                            (true, false)
                        } else {
                            blocked_own = true;
                            (false, true)
                        }
                    }
                }
                SignalSource::QueueTracker(tracker, epoch) => {
                    let key = Arc::as_ptr(tracker) as usize;
                    if blocked_trackers.contains(&key) {
                        (false, true)
                    } else if tracker.event.signaled_value() >= *epoch {
                        (true, false)
                    } else {
                        blocked_trackers.push(key);
                        (false, true)
                    }
                }
            };
            if done && !is_blocked {
                let (_, d3d_val) = inner.pending_gpu_signals.remove(i).unwrap();
                cur_val = d3d_val;
                self.current_value.store(cur_val, Ordering::Release);
                self.satisfy_gpu_waits_locked(inner, cur_val);
                updated = true;
            } else {
                i += 1;
            }
        }
        if updated {
            self.cvar.notify_all();
        }
        cur_val
    }

    pub fn poll_and_notify(&self) -> u64 {
        let mut inner = self.inner.lock().unwrap();
        self.poll_locked(&mut inner)
    }

    #[inline]
    pub fn completed_value(&self) -> u64 {
        self.poll_and_notify()
    }

    pub fn signal_cpu(&self, value: u64) {
        let mut inner = self.inner.lock().unwrap();
        if inner.destroyed {
            return;
        }
        self.poll_locked(&mut inner);
        self.current_value.store(value, Ordering::Release);
        self.satisfy_gpu_waits_locked(&mut inner, value);
        self.cvar.notify_all();
    }

    pub fn destroy_signal_max(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.destroyed = true;
        inner.pending_gpu_signals.clear();
        self.current_value.store(u64::MAX, Ordering::Release);
        self.satisfy_gpu_waits_locked(&mut inner, u64::MAX);
        self.cvar.notify_all();
    }

    pub fn queue_signal(self: &Arc<Self>, queue: &Mt4CommandQueue, value: u64) {
        let mut inner = self.inner.lock().unwrap();
        self.poll_locked(&mut inner);
        inner.next_hw_seq = inner.next_hw_seq.saturating_add(1);
        let seq = inner.next_hw_seq;
        inner
            .pending_gpu_signals
            .push_back((SignalSource::OwnEvent(seq), value));
        queue.signal_event(&self.hw_event, seq);
        let weak = Arc::downgrade(self);
        self.hw_event.notify_at(seq, move |_| {
            if let Some(fence) = weak.upgrade() {
                fence.poll_and_notify();
            }
        });
    }

    /// Records a GPU signal tied to a queue's single monotonic `MTLSharedEvent` epoch,
    /// guaranteeing strict D3D12 FIFO visibility across distinct fences signaled on the same queue.
    pub fn queue_signal_on_tracker(
        self: &Arc<Self>,
        tracker: &Arc<QueueTracker>,
        epoch: u64,
        value: u64,
    ) {
        let mut inner = self.inner.lock().unwrap();
        self.poll_locked(&mut inner);
        inner
            .pending_gpu_signals
            .push_back((SignalSource::QueueTracker(tracker.clone(), epoch), value));
        let weak = Arc::downgrade(self);
        tracker.event.notify_at(epoch, move |_| {
            if let Some(fence) = weak.upgrade() {
                fence.poll_and_notify();
            }
        });
    }

    pub fn queue_wait(
        self: &Arc<Self>,
        device: &Mt4Device,
        queue: &Mt4CommandQueue,
        value: u64,
    ) -> Mt4Result<()> {
        let mut inner = self.inner.lock().unwrap();
        let cur = self.poll_locked(&mut inner);
        if cur >= value && inner.pending_gpu_signals.is_empty() {
            return Ok(());
        }
        if cur >= value {
            // Current completed value already satisfies wait right now.
            return Ok(());
        }
        let wait_ev = device.new_shared_event()?;
        queue.wait_event(&wait_ev, 1);
        inner.pending_gpu_waits.push((value, wait_ev));
        Ok(())
    }

    pub fn wait(&self, value: u64, timeout_ms: u64) -> bool {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut inner = self.inner.lock().unwrap();
        loop {
            let cur = self.poll_locked(&mut inner);
            if cur >= value {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let rem = deadline.saturating_duration_since(now);
            let slice = rem.min(Duration::from_millis(5));
            let (guard, _) = self.cvar.wait_timeout(inner, slice).unwrap();
            inner = guard;
        }
    }
}
