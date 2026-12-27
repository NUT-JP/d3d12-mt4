//! D3D12 CommandAllocator backed by `MTL4CommandAllocator` with GPU epoch tracking.

use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mt4_hal::Mt4CommandAllocator;

use crate::device::DeviceState;
use crate::retire::QueueTracker;
use crate::status::{Mt4Error, Mt4Result};

pub struct CommandAllocatorInner {
    pub hal: Mt4CommandAllocator,
    pub list_type: u32,
    pub submitted_epochs: Vec<(Arc<QueueTracker>, u64)>,
}

pub struct CommandAllocatorState {
    pub device: Arc<DeviceState>,
    pub list_type: u32,
    open_lists: AtomicUsize,
    pub inner: Mutex<CommandAllocatorInner>,
}

impl CommandAllocatorState {
    pub fn new(device: Arc<DeviceState>, list_type: u32) -> Mt4Result<Self> {
        if list_type > 3 {
            return Err(Mt4Error::InvalidArg(format!(
                "invalid D3D12_COMMAND_LIST_TYPE {list_type}"
            )));
        }
        let hal = device.hal.new_command_allocator(Some("mt4_cmd_alloc"))?;
        Ok(Self {
            device,
            list_type,
            open_lists: AtomicUsize::new(0),
            inner: Mutex::new(CommandAllocatorInner {
                hal,
                list_type,
                submitted_epochs: Vec::new(),
            }),
        })
    }

    #[inline]
    pub fn try_acquire_open(&self) -> bool {
        self.open_lists
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    #[inline]
    pub fn inc_open(&self) {
        self.open_lists.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub fn dec_open(&self) {
        let prev = self.open_lists.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0);
    }

    #[inline]
    pub fn open_count(&self) -> usize {
        self.open_lists.load(Ordering::Acquire)
    }

    pub fn record_epoch(&self, tracker: &Arc<QueueTracker>, epoch: u64) {
        let mut guard = self.inner.lock().unwrap();
        if let Some((_, e)) = guard
            .submitted_epochs
            .iter_mut()
            .find(|(q, _)| q.id == tracker.id)
        {
            if epoch > *e {
                *e = epoch;
            }
        } else {
            guard.submitted_epochs.push((tracker.clone(), epoch));
        }
    }

    pub fn is_idle(&self) -> bool {
        let guard = self.inner.lock().unwrap();
        guard
            .submitted_epochs
            .iter()
            .all(|(q, e)| q.is_epoch_complete(*e))
    }

    pub fn max_submitted_epoch(&self) -> u64 {
        let guard = self.inner.lock().unwrap();
        guard
            .submitted_epochs
            .iter()
            .map(|(_, e)| *e)
            .max()
            .unwrap_or(0)
    }

    /// Resets the underlying `MTL4CommandAllocator` only after all submitted epochs complete
    /// and no command list is currently open/recording against it.
    pub fn reset(&self) -> Mt4Result<()> {
        if self.open_count() > 0 {
            return Err(Mt4Error::Fail(
                "CommandAllocator::reset called while a command list is still recording".into(),
            ));
        }
        let mut guard = self.inner.lock().unwrap();
        for (q, epoch) in &guard.submitted_epochs {
            if !q.wait_epoch(*epoch, 10_000) {
                return Err(Mt4Error::Fail(
                    "CommandAllocator::reset timed out waiting for GPU epoch".into(),
                ));
            }
        }
        guard.submitted_epochs.clear();
        guard.hal.reset();
        Ok(())
    }
}
