//! D3D12 CommandAllocator backed by `MTL4CommandAllocator` with GPU epoch tracking.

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
    pub inner: Mutex<CommandAllocatorInner>,
}

impl CommandAllocatorState {
    pub fn new(device: Arc<DeviceState>, list_type: u32) -> Mt4Result<Self> {
        let hal = device.hal.new_command_allocator(Some("mt4_cmd_alloc"))?;
        Ok(Self {
            device,
            inner: Mutex::new(CommandAllocatorInner {
                hal,
                list_type,
                submitted_epochs: Vec::new(),
            }),
        })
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

    /// Resets the underlying `MTL4CommandAllocator` only after all submitted epochs complete.
    pub fn reset(&self) -> Mt4Result<()> {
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
