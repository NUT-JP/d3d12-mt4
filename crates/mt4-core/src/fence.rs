//! D3D12 Fence backed by `MTLSharedEvent`.

use mt4_hal::{Mt4Device, Mt4SharedEvent};

use crate::status::Mt4Result;

pub struct FenceState {
    pub event: Mt4SharedEvent,
    pub flags: u32,
}

impl FenceState {
    pub fn new(device: &Mt4Device, initial_value: u64, flags: u32) -> Mt4Result<Self> {
        let event = device.new_shared_event()?;
        if initial_value != 0 {
            event.set_signaled_value(initial_value);
        }
        Ok(Self { event, flags })
    }

    #[inline]
    pub fn completed_value(&self) -> u64 {
        self.event.signaled_value()
    }

    #[inline]
    pub fn signal_cpu(&self, value: u64) {
        self.event.set_signaled_value(value);
    }

    #[inline]
    pub fn wait(&self, value: u64, timeout_ms: u64) -> bool {
        if self.event.signaled_value() >= value {
            return true;
        }
        self.event.wait_until_signaled(value, timeout_ms)
    }
}
