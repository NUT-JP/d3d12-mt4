//! Generational handle table (`SlotMap`) matching `mt4_wire::Handle<T>` encoding.

use std::sync::RwLock;

use mt4_wire::Handle;

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

pub struct HandleTable<Tag, T> {
    inner: RwLock<TableInner<T>>,
    _marker: core::marker::PhantomData<fn() -> Tag>,
}

struct TableInner<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
}

impl<Tag, T> Default for HandleTable<Tag, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Tag, T> HandleTable<Tag, T> {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(TableInner {
                slots: Vec::new(),
                free: Vec::new(),
            }),
            _marker: core::marker::PhantomData,
        }
    }

    pub fn insert(&self, value: T) -> Handle<Tag> {
        let mut guard = self.inner.write().unwrap();
        if let Some(idx) = guard.free.pop() {
            let slot = &mut guard.slots[idx as usize];
            debug_assert!(slot.value.is_none());
            debug_assert!(slot.generation != 0);
            slot.value = Some(value);
            Handle::from_parts(idx, slot.generation)
        } else {
            let idx = guard.slots.len() as u32;
            let generation = 1u32;
            guard.slots.push(Slot {
                generation,
                value: Some(value),
            });
            Handle::from_parts(idx, generation)
        }
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<T>
    where
        T: Clone,
    {
        if handle.is_null() {
            return None;
        }
        let guard = self.inner.read().unwrap();
        let idx = handle.slot_index() as usize;
        let slot = guard.slots.get(idx)?;
        if slot.generation == handle.generation() {
            slot.value.clone()
        } else {
            None
        }
    }

    pub fn remove(&self, handle: Handle<Tag>) -> Option<T> {
        if handle.is_null() {
            return None;
        }
        let mut guard = self.inner.write().unwrap();
        let idx = handle.slot_index() as usize;
        let slot = guard.slots.get_mut(idx)?;
        if slot.generation != handle.generation() {
            return None;
        }
        let old = slot.value.take()?;
        let mut next_gen = slot.generation.wrapping_add(1);
        if next_gen == 0 {
            next_gen = 1;
        }
        slot.generation = next_gen;
        guard.free.push(idx as u32);
        Some(old)
    }

    pub fn snapshot(&self) -> Vec<T>
    where
        T: Clone,
    {
        let guard = self.inner.read().unwrap();
        guard
            .slots
            .iter()
            .filter_map(|s| s.value.clone())
            .collect()
    }
}
