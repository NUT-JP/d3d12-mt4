//! Graphics & Compute PipelineState compilation, single-flight deduplication,
//! and 256-PSO sharded `MTL4Archive` persistence cache.

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use mt4_hal::{
    Mt4Archive, Mt4Compiler, Mt4ComputePipeline, Mt4DepthStencilState, Mt4Device, Mt4Library,
    Mt4PipelineDataSetSerializer, Mt4RenderPipeline, Mt4SerializerConfig, Mt4VertexFormat,
    Mt4VertexStepFunction, RenderColorAttachmentDesc, RenderPipelineDescriptor,
    VertexAttributeDesc, VertexBufferLayoutDesc,
};
use mt4_shader::{
    DirectMslTranslator, PixelShaderOptions, RootParameter, RootSignatureLayout, RtvFormatClass,
    Sha256, ShaderTranslator, StreamOutputEntry, StreamOutputPlan, StreamOutputVertexElem,
    TranslatedShader, VertexInputDesc,
};
use mt4_sys::{Mt4DepthStencilDesc, Mt4StencilOpDesc};
use mt4_wire::{
    InputElementWire, SoDeclarationEntryWire, UnixCreateComputePipelineStateArgs,
    UnixCreateGraphicsPipelineStateArgs,
};

use crate::dxgi_format::{
    d3d12_blend_op_to_mt4, d3d12_blend_to_mt4, d3d12_cmp_to_mt4, d3d12_cull_to_mt4,
    d3d12_fill_to_mt4, d3d12_stencil_cmp_to_mt4, d3d12_stencil_op_to_mt4,
    d3d12_topology_type_to_mt4, dxgi_is_non_renderable_rtv, dxgi_to_mt4_color_format, dxgi_to_mt4_vertex_format, mt4_format_integer_clear_bounds,
    mt4_format_is_integer, mt4_integer_to_same_width_float,
};
use crate::root_signature::RootSignatureState;
use crate::status::{Mt4Error, Mt4Result};

fn maybe_dump_shader(bytes: &[u8]) {
    static DUMP_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    let Some(dir) = DUMP_DIR.get_or_init(|| {
        std::env::var_os("MT4_DUMP_SHADERS_DIR")
            .filter(|v| !v.is_empty())
            .map(|p| {
                let path = PathBuf::from(p);
                let _ = std::fs::create_dir_all(&path);
                path
            })
    }) else {
        return;
    };
    if bytes.len() < 8 {
        return;
    }
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let ext = if bytes.starts_with(b"BC\xc0\xde") || is_dxil_container(bytes) {
        "dxil"
    } else if bytes.starts_with(b"DXBC") {
        "dxbc"
    } else {
        "bin"
    };
    let final_path = dir.join(format!("{hash:016x}.{ext}"));
    if final_path.exists() {
        return;
    }
    let tmp_path = dir.join(format!("{hash:016x}.{ext}.tmp.{}", std::process::id()));
    if let Ok(mut f) = std::fs::File::create(&tmp_path) {
        if f.write_all(bytes).is_ok() && f.flush().is_ok() {
            let _ = std::fs::rename(&tmp_path, &final_path);
        } else {
            let _ = std::fs::remove_file(&tmp_path);
        }
    }
}

fn is_dxil_container(bytes: &[u8]) -> bool {
    if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
        return false;
    }
    let chunk_count =
        u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    for i in 0..chunk_count.min(64) {
        let off_pos = 32 + i * 4;
        let Some(slice) = bytes.get(off_pos..off_pos + 4) else {
            break;
        };
        let chunk_off =
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
        if let Some(fcc) = bytes.get(chunk_off..chunk_off + 4) {
            if fcc == b"DXIL" || fcc == b"ILDB" {
                return true;
            }
        }
    }
    false
}

/// Maximum number of newly compiled PSOs accumulated before rotating to a new
/// immutable `shard_<id>.mt4archive` file.
pub const SHARD_MAX_PSOS: usize = 256;

pub struct GraphicsPipelineData {
    pub pso: Mt4RenderPipeline,
    pub so_compute_pso: Option<Mt4ComputePipeline>,
    pub so_strides: [u32; 4],
    pub so_rasterized_stream: u32,
    pub ib_strip_cut_value: u32,
    pub depth_stencil_state: Option<Mt4DepthStencilState>,
    pub depth_stencil_variants: [Option<Mt4DepthStencilState>; 4],
    pub cull_mode: mt4_hal::Mt4CullMode,
    pub fill_mode: mt4_hal::Mt4TriangleFillMode,
    pub winding: mt4_hal::Mt4Winding,
    pub depth_clip: mt4_hal::Mt4DepthClipMode,
    pub sample_count: u32,
    pub dual_source_blending: bool,
    pub rtv_formats: [mt4_hal::Mt4PixelFormat; 8],
    pub root_signature: Arc<RootSignatureState>,
}

pub struct ComputePipelineData {
    pub pso: Mt4ComputePipeline,
    pub root_signature: Arc<RootSignatureState>,
    pub threads_per_threadgroup: [u32; 3],
}

pub enum PipelineState {
    Graphics(GraphicsPipelineData),
    Compute(ComputePipelineData),
}

struct InFlightSlot<V> {
    result: Mutex<Option<Mt4Result<V>>>,
    cv: Condvar,
}

enum FlightEntry<V> {
    InFlight(Arc<InFlightSlot<V>>),
    Ready(V),
}

/// Concurrent single-flight deduplication map keyed by `[u8; 32]` SHA-256 hash.
///
/// Only the first caller for a missing key executes `compile`; concurrent callers
/// requesting the same key block on the slot's `Condvar` and receive a clone of the
/// compiled `V` (or `Mt4Error`).
struct SingleFlightMap<V: Clone> {
    entries: Mutex<HashMap<[u8; 32], FlightEntry<V>>>,
}

impl<V: Clone> SingleFlightMap<V> {
    fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    fn get_or_compile<F>(&self, key: [u8; 32], compile: F) -> Mt4Result<(V, bool)>
    where
        F: FnOnce() -> Mt4Result<V>,
    {
        enum Role<V> {
            Leader(Arc<InFlightSlot<V>>),
            Follower(Arc<InFlightSlot<V>>),
        }

        let role = {
            let mut guard = self.entries.lock().unwrap();
            match guard.get(&key) {
                Some(FlightEntry::Ready(val)) => return Ok((val.clone(), false)),
                Some(FlightEntry::InFlight(slot)) => Role::Follower(slot.clone()),
                None => {
                    let slot = Arc::new(InFlightSlot {
                        result: Mutex::new(None),
                        cv: Condvar::new(),
                    });
                    guard.insert(key, FlightEntry::InFlight(slot.clone()));
                    Role::Leader(slot)
                }
            }
        };

        match role {
            Role::Follower(slot) => {
                let mut res_guard = slot.result.lock().unwrap();
                while res_guard.is_none() {
                    res_guard = slot.cv.wait(res_guard).unwrap();
                }
                res_guard.as_ref().unwrap().clone().map(|v| (v, false))
            }
            Role::Leader(slot) => {
                struct PanicGuard<'a, V: Clone> {
                    map: &'a Mutex<HashMap<[u8; 32], FlightEntry<V>>>,
                    key: [u8; 32],
                    slot: &'a InFlightSlot<V>,
                    completed: bool,
                }
                impl<V: Clone> Drop for PanicGuard<'_, V> {
                    fn drop(&mut self) {
                        if !self.completed {
                            {
                                let mut map_guard = self.map.lock().unwrap();
                                map_guard.remove(&self.key);
                            }
                            let mut res_guard = self.slot.result.lock().unwrap();
                            *res_guard = Some(Err(Mt4Error::Fail(
                                "PSO compilation panicked on leader thread".into(),
                            )));
                            self.slot.cv.notify_all();
                        }
                    }
                }

                let mut guard = PanicGuard {
                    map: &self.entries,
                    key,
                    slot: &slot,
                    completed: false,
                };

                let outcome = compile();
                match &outcome {
                    Ok(val) => {
                        let mut map_guard = self.entries.lock().unwrap();
                        map_guard.insert(key, FlightEntry::Ready(val.clone()));
                    }
                    Err(_) => {
                        let mut map_guard = self.entries.lock().unwrap();
                        map_guard.remove(&key);
                    }
                }

                {
                    let mut res_guard = slot.result.lock().unwrap();
                    *res_guard = Some(outcome.clone());
                    slot.cv.notify_all();
                }
                guard.completed = true;

                outcome.map(|v| (v, true))
            }
        }
    }
}

struct ActiveShard {
    compiler: Mt4Compiler,
    serializer: Option<Mt4PipelineDataSetSerializer>,
    pending: AtomicUsize,
    staged_keys: Mutex<Vec<[u8; 32]>>,
}

pub struct PsoCache {
    device: Mt4Device,
    translator: Arc<dyn ShaderTranslator>,
    cache_dir: Option<PathBuf>,
    lookup_compiler: Mt4Compiler,
    active: RwLock<Arc<ActiveShard>>,
    lookup_archives: RwLock<Vec<Mt4Archive>>,
    persisted_keys: RwLock<HashSet<[u8; 32]>>,
    next_shard_id: AtomicU64,
    flush_lock: Mutex<()>,
    libs: SingleFlightMap<Mt4Library>,
    compute_psos: SingleFlightMap<Arc<PipelineState>>,
    graphics_psos: SingleFlightMap<Arc<PipelineState>>,
}

impl PsoCache {
    pub fn new(device: &Mt4Device) -> Mt4Result<Self> {
        Self::with_cache_dir_and_translator(
            device,
            None,
            Arc::new(DirectMslTranslator::default()),
        )
    }

    pub fn with_cache_dir(device: &Mt4Device, cache_dir: impl AsRef<Path>) -> Mt4Result<Self> {
        Self::with_cache_dir_and_translator(
            device,
            Some(cache_dir.as_ref()),
            Arc::new(DirectMslTranslator::default()),
        )
    }

    pub fn with_translator(
        device: &Mt4Device,
        translator: Arc<dyn ShaderTranslator>,
    ) -> Mt4Result<Self> {
        Self::with_cache_dir_and_translator(device, None, translator)
    }

    pub fn with_cache_dir_and_translator(
        device: &Mt4Device,
        cache_dir: Option<&Path>,
        translator: Arc<dyn ShaderTranslator>,
    ) -> Mt4Result<Self> {
        let mut lookup_archives = Vec::new();
        let mut persisted_keys = HashSet::new();
        let mut next_shard_id = 0u64;
        let cache_dir_owned = cache_dir.map(|p| p.to_path_buf());

        if let Some(dir) = &cache_dir_owned {
            std::fs::create_dir_all(dir).map_err(|e| {
                Mt4Error::Fail(format!("failed to create PSO cache dir {}: {e}", dir.display()))
            })?;

            let mut shard_files: Vec<(u64, PathBuf)> = Vec::new();
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if let Some(id) = parse_shard_filename(&path) {
                        shard_files.push((id, path));
                    }
                }
            }
            shard_files.sort_by_key(|(id, _)| *id);

            for (id, path) in shard_files {
                next_shard_id = next_shard_id.max(id + 1);
                if let Ok(arch) = device.new_archive_with_file(&path) {
                    lookup_archives.push(arch);
                }
            }

            let keys_path = dir.join("shard_keys.bin");
            if !lookup_archives.is_empty() {
                if let Ok(bytes) = std::fs::read(&keys_path) {
                    for chunk in bytes.chunks_exact(32) {
                        let mut k = [0u8; 32];
                        k.copy_from_slice(chunk);
                        persisted_keys.insert(k);
                    }
                }
            } else if keys_path.exists() {
                let _ = std::fs::remove_file(&keys_path);
            }
        }

        let serializer = if cache_dir_owned.is_some() {
            Some(device.new_pipeline_data_set_serializer(Mt4SerializerConfig::CAPTURE_BINARIES)?)
        } else {
            None
        };
        let lookup_compiler = device.new_compiler(None, Some("mt4_core_lookup_compiler"))?;
        let compiler = device.new_compiler(serializer.as_ref(), Some("mt4_core_compiler"))?;

        Ok(Self {
            device: device.clone(),
            translator,
            cache_dir: cache_dir_owned,
            lookup_compiler,
            active: RwLock::new(Arc::new(ActiveShard {
                compiler,
                serializer,
                pending: AtomicUsize::new(0),
                staged_keys: Mutex::new(Vec::new()),
            })),
            lookup_archives: RwLock::new(lookup_archives),
            persisted_keys: RwLock::new(persisted_keys),
            next_shard_id: AtomicU64::new(next_shard_id),
            flush_lock: Mutex::new(()),
            libs: SingleFlightMap::new(),
            compute_psos: SingleFlightMap::new(),
            graphics_psos: SingleFlightMap::new(),
        })
    }

    pub fn loaded_archive_count(&self) -> usize {
        self.lookup_archives.read().unwrap().len()
    }

    pub fn shard_count(&self) -> usize {
        self.next_shard_id.load(Ordering::Acquire) as usize
    }

    pub fn pending_in_shard(&self) -> usize {
        self.active.read().unwrap().pending.load(Ordering::Acquire)
    }

    /// Flushes any newly compiled PSOs in the active `MTL4PipelineDataSetSerializer`
    /// to a new immutable `shard_<id>.mt4archive` via temp-file + atomic rename,
    /// rotates in a fresh serializer + compiler, and appends the new read-only
    /// `MTL4Archive` to `lookup_archives`.
    pub fn flush_shard(&self) -> Mt4Result<()> {
        self.flush_shard_inner(false)
    }

    fn flush_shard_inner(&self, only_if_full: bool) -> Mt4Result<()> {
        let Some(dir) = &self.cache_dir else {
            return Ok(());
        };
        let _flush_guard = self.flush_lock.lock().unwrap();

        {
            let cur_pending = self.active.read().unwrap().pending.load(Ordering::Acquire);
            if cur_pending == 0 || (only_if_full && cur_pending < SHARD_MAX_PSOS) {
                return Ok(());
            }
        }

        let new_serializer = self
            .device
            .new_pipeline_data_set_serializer(Mt4SerializerConfig::CAPTURE_BINARIES)?;
        let new_compiler = self
            .device
            .new_compiler(Some(&new_serializer), Some("mt4_core_compiler"))?;

        let (shard_id, old_shard) = {
            // `active.write()` waits for all in-flight `active.read()` compiles on the current
            // shard to finish and record their `pending` count before rotating.
            let mut active_guard = self.active.write().unwrap();
            let cur_pending = active_guard.pending.load(Ordering::Acquire);
            if cur_pending == 0 || (only_if_full && cur_pending < SHARD_MAX_PSOS) {
                return Ok(());
            }

            let old = core::mem::replace(
                &mut *active_guard,
                Arc::new(ActiveShard {
                    compiler: new_compiler,
                    serializer: Some(new_serializer),
                    pending: AtomicUsize::new(0),
                    staged_keys: Mutex::new(Vec::new()),
                }),
            );
            let id = self.next_shard_id.fetch_add(1, Ordering::AcqRel);
            (id, old)
        };

        let Some(ser) = &old_shard.serializer else {
            return Ok(());
        };

        let flushed_keys = core::mem::take(&mut *old_shard.staged_keys.lock().unwrap());
        let final_path = dir.join(format!("shard_{shard_id:06}.mt4archive"));
        let tmp_path = dir.join(format!("shard_{shard_id:06}.mt4archive.tmp"));
        if tmp_path.exists() {
            let _ = std::fs::remove_file(&tmp_path);
        }

        ser.flush_to_file(&tmp_path)?;
        std::fs::rename(&tmp_path, &final_path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            Mt4Error::Fail(format!(
                "failed to rename shard {} -> {}: {e}",
                tmp_path.display(),
                final_path.display()
            ))
        })?;

        let new_archive = self.device.new_archive_with_file(&final_path)?;
        self.lookup_archives.write().unwrap().push(new_archive);
        if !flushed_keys.is_empty() {
            let mut key_bytes = Vec::with_capacity(flushed_keys.len() * 32);
            {
                let mut pk = self.persisted_keys.write().unwrap();
                for k in &flushed_keys {
                    pk.insert(*k);
                    key_bytes.extend_from_slice(k);
                }
            }
            let keys_path = dir.join("shard_keys.bin");
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&keys_path)
            {
                let _ = f.write_all(&key_bytes);
                let _ = f.flush();
            }
        }
        Ok(())
    }

    fn snapshot_archives(&self) -> Vec<Mt4Archive> {
        self.lookup_archives.read().unwrap().clone()
    }

    fn get_or_compile_lib(
        &self,
        device: &Mt4Device,
        shader: &TranslatedShader,
    ) -> Mt4Result<Mt4Library> {
        let (lib, _) = self.libs.get_or_compile(shader.content_hash, || {
            if let Some(src) = &shader.msl_source {
                Ok(self
                    .lookup_compiler
                    .new_library_with_source(src, Some(&shader.entry_point))?)
            } else {
                Ok(device.new_library_with_data(&shader.metallib)?)
            }
        })?;
        Ok(lib)
    }

    pub fn create_compute_pso(
        &self,
        device: &Mt4Device,
        root_sig: Arc<RootSignatureState>,
        cs_bytes: &[u8],
        _args: &UnixCreateComputePipelineStateArgs,
    ) -> Mt4Result<Arc<PipelineState>> {
        maybe_dump_shader(cs_bytes);
        let translated = self.translator.translate_blob(cs_bytes, &root_sig.layout)?;
        if cs_bytes.starts_with(b"DXBC")
            && translated.msl_source.is_some()
            && translated.entry_point != "main_cs"
        {
            return Err(Mt4Error::InvalidArg(format!(
                "compute PSO shader is not a compute shader (entry={})",
                translated.entry_point
            )));
        }

        let mut h = Sha256::new();
        h.update(&translated.content_hash);
        h.update(translated.entry_point.as_bytes());
        hash_root_signature_layout(&mut h, &root_sig.layout);
        let key = h.finalize();

        let needs_flush = AtomicBool::new(false);
        let (state, compiled_new) = self.compute_psos.get_or_compile(key, || {
            let lib = self.get_or_compile_lib(device, &translated)?;
            let is_persisted =
                self.cache_dir.is_some() && self.persisted_keys.read().unwrap().contains(&key);
            let archives = self.snapshot_archives();
            let archive_refs: Vec<&Mt4Archive> = archives.iter().collect();
            let pso = if is_persisted {
                self.lookup_compiler
                    .new_compute_pipeline(&lib, &translated.entry_point, &archive_refs)?
            } else {
                // Hold `active.read()` across Metal compilation into `shard.serializer` so
                // `flush_shard_inner()` (`active.write()`) never calls `flush_to_file()`
                // concurrently with active writes to the serializer.
                let shard_guard = self.active.read().unwrap();
                let p = shard_guard.compiler.new_compute_pipeline(
                    &lib,
                    &translated.entry_point,
                    &archive_refs,
                )?;
                if self.cache_dir.is_some() {
                    shard_guard.staged_keys.lock().unwrap().push(key);
                    let count = shard_guard.pending.fetch_add(1, Ordering::AcqRel) + 1;
                    if count >= SHARD_MAX_PSOS {
                        needs_flush.store(true, Ordering::Release);
                    }
                }
                p
            };
            let threads_per_threadgroup = [
                translated.threads_per_threadgroup[0].max(1),
                translated.threads_per_threadgroup[1].max(1),
                translated.threads_per_threadgroup[2].max(1),
            ];
            Ok(Arc::new(PipelineState::Compute(ComputePipelineData {
                pso,
                root_signature: root_sig,
                threads_per_threadgroup,
            })))
        })?;

        if compiled_new && needs_flush.load(Ordering::Acquire) {
            self.flush_shard_inner(true)?;
        }
        Ok(state)
    }

    pub fn create_graphics_pso(
        &self,
        device: &Mt4Device,
        root_sig: Arc<RootSignatureState>,
        vs_bytes: &[u8],
        ps_bytes: Option<&[u8]>,
        input_elements: &[InputElementWire],
        args: &UnixCreateGraphicsPipelineStateArgs,
    ) -> Mt4Result<Arc<PipelineState>> {
        self.create_graphics_pso_with_so(
            device,
            root_sig,
            vs_bytes,
            ps_bytes,
            input_elements,
            &[],
            args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_graphics_pso_with_so(
        &self,
        device: &Mt4Device,
        root_sig: Arc<RootSignatureState>,
        vs_bytes: &[u8],
        ps_bytes: Option<&[u8]>,
        input_elements: &[InputElementWire],
        so_entries: &[SoDeclarationEntryWire],
        args: &UnixCreateGraphicsPipelineStateArgs,
    ) -> Mt4Result<Arc<PipelineState>> {
        // D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT = 0x40
        let has_so = args.has_stream_output != 0 || !so_entries.is_empty();
        if has_so && (root_sig.layout.flags & 0x40) == 0 {
            return Err(Mt4Error::InvalidArg(
                "StreamOutput requires D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT".into(),
            ));
        }

        let mut derived_so_strides = [0u32; 4];
        let mut parsed_so_entries = Vec::with_capacity(so_entries.len());
        for e in so_entries {
            let is_gap = e.semantic_name[0] == 0;
            if e.output_slot >= 4 || e.component_count == 0 {
                return Err(Mt4Error::InvalidArg(
                    "invalid StreamOutput declaration entry".into(),
                ));
            }
            if !is_gap
                && (e.component_count > 4
                    || (e.start_component as u32) + (e.component_count as u32) > 4)
            {
                return Err(Mt4Error::InvalidArg(
                    "StreamOutput component range exceeds 4".into(),
                ));
            }
            if e.stream == 0 {
                derived_so_strides[e.output_slot as usize] = derived_so_strides
                    [e.output_slot as usize]
                    .saturating_add((e.component_count as u32) * 4);
            }
            parsed_so_entries.push(StreamOutputEntry {
                semantic_name: parse_semantic_name(&e.semantic_name),
                stream: e.stream,
                semantic_index: e.semantic_index,
                start_component: e.start_component,
                component_count: e.component_count,
                output_slot: e.output_slot,
            });
        }
        let mut so_strides = derived_so_strides;
        for (i, dst) in so_strides
            .iter_mut()
            .enumerate()
            .take((args.so_num_strides as usize).min(4))
        {
            if args.so_strides[i] != 0 {
                *dst = args.so_strides[i];
            }
        }

        let mut so_vertex_elems = Vec::with_capacity(input_elements.len());
        let mut so_slot_off = [0u32; 16];
        let vi_descs: Vec<VertexInputDesc> = input_elements
            .iter()
            .map(|el| {
                let sem = parse_semantic_name(&el.semantic_name);
                let byte_size = dxgi_to_mt4_vertex_format(el.format)
                    .map(|(_, b)| b)
                    .unwrap_or(16);
                let slot = (el.input_slot as usize).min(15);
                let off = if el.aligned_byte_offset == u32::MAX {
                    so_slot_off[slot]
                } else {
                    el.aligned_byte_offset
                };
                so_slot_off[slot] = off.saturating_add(byte_size);
                so_vertex_elems.push(StreamOutputVertexElem {
                    semantic_name: sem.clone(),
                    semantic_index: el.semantic_index,
                    format: el.format,
                    input_slot: el.input_slot,
                    byte_offset: off,
                    per_instance: el.input_slot_class == 1,
                    step_rate: el.instance_data_step_rate,
                });
                VertexInputDesc {
                    semantic_name: sem,
                    semantic_index: el.semantic_index,
                    format: el.format,
                    input_slot: el.input_slot,
                    aligned_byte_offset: el.aligned_byte_offset,
                    input_slot_class: el.input_slot_class,
                    instance_data_step_rate: el.instance_data_step_rate,
                }
            })
            .collect();

        let so_plan = if !parsed_so_entries.is_empty() {
            Some(StreamOutputPlan {
                entries: parsed_so_entries,
                strides: so_strides,
                input_elements: so_vertex_elems,
            })
        } else {
            None
        };

        maybe_dump_shader(vs_bytes);
        let vs_tr = self.translator.translate_graphics_vs_with_so(
            vs_bytes,
            &root_sig.layout,
            &vi_descs,
            so_plan.as_ref(),
        )?;
        if vs_bytes.starts_with(b"DXBC")
            && vs_tr.msl_source.is_some()
            && vs_tr.entry_point != "main_vs"
        {
            return Err(Mt4Error::InvalidArg(format!(
                "graphics PSO VS is not a vertex shader (entry={})",
                vs_tr.entry_point
            )));
        }
        let is_dual_src_factor = |b: u32| matches!(b, 16..=19);
        let slot_has_dual_src = |i: usize| {
            args.blend_enable[i] != 0
                && (is_dual_src_factor(args.src_blend[i])
                    || is_dual_src_factor(args.dst_blend[i])
                    || is_dual_src_factor(args.src_blend_alpha[i])
                    || is_dual_src_factor(args.dst_blend_alpha[i]))
        };
        for i in 1..8 {
            if slot_has_dual_src(i) {
                return Err(Mt4Error::InvalidArg(format!(
                    "dual-source blend factor is only valid on RTV slot 0, got slot {i}"
                )));
            }
        }
        let dual_source_blending = slot_has_dual_src(0);
        let rt_cnt = (args.num_render_targets as usize).min(8);
        if dual_source_blending {
            for i in 1..8 {
                if args.blend_enable[i] != 0 {
                    return Err(Mt4Error::InvalidArg(
                        "dual-source blending cannot enable blending on RTV slots 1..7".into(),
                    ));
                }
            }
            if rt_cnt >= 2 && args.rtv_formats[1] != 0 {
                return Err(Mt4Error::InvalidArg(
                    "dual-source blending cannot bind RTV slot 1".into(),
                ));
            }
        }
        let mut rtv_classes = [RtvFormatClass::Unused; 8];
        for (i, slot) in rtv_classes.iter_mut().enumerate().take(rt_cnt) {
            let dxgi = args.rtv_formats[i];
            if dxgi == 0 || dxgi_is_non_renderable_rtv(dxgi) {
                *slot = RtvFormatClass::Unused;
            } else if let Some(fmt) = dxgi_to_mt4_color_format(dxgi) {
                *slot = match mt4_format_integer_clear_bounds(fmt) {
                    Some((min_v, _)) if min_v < 0.0 => RtvFormatClass::Sint,
                    Some(_) => RtvFormatClass::Uint,
                    None => RtvFormatClass::Float,
                };
            } else {
                *slot = RtvFormatClass::Float;
            }
        }
        let ps_opts = PixelShaderOptions {
            rtv_formats: rtv_classes,
            sample_count: args.sample_count.max(1),
            vs_outputs: vs_tr
                .msl_source
                .is_some()
                .then(|| vs_tr.stage_out_vars.clone()),
            dual_source_blending,
        };
        let ps_tr = match ps_bytes {
            Some(b) if !b.is_empty() => {
                maybe_dump_shader(b);
                let p = self.translator.translate_graphics_ps(
                    b,
                    &root_sig.layout,
                    Some(&ps_opts),
                )?;
                if b.starts_with(b"DXBC")
                    && p.msl_source.is_some()
                    && p.entry_point != "main_ps"
                {
                    return Err(Mt4Error::InvalidArg(format!(
                        "graphics PSO PS is not a pixel shader (entry={})",
                        p.entry_point
                    )));
                }
                if dual_source_blending && rt_cnt > 2 {
                    for i in 2..rt_cnt {
                        if args.rtv_formats[i] != 0
                            && p.msl_source
                                .as_deref()
                                .is_some_and(|s| s.contains(&format!("[[color({i})]]")))
                        {
                            return Err(Mt4Error::InvalidArg(format!(
                                "dual-source blending conflicts with PS output SV_Target{i}"
                            )));
                        }
                    }
                }
                Some(p)
            }
            _ => None,
        };

        let mut h = Sha256::new();
        h.update(&vs_tr.content_hash);
        if let Some(p) = &ps_tr {
            h.update(&p.content_hash);
        }
        hash_root_signature_layout(&mut h, &root_sig.layout);
        h.update(&args.num_render_targets.to_le_bytes());
        for fmt in &args.rtv_formats[..args.num_render_targets.min(8) as usize] {
            h.update(&fmt.to_le_bytes());
        }
        h.update(&args.dsv_format.to_le_bytes());
        h.update(&args.primitive_topology_type.to_le_bytes());
        h.update(&args.sample_count.to_le_bytes());
        h.update(&args.sample_mask.to_le_bytes());
        h.update(&args.cull_mode.to_le_bytes());
        h.update(&args.fill_mode.to_le_bytes());
        h.update(&args.front_counter_clockwise.to_le_bytes());
        h.update(&args.depth_clip_enable.to_le_bytes());
        h.update(&args.depth_enable.to_le_bytes());
        h.update(&args.depth_write_mask.to_le_bytes());
        h.update(&args.depth_func.to_le_bytes());
        h.update(&args.stencil_enable.to_le_bytes());
        h.update(&[
            args.stencil_read_mask,
            args.stencil_write_mask,
            args.has_stream_output,
            args.front_stencil_fail_op,
            args.front_stencil_depth_fail_op,
            args.front_stencil_pass_op,
            args.front_stencil_func,
            args.back_stencil_fail_op,
            args.back_stencil_depth_fail_op,
            args.back_stencil_pass_op,
            args.back_stencil_func,
        ]);
        h.update(&args.so_rasterized_stream.to_le_bytes());
        h.update(&args.ib_strip_cut_value.to_le_bytes());
        for s in &so_strides {
            h.update(&s.to_le_bytes());
        }
        for e in so_entries {
            let sem = parse_semantic_name(&e.semantic_name);
            h.update(&(sem.len() as u32).to_le_bytes());
            h.update(sem.as_bytes());
            h.update(&e.stream.to_le_bytes());
            h.update(&e.semantic_index.to_le_bytes());
            h.update(&[e.start_component, e.component_count, e.output_slot]);
        }
        for i in 0..8 {
            h.update(&args.blend_enable[i].to_le_bytes());
            h.update(&args.src_blend[i].to_le_bytes());
            h.update(&args.dst_blend[i].to_le_bytes());
            h.update(&args.blend_op[i].to_le_bytes());
            h.update(&args.src_blend_alpha[i].to_le_bytes());
            h.update(&args.dst_blend_alpha[i].to_le_bytes());
            h.update(&args.blend_op_alpha[i].to_le_bytes());
            h.update(&[args.render_target_write_mask[i]]);
        }
        for el in input_elements {
            let sem = parse_semantic_name(&el.semantic_name);
            h.update(&(sem.len() as u32).to_le_bytes());
            h.update(sem.as_bytes());
            h.update(&el.semantic_index.to_le_bytes());
            h.update(&el.format.to_le_bytes());
            h.update(&el.input_slot.to_le_bytes());
            h.update(&el.aligned_byte_offset.to_le_bytes());
            h.update(&el.input_slot_class.to_le_bytes());
            h.update(&el.instance_data_step_rate.to_le_bytes());
        }
        let key = h.finalize();

        let needs_flush = AtomicBool::new(false);
        let (state, compiled_new) = self.graphics_psos.get_or_compile(key, || {
            let vs_lib = self.get_or_compile_lib(device, &vs_tr)?;
            let ps_lib = match &ps_tr {
                Some(p) => Some(self.get_or_compile_lib(device, p)?),
                None => None,
            };

            if args.num_render_targets > 8 {
                return Err(Mt4Error::InvalidArg(format!(
                    "NumRenderTargets {} exceeds 8",
                    args.num_render_targets
                )));
            }
            let rt_count = if dual_source_blending {
                (args.num_render_targets as usize).min(1)
            } else {
                args.num_render_targets as usize
            };
            let mut color_attachments = Vec::with_capacity(rt_count);
            let mut rtv_formats = [mt4_hal::Mt4PixelFormat::INVALID; 8];
            for (i, rtv_slot) in rtv_formats.iter_mut().enumerate().take(rt_count) {
                let fmt = if args.rtv_formats[i] == 0
                    || dxgi_is_non_renderable_rtv(args.rtv_formats[i])
                {
                    mt4_hal::Mt4PixelFormat::INVALID
                } else {
                    dxgi_to_mt4_color_format(args.rtv_formats[i]).ok_or_else(|| {
                        Mt4Error::InvalidArg(format!(
                            "unsupported RTV format {}",
                            args.rtv_formats[i]
                        ))
                    })?
                };
                *rtv_slot = fmt;
                let ps_writes_rt = ps_tr.as_ref().is_some_and(|p| {
                    p.msl_source.as_deref().is_some_and(|s| {
                        s.contains(&format!("[[color({i})]]"))
                            || s.contains(&format!("[[color({i}),"))
                    })
                });
                if args.blend_enable[i] != 0 && mt4_format_is_integer(fmt) && ps_writes_rt {
                    return Err(Mt4Error::InvalidArg(format!(
                        "blending enabled on non-blendable integer format {:?}",
                        fmt
                    )));
                }
                let blend_enabled = args.blend_enable[i] != 0 && !mt4_format_is_integer(fmt);
                let mut mask = if args.render_target_write_mask[i] == 0 && args.blend_enable[i] == 0 {
                    0
                } else {
                    args.render_target_write_mask[i] as u32
                };
                if fmt == mt4_hal::Mt4PixelFormat::RGB9E5_FLOAT {
                    if (mask & 0x7) == 0 {
                        mask = 0;
                    } else if (mask & 0x7) == 0x7 {
                        mask = 0xF;
                    }
                }
                color_attachments.push(RenderColorAttachmentDesc {
                    pixel_format: fmt,
                    blending_enabled: blend_enabled,
                    source_rgb_blend_factor: d3d12_blend_to_mt4(args.src_blend[i]),
                    destination_rgb_blend_factor: d3d12_blend_to_mt4(args.dst_blend[i]),
                    rgb_blend_operation: d3d12_blend_op_to_mt4(args.blend_op[i]),
                    source_alpha_blend_factor: d3d12_blend_to_mt4(args.src_blend_alpha[i]),
                    destination_alpha_blend_factor: d3d12_blend_to_mt4(args.dst_blend_alpha[i]),
                    alpha_blend_operation: d3d12_blend_op_to_mt4(args.blend_op_alpha[i]),
                    write_mask: mask & 0xF,
                });
            }

            // Map D3D12 input elements -> Metal vertex attributes & buffer layouts at slots 16..=30.
            struct ResolvedElement {
                semantic_name: String,
                semantic_index: u32,
                format: Mt4VertexFormat,
                offset: u32,
                buffer_index: u32,
            }

            let mut resolved_elements = Vec::with_capacity(input_elements.len());
            let mut slot_offsets = [0u32; 15];
            let mut slot_step = [Mt4VertexStepFunction::PerVertex; 15];
            let mut slot_rate = [1u32; 15];
            let mut slot_used = [false; 15];

            for el in input_elements {
                if el.input_slot >= 15 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "input_slot {} exceeds max 14 (Metal buffer 16..=30)",
                        el.input_slot
                    )));
                }
                let slot = el.input_slot as usize;
                let (fmt, byte_size) = dxgi_to_mt4_vertex_format(el.format).ok_or_else(|| {
                    Mt4Error::InvalidArg(format!("unsupported vertex DXGI_FORMAT {}", el.format))
                })?;
                let offset = if el.aligned_byte_offset == u32::MAX {
                    slot_offsets[slot]
                } else {
                    el.aligned_byte_offset
                };
                let end = offset.checked_add(byte_size).ok_or_else(|| {
                    Mt4Error::InvalidArg(format!(
                        "vertex element aligned_byte_offset ({offset}) + size ({byte_size}) overflows u32"
                    ))
                })?;
                slot_offsets[slot] = end;
                slot_used[slot] = true;
                if el.input_slot_class == 1 {
                    slot_step[slot] = Mt4VertexStepFunction::PerInstance;
                    // In D3D12, PER_INSTANCE_DATA with step_rate == 0 reads at
                    // StartInstanceLocation + 0 for every instance. A large Metal
                    // PerInstance step_rate yields baseInstance + (iid / rate) == baseInstance.
                    slot_rate[slot] = if el.instance_data_step_rate == 0 {
                        0x0100_0000
                    } else {
                        el.instance_data_step_rate
                    };
                }
                resolved_elements.push(ResolvedElement {
                    semantic_name: parse_semantic_name(&el.semantic_name),
                    semantic_index: el.semantic_index,
                    format: fmt,
                    offset,
                    buffer_index: 16 + el.input_slot,
                });
            }

            let vertex_attributes = if !vs_tr.stage_in_attributes.is_empty() {
                let max_attr = vs_tr
                    .stage_in_attributes
                    .iter()
                    .map(|a| a.attribute_index)
                    .max()
                    .unwrap_or(0);
                if max_attr >= 31 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "vertex attribute index {max_attr} exceeds Metal limit 30"
                    )));
                }
                let mut attrs = vec![
                    VertexAttributeDesc {
                        format: Mt4VertexFormat::Invalid,
                        offset: 0,
                        buffer_index: 0,
                    };
                    max_attr as usize + 1
                ];
                for stage_attr in &vs_tr.stage_in_attributes {
                    let matched = resolved_elements
                        .iter()
                        .find(|re| {
                            let canonical = format!(
                                "{}{}",
                                re.semantic_name.to_ascii_lowercase(),
                                re.semantic_index
                            );
                            canonical == stage_attr.name
                                || (re.semantic_index == 0
                                    && re.semantic_name.eq_ignore_ascii_case(&stage_attr.name))
                        })
                        .ok_or_else(|| {
                            Mt4Error::InvalidArg(format!(
                                "missing InputLayout element for vertex shader stage-in attribute `{}`",
                                stage_attr.name
                            ))
                        })?;
                    attrs[stage_attr.attribute_index as usize] = VertexAttributeDesc {
                        format: matched.format,
                        offset: matched.offset,
                        buffer_index: matched.buffer_index,
                    };
                }
                attrs
            } else {
                if resolved_elements.len() > 31 {
                    return Err(Mt4Error::InvalidArg(format!(
                        "vertex input element count {} exceeds Metal limit 31",
                        resolved_elements.len()
                    )));
                }
                resolved_elements
                    .iter()
                    .map(|re| VertexAttributeDesc {
                        format: re.format,
                        offset: re.offset,
                        buffer_index: re.buffer_index,
                    })
                    .collect()
            };

            let mut vertex_layouts = Vec::new();
            for s in 0..15 {
                if slot_used[s] {
                    vertex_layouts.push(VertexBufferLayoutDesc {
                        buffer_index: 16 + s as u32,
                        stride: mt4_hal::MT4_VERTEX_BUFFER_STRIDE_DYNAMIC,
                        step_function: slot_step[s],
                        step_rate: slot_rate[s],
                    });
                }
            }

            let so_no_raster = has_so && args.so_rasterized_stream == 0xFFFF_FFFF;
            let rp_desc = RenderPipelineDescriptor {
                vertex_library: &vs_lib,
                vertex_function: &vs_tr.entry_point,
                fragment_library: if so_no_raster { None } else { ps_lib.as_ref() },
                fragment_function: if so_no_raster {
                    None
                } else {
                    ps_tr.as_ref().map(|p| p.entry_point.as_str())
                },
                color_attachments: if so_no_raster {
                    Vec::new()
                } else {
                    color_attachments
                },
                raster_sample_count: args.sample_count.max(1),
                rasterization_enabled: true,
                input_primitive_topology: d3d12_topology_type_to_mt4(args.primitive_topology_type),
                vertex_attributes,
                vertex_layouts,
                label: None,
            };

            let is_persisted =
                self.cache_dir.is_some() && self.persisted_keys.read().unwrap().contains(&key);
            let archives = self.snapshot_archives();
            let archive_refs: Vec<&Mt4Archive> = archives.iter().collect();
            let compile_gfx = |compiler: &Mt4Compiler,
                               mut rp_desc: RenderPipelineDescriptor<'_>|
             -> Mt4Result<(Option<Mt4ComputePipeline>, Mt4RenderPipeline)> {
                let so_compute_pso = if let Some(ref so_ep) = vs_tr.so_entry_point {
                    Some(compiler.new_compute_pipeline(&vs_lib, so_ep, &archive_refs)?)
                } else {
                    None
                };
                let pso = match compiler.new_render_pipeline(&rp_desc, &archive_refs) {
                    Ok(p) => p,
                    Err(err) => {
                        let msg = err.to_string();
                        let has_masked_int = rp_desc
                            .color_attachments
                            .iter()
                            .any(|ca| ca.write_mask == 0 && mt4_format_is_integer(ca.pixel_format));
                        if has_masked_int && msg.contains("not compatible with a MTLPixelFormat") {
                            for ca in &mut rp_desc.color_attachments {
                                if ca.write_mask == 0 {
                                    if let Some(fl) =
                                        mt4_integer_to_same_width_float(ca.pixel_format)
                                    {
                                        ca.pixel_format = fl;
                                    }
                                }
                            }
                            compiler.new_render_pipeline(&rp_desc, &archive_refs)?
                        } else {
                            return Err(err.into());
                        }
                    }
                };
                Ok((so_compute_pso, pso))
            };
            let (so_compute_pso, pso) = if is_persisted {
                compile_gfx(&self.lookup_compiler, rp_desc)?
            } else {
                // Hold `active.read()` across Metal compilation into `shard.serializer` so
                // `flush_shard_inner()` (`active.write()`) never calls `flush_to_file()`
                // concurrently with active writes to the serializer.
                let shard_guard = self.active.read().unwrap();
                let res = compile_gfx(&shard_guard.compiler, rp_desc)?;
                if self.cache_dir.is_some() {
                    shard_guard.staged_keys.lock().unwrap().push(key);
                    let count = shard_guard.pending.fetch_add(1, Ordering::AcqRel) + 1;
                    if count >= SHARD_MAX_PSOS {
                        needs_flush.store(true, Ordering::Release);
                    }
                }
                res
            };

            let (depth_stencil_state, depth_stencil_variants) =
                if args.depth_enable != 0 || args.stencil_enable != 0 {
                    let front_face = Mt4StencilOpDesc {
                        stencil_compare_function: d3d12_stencil_cmp_to_mt4(
                            args.front_stencil_func as u32,
                        ) as u32,
                        stencil_failure_operation: d3d12_stencil_op_to_mt4(
                            args.front_stencil_fail_op as u32,
                        ) as u32,
                        depth_failure_operation: d3d12_stencil_op_to_mt4(
                            args.front_stencil_depth_fail_op as u32,
                        ) as u32,
                        depth_stencil_pass_operation: d3d12_stencil_op_to_mt4(
                            args.front_stencil_pass_op as u32,
                        ) as u32,
                        read_mask: args.stencil_read_mask as u32,
                        write_mask: args.stencil_write_mask as u32,
                    };
                    let back_face = Mt4StencilOpDesc {
                        stencil_compare_function: d3d12_stencil_cmp_to_mt4(
                            args.back_stencil_func as u32,
                        ) as u32,
                        stencil_failure_operation: d3d12_stencil_op_to_mt4(
                            args.back_stencil_fail_op as u32,
                        ) as u32,
                        depth_failure_operation: d3d12_stencil_op_to_mt4(
                            args.back_stencil_depth_fail_op as u32,
                        ) as u32,
                        depth_stencil_pass_operation: d3d12_stencil_op_to_mt4(
                            args.back_stencil_pass_op as u32,
                        ) as u32,
                        read_mask: args.stencil_read_mask as u32,
                        write_mask: args.stencil_write_mask as u32,
                    };
                    let base_dsd = Mt4DepthStencilDesc {
                        depth_compare_function: if args.depth_enable != 0 {
                            d3d12_cmp_to_mt4(args.depth_func) as u32
                        } else {
                            mt4_hal::Mt4CompareFunction::Always as u32
                        },
                        depth_write_enabled: args.depth_enable != 0 && args.depth_write_mask != 0,
                        stencil_enabled: args.stencil_enable != 0,
                        front_face,
                        back_face,
                    };
                    let v0 = device.new_depth_stencil_state(&base_dsd)?;
                    let mut d1 = base_dsd;
                    d1.depth_write_enabled = false;
                    let v1 = device.new_depth_stencil_state(&d1)?;
                    let mut d2 = base_dsd;
                    d2.front_face.write_mask = 0;
                    d2.back_face.write_mask = 0;
                    let v2 = device.new_depth_stencil_state(&d2)?;
                    let mut d3 = d2;
                    d3.depth_write_enabled = false;
                    let v3 = device.new_depth_stencil_state(&d3)?;
                    (Some(v0.clone()), [Some(v0), Some(v1), Some(v2), Some(v3)])
                } else {
                    (None, [None, None, None, None])
                };

            Ok(Arc::new(PipelineState::Graphics(GraphicsPipelineData {
                pso,
                so_compute_pso,
                so_strides,
                so_rasterized_stream: args.so_rasterized_stream,
                ib_strip_cut_value: args.ib_strip_cut_value,
                depth_stencil_state,
                depth_stencil_variants,
                cull_mode: d3d12_cull_to_mt4(args.cull_mode),
                fill_mode: d3d12_fill_to_mt4(args.fill_mode),
                winding: if args.front_counter_clockwise != 0 {
                    mt4_hal::Mt4Winding::CounterClockwise
                } else {
                    mt4_hal::Mt4Winding::Clockwise
                },
                depth_clip: if args.depth_clip_enable != 0 {
                    mt4_hal::Mt4DepthClipMode::Clip
                } else {
                    mt4_hal::Mt4DepthClipMode::Clamp
                },
                sample_count: args.sample_count.max(1),
                dual_source_blending,
                rtv_formats,
                root_signature: root_sig,
            })))
        })?;

        if compiled_new && needs_flush.load(Ordering::Acquire) {
            self.flush_shard_inner(true)?;
        }
        Ok(state)
    }
}

impl Drop for PsoCache {
    fn drop(&mut self) {
        let _ = self.flush_shard();
    }
}

fn parse_semantic_name(bytes: &[u8; 64]) -> String {
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

fn parse_shard_filename(path: &Path) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_prefix("shard_")?.strip_suffix(".mt4archive")?;
    stem.parse::<u64>().ok()
}

fn hash_root_signature_layout(h: &mut Sha256, layout: &RootSignatureLayout) {
    h.update(&layout.flags.to_le_bytes());
    h.update(&(layout.params.len() as u32).to_le_bytes());
    for p in &layout.params {
        match p {
            RootParameter::DescriptorTable { ranges, visibility } => {
                h.update(&[0]);
                h.update(&visibility.to_le_bytes());
                h.update(&(ranges.len() as u32).to_le_bytes());
                for r in ranges {
                    h.update(&(r.range_type as u32).to_le_bytes());
                    h.update(&r.num_descriptors.to_le_bytes());
                    h.update(&r.base_shader_register.to_le_bytes());
                    h.update(&r.register_space.to_le_bytes());
                    h.update(&r.offset_in_descriptors_from_table_start.to_le_bytes());
                    h.update(&r.flags.to_le_bytes());
                }
            }
            RootParameter::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
                visibility,
            } => {
                h.update(&[1]);
                h.update(&visibility.to_le_bytes());
                h.update(&shader_register.to_le_bytes());
                h.update(&register_space.to_le_bytes());
                h.update(&num_32bit_values.to_le_bytes());
            }
            RootParameter::Descriptor {
                kind,
                shader_register,
                register_space,
                flags,
                visibility,
            } => {
                h.update(&[2]);
                h.update(&(*kind as u32).to_le_bytes());
                h.update(&visibility.to_le_bytes());
                h.update(&shader_register.to_le_bytes());
                h.update(&register_space.to_le_bytes());
                h.update(&flags.to_le_bytes());
            }
        }
    }
    h.update(&(layout.static_samplers.len() as u32).to_le_bytes());
    for ss in &layout.static_samplers {
        h.update(&ss.filter.to_le_bytes());
        h.update(&ss.addr_u.to_le_bytes());
        h.update(&ss.addr_v.to_le_bytes());
        h.update(&ss.addr_w.to_le_bytes());
        h.update(&ss.mip_lod_bias.to_le_bytes());
        h.update(&ss.max_anisotropy.to_le_bytes());
        h.update(&ss.comparison_func.to_le_bytes());
        h.update(&ss.border_color.to_le_bytes());
        h.update(&ss.min_lod.to_le_bytes());
        h.update(&ss.max_lod.to_le_bytes());
        h.update(&ss.shader_register.to_le_bytes());
        h.update(&ss.register_space.to_le_bytes());
        h.update(&ss.shader_visibility.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::time::{SystemTime, UNIX_EPOCH};

    use mt4_shader::{encode_mt4m, ShaderBytecode, ShaderError};

    struct CountingTranslator {
        inner: DirectMslTranslator,
        calls: Arc<AtomicUsize>,
    }

    impl ShaderTranslator for CountingTranslator {
        fn translate(
            &self,
            input: ShaderBytecode<'_>,
            root_sig: &RootSignatureLayout,
        ) -> Result<TranslatedShader, ShaderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.translate(input, root_sig)
        }

        fn translate_blob(
            &self,
            bytes: &[u8],
            root_sig: &RootSignatureLayout,
        ) -> Result<TranslatedShader, ShaderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            // Slow down slightly on first compile so concurrent threads reliably contend on SingleFlightMap
            std::thread::sleep(std::time::Duration::from_millis(15));
            self.inner.translate_blob(bytes, root_sig)
        }
    }

    /// Translator that preserves identical content_hash across distinct input keys? No:
    /// `SingleFlightMap` deduplicates after `translate_blob` computes `key`.
    /// To count actual Metal PSO compilations (which happen only on leader thread!),
    /// we verify via `pending_in_shard()` == 1 (only leader increments `pending_in_shard`),
    /// AND via a slow `PsoCache` wrapper that tests 8 concurrent threads returning identical `Arc::ptr_eq`.
    #[test]
    fn single_flight_8_threads_compile_once() {
        let dev = Mt4Device::create_system_default().expect("Metal 4 device");
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mt4_pso_sf_{nonce}"));

        let translate_calls = Arc::new(AtomicUsize::new(0));
        let translator = Arc::new(CountingTranslator {
            inner: DirectMslTranslator::default(),
            calls: translate_calls.clone(),
        });

        let cache = Arc::new(
            PsoCache::with_cache_dir_and_translator(&dev, Some(&dir), translator)
                .expect("PsoCache"),
        );

        let rs = Arc::new(
            RootSignatureState::from_layout(&dev, RootSignatureLayout::default()).expect("rs"),
        );
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void sf_kernel(device uint *buf [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    buf[id] = id + 42u;
}
"#;
        let cs_blob = Arc::new(encode_mt4m("sf_kernel", msl));

        const N: usize = 8;
        let barrier = Arc::new(Barrier::new(N));
        let mut handles = Vec::with_capacity(N);
        for _ in 0..N {
            let c = cache.clone();
            let d = dev.clone();
            let r = rs.clone();
            let b = cs_blob.clone();
            let bar = barrier.clone();
            handles.push(std::thread::spawn(move || {
                let args = UnixCreateComputePipelineStateArgs {
                    device: 0,
                    root_signature: 0,
                    cs_ptr: core::ptr::null(),
                    cs_len: 0,
                    node_mask: 0,
                    out_pso: 0,
                };
                bar.wait();
                c.create_compute_pso(&d, r, &b, &args)
                    .expect("concurrent create_compute_pso")
            }));
        }

        let results: Vec<Arc<PipelineState>> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();

        // Every thread receives the exact same Arc<PipelineState> instance.
        for r in &results[1..] {
            assert!(
                Arc::ptr_eq(&results[0], r),
                "followers did not receive leader's Arc<PipelineState>"
            );
        }
        // Only ONE thread compiled the PSO (incremented pending_in_shard by 1).
        assert_eq!(cache.pending_in_shard(), 1);
        assert_eq!(translate_calls.load(Ordering::SeqCst), N);

        // Flush shard and clean up.
        cache.flush_shard().expect("flush_shard");
        assert!(dir.join("shard_000000.mt4archive").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sharded_256_pso_flush_and_archive_reload_on_gpu() {
        let dev = Mt4Device::create_system_default().expect("Metal 4 device");
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mt4_pso_shard256_{nonce}"));

        let cache = PsoCache::with_cache_dir(&dev, &dir).expect("with_cache_dir");
        assert_eq!(cache.loaded_archive_count(), 0);
        assert_eq!(cache.shard_count(), 0);

        let rs = Arc::new(
            RootSignatureState::from_layout(&dev, RootSignatureLayout::default()).expect("rs"),
        );
        let args = UnixCreateComputePipelineStateArgs {
            device: 0,
            root_signature: 0,
            cs_ptr: core::ptr::null(),
            cs_len: 0,
            node_mask: 0,
            out_pso: 0,
        };

        // Compile 256 distinct compute PSOs -> triggers automatic shard_000000.mt4archive flush.
        let mut blobs = Vec::with_capacity(SHARD_MAX_PSOS);
        for i in 0..SHARD_MAX_PSOS {
            let fn_name = format!("k_{i}");
            let msl = format!(
                "#include <metal_stdlib>\nusing namespace metal;\n\
                 kernel void {fn_name}(device uint *out [[buffer(0)]], uint id [[thread_position_in_grid]]) {{\n\
                     out[id] = {i}u + id;\n\
                 }}\n"
            );
            let blob = encode_mt4m(&fn_name, &msl);
            cache
                .create_compute_pso(&dev, rs.clone(), &blob, &args)
                .expect("compile compute PSO");
            blobs.push(blob);
        }

        let shard0 = dir.join("shard_000000.mt4archive");
        assert!(
            shard0.exists(),
            "expected automatic 256-PSO shard flush at {}",
            shard0.display()
        );
        assert!(
            !dir.join("shard_000000.mt4archive.tmp").exists(),
            "temp shard file must be atomically renamed away"
        );
        assert_eq!(cache.shard_count(), 1);
        assert_eq!(cache.pending_in_shard(), 0);
        assert_eq!(cache.loaded_archive_count(), 1);

        // Compile 1 more PSO (257th) -> stays in shard 1 until explicit flush_shard().
        let extra_msl = "#include <metal_stdlib>\nusing namespace metal;\n\
            kernel void k_extra(device uint *out [[buffer(0)]], uint id [[thread_position_in_grid]]) {\n\
                out[id] = 0xCAFEBABEu;\n\
            }\n";
        let extra_blob = encode_mt4m("k_extra", extra_msl);
        cache
            .create_compute_pso(&dev, rs.clone(), &extra_blob, &args)
            .expect("compile 257th PSO");
        assert_eq!(cache.pending_in_shard(), 1);
        cache.flush_shard().expect("explicit flush_shard");
        assert!(dir.join("shard_000001.mt4archive").exists());
        assert_eq!(cache.shard_count(), 2);
        assert_eq!(cache.loaded_archive_count(), 2);
        drop(cache);

        // Reload a fresh PsoCache from the same cache directory and verify it loads both immutable
        // MTL4Archives and executes a reloaded PSO on M5 Max Metal 4 GPU!
        let reloaded = PsoCache::with_cache_dir(&dev, &dir).expect("reload PsoCache");
        assert_eq!(reloaded.loaded_archive_count(), 2);
        assert_eq!(reloaded.shard_count(), 2);

        let pso_state = reloaded
            .create_compute_pso(&dev, rs, &blobs[7], &args)
            .expect("create_compute_pso with loaded MTL4Archives");
        assert_eq!(reloaded.pending_in_shard(), 0);
        reloaded.flush_shard().expect("flush after warm hit");
        assert_eq!(reloaded.shard_count(), 2);
        let compute_pso = match &*pso_state {
            PipelineState::Compute(c) => &c.pso,
            PipelineState::Graphics(_) => panic!("expected compute PSO"),
        };

        // Run on real Metal 4 GPU and verify output == 7 + id!
        let out_buf = dev
            .new_buffer(16, mt4_hal::Mt4ResourceOptions::STORAGE_MODE_SHARED)
            .expect("out_buf");
        let res_set = dev.new_residency_set(2, Some("pso_test_rs")).unwrap();
        res_set.add_allocations(&[&out_buf]);
        res_set.commit();

        let queue = dev.new_command_queue(Some("pso_test_q")).unwrap();
        queue.add_residency_set(&res_set);
        let mut alloc = dev.new_command_allocator(None).unwrap();
        let mut cb = dev.new_command_buffer().unwrap();
        let ev = dev.new_shared_event().unwrap();

        let mut arg_table = dev
            .new_argument_table(&mt4_hal::ArgumentTableDescriptor {
                max_buffer_bind_count: 31,
                max_texture_bind_count: 16,
                max_sampler_state_bind_count: 16,
                initialize_bindings: true,
                support_attribute_strides: false,
                label: None,
            })
            .unwrap();
        arg_table.set_address(out_buf.gpu_address(), 0);

        cb.begin(&mut alloc);
        cb.use_residency_set(&res_set);
        {
            let mut enc = cb.compute_encoder().unwrap();
            enc.set_pipeline_state(compute_pso);
            enc.set_argument_table(Some(&arg_table));
            enc.dispatch_threads(
                mt4_hal::Mt4Size {
                    width: 4,
                    height: 1,
                    depth: 1,
                },
                mt4_hal::Mt4Size {
                    width: 4,
                    height: 1,
                    depth: 1,
                },
            );
            enc.end();
        }
        cb.end();
        queue.commit(&[&cb]);
        queue.signal_event(&ev, 1);
        assert!(ev.wait_until_signaled(1, 5_000), "GPU timeout");

        let slice = unsafe { out_buf.as_slice().unwrap() };
        for i in 0..4u32 {
            let val = u32::from_le_bytes(
                slice[(i * 4) as usize..(i * 4 + 4) as usize]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(val, 7 + i);
        }

        queue.remove_residency_set(&res_set);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_input_element(
        name: &str,
        semantic_index: u32,
        format: u32,
        input_slot: u32,
        aligned_byte_offset: u32,
    ) -> InputElementWire {
        let mut semantic_name = [0u8; 64];
        let bytes = name.as_bytes();
        let copy_len = bytes.len().min(63);
        semantic_name[..copy_len].copy_from_slice(&bytes[..copy_len]);
        InputElementWire {
            semantic_name,
            semantic_index,
            format,
            input_slot,
            aligned_byte_offset,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }
    }

    fn default_gfx_args() -> UnixCreateGraphicsPipelineStateArgs {
        UnixCreateGraphicsPipelineStateArgs {
            device: 0,
            root_signature: 0,
            vs_ptr: core::ptr::null(),
            vs_len: 0,
            _pad_vs: 0,
            ps_ptr: core::ptr::null(),
            ps_len: 0,
            _pad_ps: 0,
            input_elements_ptr: core::ptr::null(),
            num_input_elements: 0,
            primitive_topology_type: 3,
            num_render_targets: 1,
            dsv_format: 0,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            sample_count: 1,
            sample_quality: 0,
            sample_mask: u32::MAX,
            cull_mode: 1,
            fill_mode: 3,
            front_counter_clockwise: 0,
            depth_clip_enable: 1,
            depth_enable: 0,
            depth_write_mask: 0,
            depth_func: 2,
            stencil_enable: 0,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            has_stream_output: 0,
            _pad_st: [0; 1],
            front_stencil_fail_op: 1,
            front_stencil_depth_fail_op: 1,
            front_stencil_pass_op: 1,
            front_stencil_func: 8,
            back_stencil_fail_op: 1,
            back_stencil_depth_fail_op: 1,
            back_stencil_pass_op: 1,
            back_stencil_func: 8,
            blend_enable: [0; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            render_target_write_mask: [0x0f; 8],
            so_entries_ptr: core::ptr::null(),
            num_so_entries: 0,
            so_num_strides: 0,
            so_strides: [0; 4],
            so_rasterized_stream: 0,
            ib_strip_cut_value: 0,
            out_pso: 0,
        }
    }

    #[test]
    fn aligned_byte_offset_overflow_returns_invalid_arg() {
        let dev = Mt4Device::create_system_default().expect("Metal 4 device");
        let cache = PsoCache::new(&dev).expect("PsoCache");
        let rs = Arc::new(
            RootSignatureState::from_layout(&dev, RootSignatureLayout::default()).expect("rs"),
        );
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
struct VsIn { float4 pos [[attribute(0)]]; };
struct VsOut { float4 pos [[position]]; };
vertex VsOut vs_ovf(VsIn v [[stage_in]]) { VsOut o; o.pos = v.pos; return o; }
fragment float4 ps_ovf() { return float4(1.0); }
"#;
        let vs_blob = encode_mt4m("vs_ovf", msl);
        let ps_blob = encode_mt4m("ps_ovf", msl);
        let bad_elements = [make_input_element("POSITION", 0, 2, 0, u32::MAX - 4)];
        let args = default_gfx_args();

        let err = cache
            .create_graphics_pso(&dev, rs, &vs_blob, Some(&ps_blob), &bad_elements, &args)
            .err()
            .expect("expected InvalidArg on aligned_byte_offset overflow");
        assert!(matches!(err, Mt4Error::InvalidArg(_)), "unexpected error: {err:?}");
    }

    #[test]
    fn concurrent_shard_flush_accounting_no_miscount() {
        let dev = Mt4Device::create_system_default().expect("Metal 4 device");
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mt4_pso_race_{nonce}"));
        let cache = Arc::new(PsoCache::with_cache_dir(&dev, &dir).expect("with_cache_dir"));
        let rs = Arc::new(
            RootSignatureState::from_layout(&dev, RootSignatureLayout::default()).expect("rs"),
        );

        const WORKERS: usize = 8;
        const PER_WORKER: usize = 36; // 288 distinct PSOs (> SHARD_MAX_PSOS)
        let stop_flusher = Arc::new(AtomicBool::new(false));
        let stop_clone = stop_flusher.clone();
        let cache_flusher = cache.clone();
        let flusher = std::thread::spawn(move || {
            while !stop_clone.load(Ordering::Acquire) {
                cache_flusher.flush_shard().expect("concurrent flush_shard");
                std::thread::yield_now();
            }
        });

        let mut handles = Vec::with_capacity(WORKERS);
        for w in 0..WORKERS {
            let c = cache.clone();
            let d = dev.clone();
            let r = rs.clone();
            handles.push(std::thread::spawn(move || {
                let args = UnixCreateComputePipelineStateArgs {
                    device: 0,
                    root_signature: 0,
                    cs_ptr: core::ptr::null(),
                    cs_len: 0,
                    node_mask: 0,
                    out_pso: 0,
                };
                for j in 0..PER_WORKER {
                    let id = w * PER_WORKER + j;
                    let fn_name = format!("rk_{id}");
                    let msl = format!(
                        "#include <metal_stdlib>\nusing namespace metal;\n\
                         kernel void {fn_name}(device uint *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {{\n\
                             out[gid] = {id}u;\n\
                         }}\n"
                    );
                    let blob = encode_mt4m(&fn_name, &msl);
                    c.create_compute_pso(&d, r.clone(), &blob, &args)
                        .expect("concurrent compute PSO");
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        stop_flusher.store(true, Ordering::Release);
        flusher.join().unwrap();

        cache.flush_shard().expect("final flush_shard");
        assert_eq!(cache.pending_in_shard(), 0);
        assert_eq!(cache.loaded_archive_count(), cache.shard_count());
        assert!(cache.shard_count() >= 1);

        let shard_count = cache.shard_count();
        drop(cache);

        let reloaded = PsoCache::with_cache_dir(&dev, &dir).expect("reload");
        assert_eq!(reloaded.loaded_archive_count(), shard_count);
        assert_eq!(reloaded.shard_count(), shard_count);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn make_sm5_sig(elements: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
        let count = elements.len() as u32;
        let str_offset_base = 8u32 + count * 24;
        let mut strings = Vec::new();
        let mut entries = Vec::new();
        for &(name, sem_idx, sys_val, comp_type, reg, mask, rw_mask) in elements {
            let name_off = str_offset_base + strings.len() as u32;
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
            entries.extend_from_slice(&name_off.to_le_bytes());
            entries.extend_from_slice(&sem_idx.to_le_bytes());
            entries.extend_from_slice(&sys_val.to_le_bytes());
            entries.extend_from_slice(&comp_type.to_le_bytes());
            entries.extend_from_slice(&reg.to_le_bytes());
            entries.push(mask);
            entries.push(rw_mask);
            entries.extend_from_slice(&[0u8; 2]);
        }
        let mut out = Vec::new();
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&entries);
        out.extend_from_slice(&strings);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out
    }

    fn wrap_dxbc_chunks(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let hdr_sz = 32 + 4 * chunks.len();
        let mut cur = hdr_sz;
        let mut offs = Vec::with_capacity(chunks.len());
        let mut body = Vec::new();
        for &(tag, data) in chunks {
            offs.push(cur as u32);
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
            cur += 8 + data.len();
        }
        let mut dxbc = Vec::with_capacity(cur);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&(cur as u32).to_le_bytes());
        dxbc.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for o in offs {
            dxbc.extend_from_slice(&o.to_le_bytes());
        }
        dxbc.extend_from_slice(&body);
        dxbc
    }

    #[test]
    fn dxbc_vs_5_0_and_ps_5_0_input_layout_compiles_and_executes_on_gpu() {
        let temp_extract_dir;
        let irconv_path = if let Some(p) = std::env::var_os("MT4_IRCONVERTER_PATH") {
            let pb = PathBuf::from(p);
            if !pb.exists() {
                return;
            }
            temp_extract_dir = None;
            pb
        } else if let Some(zip_env) = std::env::var_os("MT4_D3DMETAL_ZIP") {
            let zip_path = PathBuf::from(zip_env);
            if !zip_path.exists() {
                eprintln!(
                    "skipping DXBC graphics PSO test: MT4_D3DMETAL_ZIP not found (set MT4_IRCONVERTER_PATH)"
                );
                return;
            }
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!("mt4_pso_dxbc_gfx_{nonce}"));
            std::fs::create_dir_all(&dir).unwrap();
            let st = std::process::Command::new("unzip")
                .arg("-q")
                .arg("-o")
                .arg(&zip_path)
                .arg("D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib")
                .arg("D3DMetal.framework/Versions/A/Resources/libdxilconv.dylib")
                .arg("-d")
                .arg(&dir)
                .status()
                .unwrap();
            if !st.success() {
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
            temp_extract_dir = Some(dir.clone());
            dir.join("D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib")
        } else {
            eprintln!("skipping DXBC graphics PSO test: set MT4_IRCONVERTER_PATH or MT4_D3DMETAL_ZIP");
            return;
        };

        let op = |code: u32, len: u32| -> u32 { (len << 24) | code };
        let op1d = |rt: u32, idx: u32, sel: u32, m: u32| -> [u32; 2] {
            [2 | ((sel & 3) << 2) | ((m & 0xFF) << 4) | ((rt & 0xFF) << 12) | (1 << 20), idx]
        };

        let isgn_vs = make_sm5_sig(&[
            ("POSITION", 0, 0, 3, 0, 0xF, 0xF),
            ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x3),
            ("COLOR", 0, 0, 3, 2, 0xF, 0xF),
        ]);
        let osgn_vs = make_sm5_sig(&[
            ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
            ("TEXCOORD", 0, 0, 3, 1, 0x3, 0xC),
            ("COLOR", 0, 0, 3, 2, 0xF, 0x0),
        ]);
        let mut vs_w = vec![0x0001_0050u32, 0, 0x0100_086a];
        vs_w.push(op(0x5f, 3)); vs_w.extend_from_slice(&op1d(1, 0, 0, 0xF));
        vs_w.push(op(0x5f, 3)); vs_w.extend_from_slice(&op1d(1, 1, 0, 0x3));
        vs_w.push(op(0x5f, 3)); vs_w.extend_from_slice(&op1d(1, 2, 0, 0xF));
        vs_w.push(op(0x67, 4)); vs_w.extend_from_slice(&op1d(2, 0, 0, 0xF)); vs_w.push(1);
        vs_w.push(op(0x65, 3)); vs_w.extend_from_slice(&op1d(2, 1, 0, 0x3));
        vs_w.push(op(0x65, 3)); vs_w.extend_from_slice(&op1d(2, 2, 0, 0xF));
        vs_w.push(op(0x36, 5)); vs_w.extend_from_slice(&op1d(2, 0, 0, 0xF)); vs_w.extend_from_slice(&op1d(1, 0, 1, 0xE4));
        vs_w.push(op(0x36, 5)); vs_w.extend_from_slice(&op1d(2, 1, 0, 0x3)); vs_w.extend_from_slice(&op1d(1, 1, 1, 0xE4));
        vs_w.push(op(0x36, 5)); vs_w.extend_from_slice(&op1d(2, 2, 0, 0xF)); vs_w.extend_from_slice(&op1d(1, 2, 1, 0xE4));
        vs_w.push(op(0x3e, 1));
        vs_w[1] = vs_w.len() as u32;
        let shex_vs: Vec<u8> = vs_w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let vs_dxbc = wrap_dxbc_chunks(&[(b"ISGN", &isgn_vs), (b"OSGN", &osgn_vs), (b"SHEX", &shex_vs)]);

        let isgn_ps = make_sm5_sig(&[
            ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
            ("TEXCOORD", 0, 0, 3, 1, 0x3, 0x3),
            ("COLOR", 0, 0, 3, 2, 0xF, 0xF),
        ]);
        let osgn_ps = make_sm5_sig(&[("SV_Target", 0, 0, 3, 0, 0xF, 0x0)]);
        let mut ps_w = vec![0x0000_0050u32, 0, 0x0100_086a];
        ps_w.push(op(0x62, 3) | (2 << 11)); ps_w.extend_from_slice(&op1d(1, 1, 0, 0x3));
        ps_w.push(op(0x62, 3) | (2 << 11)); ps_w.extend_from_slice(&op1d(1, 2, 0, 0xF));
        ps_w.push(op(0x65, 3)); ps_w.extend_from_slice(&op1d(2, 0, 0, 0xF));
        ps_w.push(op(0x00, 7)); ps_w.extend_from_slice(&op1d(2, 0, 0, 0x3)); vs_w.clear();
        ps_w.extend_from_slice(&op1d(1, 2, 1, 0xE4)); ps_w.extend_from_slice(&op1d(1, 1, 1, 0xE4));
        ps_w.push(op(0x36, 5)); ps_w.extend_from_slice(&op1d(2, 0, 0, 0xC)); ps_w.extend_from_slice(&op1d(1, 2, 1, 0xE4));
        ps_w.push(op(0x3e, 1));
        ps_w[1] = ps_w.len() as u32;
        let shex_ps: Vec<u8> = ps_w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let ps_dxbc = wrap_dxbc_chunks(&[(b"ISGN", &isgn_ps), (b"OSGN", &osgn_ps), (b"SHEX", &shex_ps)]);

        let dev = Mt4Device::create_system_default().expect("Metal 4 device");
        let ir = mt4_shader::MetalIrConverterTranslator::new(&irconv_path, None).unwrap();
        let comp = mt4_shader::CompositeTranslator::new(DirectMslTranslator::default(), Some(ir));
        let cache = PsoCache::with_translator(&dev, Arc::new(comp)).unwrap();
        let rs = Arc::new(
            RootSignatureState::from_layout(&dev, RootSignatureLayout::default()).expect("rs"),
        );

        // Verify DXBC cs_5_0 [numthreads(4, 4, 1)] populates ComputePipelineData::threads_per_threadgroup.
        {
            let empty_sig = [0u32, 8]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>();
            let cs_w = [
                0x0005_0050u32,
                8,
                0x0100_086a,
                0x0400_009b,
                4,
                4,
                1,
                0x0100_003e,
            ];
            let shex_cs: Vec<u8> = cs_w.iter().flat_map(|w| w.to_le_bytes()).collect();
            let cs_dxbc =
                wrap_dxbc_chunks(&[(b"ISGN", &empty_sig), (b"OSGN", &empty_sig), (b"SHEX", &shex_cs)]);
            let cs_args = UnixCreateComputePipelineStateArgs {
                device: 0,
                root_signature: 0,
                cs_ptr: core::ptr::null(),
                cs_len: 0,
                node_mask: 0,
                out_pso: 0,
            };
            let cs_pso_state = cache
                .create_compute_pso(&dev, rs.clone(), &cs_dxbc, &cs_args)
                .expect("create_compute_pso with DXBC cs_5_0 [numthreads(4,4,1)]");
            match &*cs_pso_state {
                PipelineState::Compute(c) => {
                    assert_eq!(c.threads_per_threadgroup, [4, 4, 1]);
                }
                PipelineState::Graphics(_) => panic!("expected compute PSO"),
            }
        }

        // Deliberately pass InputElements out-of-order across multiple slots and with APPEND offset!
        let input_elements = [
            make_input_element("COLOR", 0, 2, 1, 0),
            make_input_element("POSITION", 0, 2, 0, 0),
            make_input_element("TEXCOORD", 0, 16, 0, u32::MAX),
        ];
        let args = default_gfx_args();
        let pso_state = cache
            .create_graphics_pso(&dev, rs, &vs_dxbc, Some(&ps_dxbc), &input_elements, &args)
            .expect("create_graphics_pso with DXBC vs_5_0 + ps_5_0 + InputLayout");
        let gfx_pso = match &*pso_state {
            PipelineState::Graphics(g) => &g.pso,
            PipelineState::Compute(_) => panic!("expected graphics PSO"),
        };

        #[rustfmt::skip]
        let vb0_data: [f32; 18] = [
            -1.0, -1.0, 0.0, 1.0,  0.25, 0.50,
             3.0, -1.0, 0.0, 1.0,  0.25, 0.50,
            -1.0,  3.0, 0.0, 1.0,  0.25, 0.50,
        ];
        #[rustfmt::skip]
        let vb1_data: [f32; 12] = [
            0.25, 0.25, 0.75, 1.0,
            0.25, 0.25, 0.75, 1.0,
            0.25, 0.25, 0.75, 1.0,
        ];
        let vb0 = dev
            .new_buffer_with_bytes(
                unsafe {
                    core::slice::from_raw_parts(
                        vb0_data.as_ptr() as *const u8,
                        core::mem::size_of_val(&vb0_data),
                    )
                },
                mt4_hal::Mt4ResourceOptions::STORAGE_MODE_SHARED,
            )
            .unwrap();
        let vb1 = dev
            .new_buffer_with_bytes(
                unsafe {
                    core::slice::from_raw_parts(
                        vb1_data.as_ptr() as *const u8,
                        core::mem::size_of_val(&vb1_data),
                    )
                },
                mt4_hal::Mt4ResourceOptions::STORAGE_MODE_SHARED,
            )
            .unwrap();
        let rt_tex = dev
            .new_texture(&mt4_hal::TextureDescriptor {
                texture_type: mt4_hal::Mt4TextureType::D2,
                pixel_format: mt4_hal::Mt4PixelFormat::RGBA8_UNORM,
                width: 4,
                height: 4,
                storage_mode: mt4_hal::Mt4StorageMode::Private,
                usage: mt4_hal::Mt4TextureUsage::RENDER_TARGET | mt4_hal::Mt4TextureUsage::SHADER_READ,
                ..Default::default()
            })
            .unwrap();
        let readback = dev
            .new_buffer(64, mt4_hal::Mt4ResourceOptions::STORAGE_MODE_SHARED)
            .unwrap();

        let res_set = dev.new_residency_set(8, Some("pso_dxbc_rs")).unwrap();
        res_set.add_allocations(&[&vb0, &vb1, &rt_tex, &readback]);
        res_set.commit();
        let queue = dev.new_command_queue(Some("pso_dxbc_q")).unwrap();
        queue.add_residency_set(&res_set);
        let mut alloc = dev.new_command_allocator(None).unwrap();
        let mut cb = dev.new_command_buffer().unwrap();
        let ev = dev.new_shared_event().unwrap();

        let mut arg_table = dev
            .new_argument_table(&mt4_hal::ArgumentTableDescriptor {
                max_buffer_bind_count: 31,
                max_texture_bind_count: 16,
                max_sampler_state_bind_count: 16,
                initialize_bindings: true,
                support_attribute_strides: true,
                label: None,
            })
            .unwrap();
        arg_table.set_address_with_stride(vb0.gpu_address(), 24, 16);
        arg_table.set_address_with_stride(vb1.gpu_address(), 16, 17);

        cb.begin(&mut alloc);
        cb.use_residency_set(&res_set);
        {
            let rp = mt4_hal::RenderPassDesc {
                color_attachments: vec![mt4_hal::ColorAttachmentPassDesc {
                    texture: Some(&rt_tex),
                    level: 0,
                    slice: 0,
                    depth_plane: 0,
                    load_action: mt4_hal::Mt4LoadAction::Clear,
                    store_action: mt4_hal::Mt4StoreAction::Store,
                    clear_color: [0.0, 0.0, 0.0, 0.0],
                }],
                render_target_width: 4,
                render_target_height: 4,
                ..Default::default()
            };
            let mut ren = cb.render_encoder(&rp).unwrap();
            ren.set_pipeline_state(gfx_pso);
            ren.set_viewport(mt4_hal::Mt4Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: 4.0,
                height: 4.0,
                z_near: 0.0,
                z_far: 1.0,
            });
            ren.set_scissor_rect(mt4_hal::Mt4ScissorRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            });
            ren.set_argument_table(
                Some(&arg_table),
                mt4_hal::Mt4RenderStages::VERTEX | mt4_hal::Mt4RenderStages::FRAGMENT,
            );
            ren.draw_primitives(mt4_hal::Mt4PrimitiveType::Triangle, 0, 3, 1, 0);
            ren.end();
        }
        {
            let mut comp_enc = cb.compute_encoder().unwrap();
            comp_enc.barrier_after_queue_stages(
                mt4_hal::Mt4Stages::FRAGMENT,
                mt4_hal::Mt4Stages::BLIT,
                mt4_hal::Mt4VisibilityOptions::DEVICE,
            );
            comp_enc.copy_texture_to_buffer(
                &rt_tex,
                0,
                0,
                mt4_hal::Mt4Origin { x: 0, y: 0, z: 0 },
                mt4_hal::Mt4Size {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                &readback,
                0,
                16,
                64,
            );
            comp_enc.end();
        }
        cb.end();
        queue.commit(&[&cb]);
        queue.signal_event(&ev, 1);
        assert!(ev.wait_until_signaled(1, 5_000), "GPU timeout");

        let pixels = unsafe { readback.as_slice().unwrap() };
        for px in pixels.chunks_exact(4) {
            assert!((px[0] as i32 - 128).abs() <= 2, "R mismatch: {:?}", px);
            assert!((px[1] as i32 - 191).abs() <= 2, "G mismatch: {:?}", px);
            assert!((px[2] as i32 - 191).abs() <= 2, "B mismatch: {:?}", px);
            assert_eq!(px[3], 255, "A mismatch: {:?}", px);
        }

        queue.remove_residency_set(&res_set);
        if let Some(d) = temp_extract_dir {
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}
