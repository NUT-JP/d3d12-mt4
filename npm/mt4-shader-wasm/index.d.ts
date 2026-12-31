export type BindingModel = "standalone" | "mt4-bindless" | "mt4" | 0 | 1;

export type ShaderFormat = "DXBC" | "DXIL";

export type ResourceKind = "Cbv" | "Srv" | "Uav" | "Sampler";

export type WgslBindingKind =
  | "UniformBuffer"
  | "StorageBufferReadOnly"
  | "StorageBufferReadWrite"
  | "Texture"
  | "DepthTexture"
  | "StorageTextureWrite"
  | "StorageTextureReadWrite"
  | "Sampler"
  | "ComparisonSampler";

export interface SignatureElement {
  name: string;
  index: number;
  type: string;
}

export interface StandaloneMslBinding {
  kind: ResourceKind;
  register: number;
  space: number;
  msl_space: "Buffer" | "Texture" | "Sampler";
  msl_index: number;
  msl_name: string;
}

export interface WgslBinding {
  kind: ResourceKind;
  register: number;
  space: number;
  wgsl_group: number;
  wgsl_binding: number;
  wgsl_kind: WgslBindingKind;
  wgsl_name: string;
}

export interface TranslationStats {
  basic_blocks?: number;
  temps?: number;
  instructions: number;
  cbvs: number;
  srvs: number;
  uavs: number;
  samplers: number;
}

export interface ShaderTranslationSuccess {
  ok: true;
  format: ShaderFormat;
  stage: string;
  shader_model: string;
  entry_point: string;
  binding_model: "standalone" | "mt4-bindless";
  threads_per_threadgroup: [number, number, number];
  msl_source: string;
  ir_source: string;
  inputs: SignatureElement[];
  outputs: SignatureElement[];
  bindings: StandaloneMslBinding[];
  wgsl_source: string;
  wgsl_entry_point: string;
  wgsl_bindings: WgslBinding[];
  wgsl_error: string;
  stats: TranslationStats;
}

export interface ShaderTranslationError {
  ok: false;
  error: string;
}

export type ShaderTranslationResult = ShaderTranslationSuccess | ShaderTranslationError;

export interface WgslTranslationResult {
  format: ShaderFormat;
  stage: string;
  shader_model: string;
  entry_point: string;
  threads_per_threadgroup: [number, number, number];
  bindings: WgslBinding[];
  wgsl_source: string;
}

export interface MslTranslationResult {
  format: ShaderFormat;
  stage: string;
  shader_model: string;
  binding_model: "standalone" | "mt4-bindless";
  entry_point: string;
  threads_per_threadgroup: [number, number, number];
  bindings: StandaloneMslBinding[];
  msl_source: string;
}

export interface TranslateOptions {
  bindingModel?: BindingModel;
}

export interface CreateCompilerOptions {
  wasmBytes?: Uint8Array | ArrayBuffer | ArrayBufferView;
  wasmUrl?: string | URL;
}

export interface ShaderCompiler {
  translate(bytes: Uint8Array | ArrayBuffer | ArrayBufferView, options?: TranslateOptions): ShaderTranslationResult;
  translateToWgsl(bytes: Uint8Array | ArrayBuffer | ArrayBufferView): WgslTranslationResult;
  translateToMsl(bytes: Uint8Array | ArrayBuffer | ArrayBufferView, options?: TranslateOptions): MslTranslationResult;
  loadPreset(presetId: 0 | 1 | 2 | 3, options?: TranslateOptions): ShaderTranslationResult;
}

export function createShaderCompiler(options?: CreateCompilerOptions): Promise<ShaderCompiler>;
export function translateShader(
  bytes: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: TranslateOptions
): Promise<ShaderTranslationResult>;
export function translateToWgsl(
  bytes: Uint8Array | ArrayBuffer | ArrayBufferView
): Promise<WgslTranslationResult>;
export function translateToMsl(
  bytes: Uint8Array | ArrayBuffer | ArrayBufferView,
  options?: TranslateOptions
): Promise<MslTranslationResult>;
export function loadPreset(
  presetId: 0 | 1 | 2 | 3,
  options?: TranslateOptions
): Promise<ShaderTranslationResult>;
