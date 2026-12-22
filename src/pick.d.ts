export interface PickOptions {
  /** Ask for the relaxed SIMD build. Its output can differ from the simd build's and between processors. */
  relaxed?: boolean;
  /** With `relaxed`, use relaxed SIMD on processors other than x86 as well. */
  allowRelaxedOffX86?: boolean;
  /** Relaxed SIMD failed to start here before: use the simd files. */
  relaxedFailed?: boolean;
  /** Validates a WebAssembly module; defaults to `WebAssembly.validate`. */
  validate?: (bytes: Uint8Array) => boolean;
  /** Resolves the processor architecture; defaults to `navigator.userAgentData.getHighEntropyValues`. */
  architecture?: () => Promise<string | undefined>;
}

export interface PickResult {
  variant: 'simd' | 'relaxed';
  wasmPaths: { mjs: string; wasm: string };
}

/** Chooses the engine files under `base`, the URL of the folder holding `wasm-simd/` and `wasm-relaxed/`: simd unless `relaxed` is set, and then relaxed SIMD on x86 only. */
export function pick(base: string, opts?: PickOptions): Promise<PickResult>;
