const PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0, 65, 1, 253, 15, 65, 2, 253,
  15, 65, 3, 253, 15, 253, 147, 2, 11,
]);

const VARIANTS = {
  simd: { dir: 'wasm-simd', mjs: 'ort-wasm-simd-threaded.mjs', wasm: 'ort-wasm-simd-threaded.wasm' },
  relaxed: { dir: 'wasm-relaxed', mjs: 'ort-wasm-relaxedsimd-threaded.mjs', wasm: 'ort-wasm-relaxedsimd-threaded.wasm' },
};

const validate = (bytes) => globalThis.WebAssembly.validate(bytes);
const architecture = async () =>
  (await globalThis.navigator.userAgentData.getHighEntropyValues(['architecture'])).architecture;

async function relaxed(opts) {
  if (!opts.relaxed) return false;
  try {
    if (opts.relaxedFailed || (opts.validate ?? validate)(PROBE) !== true) return false;
    return Boolean(opts.allowRelaxedOffX86) || (await (opts.architecture ?? architecture)()) === 'x86';
  } catch {
    return false;
  }
}

export async function pick(base, opts = {}) {
  if (typeof base !== 'string' || base === '') throw new TypeError('pick: base must be a non-empty string');
  const variant = (await relaxed(opts)) ? 'relaxed' : 'simd';
  const { dir, mjs, wasm } = VARIANTS[variant];
  const root = `${base.replace(/\/+$/, '')}/${dir}/`;
  return { variant, wasmPaths: { mjs: root + mjs, wasm: root + wasm } };
}
