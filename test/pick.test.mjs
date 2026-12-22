import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { pick } from '../src/pick.mjs';
import { loadTarget } from '../tools/target.mjs';

const BASE = 'https://cdn.example/engine';
const valid = () => true;
const invalid = () => false;
const x86 = async () => 'x86';
const arm = async () => 'arm';

const withGlobal = async (name, value, fn) => {
  const saved = Object.getOwnPropertyDescriptor(globalThis, name);
  Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  try {
    return await fn();
  } finally {
    if (saved) Object.defineProperty(globalThis, name, saved);
    else delete globalThis[name];
  }
};

test('simd by default on every processor', async () => {
  assert.equal((await pick(BASE)).variant, 'simd');
  for (const architecture of [x86, arm]) {
    for (const opts of [{}, { relaxed: false }, { allowRelaxedOffX86: true }]) {
      assert.equal((await pick(BASE, { validate: valid, architecture, ...opts })).variant, 'simd');
    }
  }
});

test('relaxed on x86 when asked for and the probe validates', async () => {
  const r = await pick(BASE, { relaxed: true, validate: valid, architecture: x86 });
  assert.equal(r.variant, 'relaxed');
  assert.ok(r.wasmPaths.wasm.endsWith('wasm-relaxed/ort-wasm-relaxedsimd-threaded.wasm'));
  assert.ok(r.wasmPaths.mjs.endsWith('wasm-relaxed/ort-wasm-relaxedsimd-threaded.mjs'));
});

test('the probe is a relaxed SIMD module', async () => {
  let seen;
  await pick(BASE, { relaxed: true, validate: (bytes) => ((seen = bytes), true), architecture: x86 });
  assert.ok(seen instanceof Uint8Array);
  assert.deepEqual([...seen.subarray(0, 4)], [0, 97, 115, 109]);
  assert.equal(seen.length, 40);
});

test('simd when the probe does not validate', async () => {
  const r = await pick(BASE, { relaxed: true, validate: invalid, architecture: x86 });
  assert.equal(r.variant, 'simd');
  assert.ok(r.wasmPaths.wasm.endsWith('wasm-simd/ort-wasm-simd-threaded.wasm'));
  assert.ok(r.wasmPaths.mjs.endsWith('wasm-simd/ort-wasm-simd-threaded.mjs'));
});

test('simd on arm even when relaxed is asked for and the probe validates', async () => {
  assert.equal((await pick(BASE, { relaxed: true, validate: valid, architecture: arm })).variant, 'simd');
});

test('relaxed on arm only with allowRelaxedOffX86', async () => {
  assert.equal((await pick(BASE, { relaxed: true, validate: valid, architecture: arm, allowRelaxedOffX86: true })).variant, 'relaxed');
  assert.equal((await pick(BASE, { relaxed: true, validate: invalid, architecture: arm, allowRelaxedOffX86: true })).variant, 'simd');
});

test('simd when the architecture cannot be read', async () => {
  const unreadable = [
    async () => undefined,
    async () => '',
    async () => 'x86-64',
    () => Promise.reject(new Error('denied')),
    () => {
      throw new Error('no userAgentData');
    },
  ];
  for (const architecture of unreadable) {
    assert.equal((await pick(BASE, { relaxed: true, validate: valid, architecture })).variant, 'simd');
  }
  await withGlobal('navigator', {}, async () => {
    assert.equal((await pick(BASE, { relaxed: true, validate: valid })).variant, 'simd');
  });
  const uaData = { getHighEntropyValues: async () => ({ architecture: 'x86' }) };
  await withGlobal('navigator', { userAgentData: uaData }, async () => {
    assert.equal((await pick(BASE, { relaxed: true, validate: valid })).variant, 'relaxed');
  });
});

test('simd after a recorded relaxed failure', async () => {
  const r = await pick(BASE, { relaxed: true, validate: valid, architecture: x86, relaxedFailed: true });
  assert.equal(r.variant, 'simd');
});

test('simd when WebAssembly or navigator is absent', async () => {
  await withGlobal('WebAssembly', undefined, async () => {
    assert.equal((await pick(BASE, { relaxed: true, architecture: x86 })).variant, 'simd');
  });
  await withGlobal('navigator', undefined, async () => {
    assert.equal((await pick(BASE, { relaxed: true, validate: valid })).variant, 'simd');
  });
  const throwing = () => {
    throw new Error('no WebAssembly');
  };
  assert.equal((await pick(BASE, { relaxed: true, validate: throwing, architecture: x86 })).variant, 'simd');
  assert.equal((await pick(BASE, { relaxed: true, validate: () => 1, architecture: x86 })).variant, 'simd');
});

test('a base without a trailing slash gives the same URLs', async () => {
  for (const opts of [{ relaxed: true, validate: valid, architecture: x86 }, { validate: invalid }]) {
    assert.deepEqual(await pick(`${BASE}/`, opts), await pick(BASE, opts));
  }
  const r = await pick('engine', { validate: invalid });
  assert.deepEqual(r.wasmPaths, { mjs: 'engine/wasm-simd/ort-wasm-simd-threaded.mjs', wasm: 'engine/wasm-simd/ort-wasm-simd-threaded.wasm' });
});

test('a base that is not a non-empty string is refused', async () => {
  for (const base of [undefined, null, '', 42, new URL(BASE)]) {
    await assert.rejects(pick(base, { validate: invalid }), TypeError);
  }
});

test('the file names are the target\'s', async () => {
  const name = (path) => path.split('/').pop();
  const simd = (await pick(BASE, { validate: invalid })).wasmPaths;
  const relaxed = (await pick(BASE, { relaxed: true, validate: valid, architecture: x86 })).wasmPaths;
  for (const file of readdirSync(new URL('../targets/', import.meta.url))) {
    const { files, relaxedFiles } = loadTarget(file.replace(/\.json$/, '')).flavours.wasm;
    assert.deepEqual({ mjs: name(simd.mjs), wasm: name(simd.wasm) }, files);
    assert.deepEqual({ mjs: name(relaxed.mjs), wasm: name(relaxed.wasm) }, relaxedFiles);
  }
});

test('importing touches neither WebAssembly nor navigator', async () => {
  const touched = [];
  const trap = (name) => ({ get: () => touched.push(name), configurable: true });
  const saved = ['WebAssembly', 'navigator'].map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]);
  for (const [name] of saved) Object.defineProperty(globalThis, name, trap(name));
  try {
    const fresh = await import('../src/pick.mjs?fresh');
    assert.deepEqual(Object.keys(fresh), ['pick']);
  } finally {
    for (const [name, d] of saved) Object.defineProperty(globalThis, name, d);
  }
  assert.deepEqual(touched, []);
});
