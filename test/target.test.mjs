import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadTarget } from '../tools/target.mjs';
import { readdirSync, readFileSync } from 'node:fs';

test('1.31.1 target is complete', () => {
  const t = loadTarget('1.31.1');
  assert.equal(t.ort.tag, 'v1.31.1');
  assert.equal(t.ort.commit, '6af1a932e2286d5c58166085d24c68783033edee');
  assert.equal(t.emsdk, '4.0.23');
  assert.equal(t.npm['onnxruntime-web'], '1.31.1');
  assert.match(t.build.snapshot, /^\d{8}T\d{6}Z$/);
  for (const k of ['node', 'cmake', 'ninja', 'packaging']) assert.match(t.build[`${k}_sha256`], /^[0-9a-f]{64}$/);
  assert.ok(Object.keys(t.emsdkDownloads).length);
  for (const h of Object.values(t.emsdkDownloads)) assert.match(h, /^[0-9a-f]{64}$/);
  assert.equal(t.flavours.wasm.built, true);
  assert.deepEqual(t.flavours.wasm.files, { mjs: 'ort-wasm-simd-threaded.mjs', wasm: 'ort-wasm-simd-threaded.wasm' });
  assert.deepEqual(t.flavours.wasm.relaxedFiles, { mjs: 'ort-wasm-relaxedsimd-threaded.mjs', wasm: 'ort-wasm-relaxedsimd-threaded.wasm' });
});

test('an unknown target names the ones that exist', () => {
  assert.throws(() => loadTarget('9.9.9'), /9\.9\.9.*1\.31\.1/s);
});

test('the README names the newest target', () => {
  const newest = readdirSync(new URL('../targets/', import.meta.url)).map((f) => f.replace('.json', '')).sort().at(-1);
  assert.ok(readFileSync(new URL('../README.md', import.meta.url), 'utf8').includes(`ONNX Runtime Web ${newest},`));
});
