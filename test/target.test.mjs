import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { loadTarget, newest, targetVersions } from '../tools/target.mjs';
import { readFileSync } from 'node:fs';

const HASH = /^[0-9a-f]{64}$/;
const readme = readFileSync(new URL('../README.md', import.meta.url), 'utf8');

test('every target is complete', () => {
  for (const version of targetVersions()) {
    const t = loadTarget(version);
    assert.equal(t.version, version);
    assert.equal(t.ort.tag, `v${version}`);
    assert.match(t.ort.commit, /^[0-9a-f]{40}$/);
    assert.match(t.emsdk, /^\d+\.\d+\.\d+$/);
    assert.equal(t.npm['onnxruntime-web'], version);
    assert.match(t.build.image, /@sha256:[0-9a-f]{64}$/);
    assert.match(t.build.snapshot, /^\d{8}T\d{6}Z$/);
    for (const k of ['node', 'cmake', 'ninja', 'packaging']) assert.match(t.build[`${k}_sha256`], HASH, `${version} ${k}`);
    assert.match(t.build.apt_sha256, HASH, version);
    assert.ok(Object.keys(t.emsdkDownloads).length);
    for (const { url, sha256 } of Object.values(t.emsdkDownloads)) {
      assert.match(url, /^https:\/\//);
      assert.match(sha256, HASH);
    }
    assert.equal(t.flavours.wasm.built, true);
    assert.match(t.flavours.wasm.files.mjs, /\.mjs$/);
    assert.match(t.flavours.wasm.files.wasm, /\.wasm$/);
  }
});

test('an unknown target names the ones that exist', () => {
  assert.throws(() => loadTarget('9.9.9'), /9\.9\.9.*1\.31\.1/s);
});

test('the README names the newest target and no other version', () => {
  const versions = readme.match(/\b\d+\.\d+\.\d+\b/g) ?? [];
  assert.ok(versions.length);
  for (const v of versions) assert.equal(v, newest(targetVersions()));
});

test('the code in the README sets both paths and warns about every version but its target', () => {
  const code = readme.match(/```js\n(.*?)```/s)[1].replace(/^import .*\n/, '');
  const warnings = (web) => {
    const onnx = { versions: { web }, wasm: {} };
    const warn = mock.fn();
    new Function('env', 'console', code)({ backends: { onnx } }, { warn });
    assert.deepEqual(Object.keys(onnx.wasm.wasmPaths), ['mjs', 'wasm']);
    return warn.mock.calls.map((c) => c.arguments.join(' '));
  };
  const target = newest(targetVersions());
  assert.deepEqual(warnings(target), []);
  for (const web of ['1.31.0-dev.20260914-8d85527a0', `${target}-dev`, `${target}0`, '99.0.0', undefined, 'garbage']) {
    const [text, ...more] = warnings(web);
    assert.ok(text?.includes(target) && text.includes(String(web)), `${web}: ${text}`);
    assert.deepEqual(more, []);
  }
});

test('the WebGPU code in the README sets the same paths, and only without an adapter', async () => {
  const [usage, webgpu] = [...readme.matchAll(/```js\n(.*?)```/gs)].map((m) => m[1].replace(/^import .*\n/, ''));
  const AsyncFunction = (async () => {}).constructor;
  const run = async (code, navigator) => {
    const onnx = { versions: { web: newest(targetVersions()) }, wasm: {} };
    const device = await new AsyncFunction('env', 'navigator', code)({ backends: { onnx } }, navigator);
    return { device, wasm: onnx.wasm };
  };
  const { wasm } = await run(usage);
  assert.deepEqual(Object.keys(wasm.wasmPaths), ['mjs', 'wasm']);
  const setup = (navigator) => run(`${webgpu}return device;`, navigator);
  assert.deepEqual(await setup({ gpu: { requestAdapter: async () => ({}) } }), { device: 'webgpu', wasm: {} });
  assert.deepEqual(await setup({ gpu: { requestAdapter: async () => null } }), { device: 'wasm', wasm });
  assert.deepEqual(await setup({}), { device: 'wasm', wasm });
  assert.deepEqual(await setup({ gpu: { requestAdapter: () => Promise.reject(new Error('no')) } }), { device: 'wasm', wasm });
});
