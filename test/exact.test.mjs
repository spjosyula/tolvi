import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { bind, checkManifest, compare, setModels } from '../tools/exact.mjs';

const version = readdirSync(new URL('../targets/', import.meta.url))[0].slice(0, -'.json'.length);
const sha = (text) => createHash('sha256').update(text).digest('hex');
const floats = (...bits) => new Uint8Array(Uint32Array.from(bits).buffer);

test('the same bytes are equal', () => {
  assert.equal(compare(floats(0x3f800000, 0x7fc00000), floats(0x3f800000, 0x7fc00000)), 'equal');
});

test('NaNs at the same positions with another payload or sign are a NaN payload', () => {
  assert.equal(compare(floats(0x3f800000, 0x7fc00000), floats(0x3f800000, 0x7fc00123)), 'NaN payload');
  assert.equal(compare(floats(0x7fc00000, 0x40000000), floats(0xffc00000, 0x40000000)), 'NaN payload');
  assert.equal(compare(floats(0x7f800001), floats(0x7fc00000)), 'NaN payload');
});

test('anything else differs', () => {
  assert.equal(compare(floats(0x3f800000), floats(0x3f800001)), 'differs');
  assert.equal(compare(floats(0x00000000), floats(0x80000000)), 'differs');
  assert.equal(compare(floats(0x7fc00000), floats(0x7f800000)), 'differs');
  assert.equal(compare(floats(0x7f800000), floats(0xff800000)), 'differs');
  assert.equal(compare(floats(0x7fc00000, 0x3f800000), floats(0x7fc00123, 0x3f800001)), 'differs');
  assert.equal(compare(floats(0x3f800000), floats(0x3f800000, 0x3f800000)), 'differs');
});

function pinned() {
  const dist = mkdtempSync(join(tmpdir(), 'exact-'));
  const pins = {};
  for (const [kind, dir] of [['stock', join(dist, 'stock')], ['engine', dist]]) {
    pins[kind] = {};
    for (const folder of ['wasm-simd', 'wasm-relaxed']) {
      mkdirSync(join(dir, folder), { recursive: true });
      writeFileSync(join(dir, folder, 'e.wasm'), `${kind} ${folder}`);
      pins[kind][folder] = { 'e.wasm': sha(`${kind} ${folder}`) };
    }
  }
  return { dist, pins };
}

test('both sides at their pins are bound', () => {
  const { dist, pins } = pinned();
  bind(dist, pins);
});

test('a side that is not its pinned bytes is refused, naming the side and the file', () => {
  const { dist, pins } = pinned();
  writeFileSync(join(dist, 'wasm-relaxed', 'e.wasm'), 'other');
  assert.throws(() => bind(dist, pins), /^Error: engine wasm-relaxed\/e\.wasm: expected [0-9a-f]{64}, got [0-9a-f]{64}$/);
  assert.throws(() => bind(dist, { ...pins, engine: pins.stock }), /engine wasm-simd\/e\.wasm/);
});

test('a side without pins is refused', () => {
  const { dist, pins } = pinned();
  assert.throws(() => bind(dist, { engine: pins.engine }), /stock wasm-simd: not pinned/);
  assert.throws(() => bind(dist, { ...pins, stock: { 'wasm-simd': pins.stock['wasm-simd'] } }), /stock wasm-relaxed: not pinned/);
});

function generated() {
  const dir = mkdtempSync(join(tmpdir(), 'models-'));
  writeFileSync(join(dir, 'a.onnx'), 'model');
  writeFileSync(join(dir, 'a.A.bin'), 'input');
  return { dir, manifest: `${sha('input')}  a.A.bin\n${sha('model')}  a.onnx\n` };
}

test('models equal to their manifest pass', () => {
  const { dir, manifest } = generated();
  checkManifest(dir, manifest);
});

test('a changed, missing or unlisted model fails the manifest, naming the file', () => {
  const changed = generated();
  writeFileSync(join(changed.dir, 'a.onnx'), 'modeL');
  assert.throws(() => checkManifest(changed.dir, changed.manifest), /^Error: a\.onnx: expected [0-9a-f]{64}, got [0-9a-f]{64}$/);
  const missing = generated();
  rmSync(join(missing.dir, 'a.A.bin'));
  assert.throws(() => checkManifest(missing.dir, missing.manifest), /^Error: a\.A\.bin: missing$/);
  const extra = generated();
  writeFileSync(join(extra.dir, 'b.onnx'), 'model');
  assert.throws(() => checkManifest(extra.dir, extra.manifest), /^Error: b\.onnx: not in the manifest$/);
});

test('the models of every exact set with a folder for the target, and no others', () => {
  const dir = mkdtempSync(join(tmpdir(), 'sets-'));
  const folder = (name, target, files) => {
    mkdirSync(join(dir, name, target), { recursive: true });
    writeFileSync(join(dir, name, target, 'files.json'), JSON.stringify(files));
  };
  const models = { generator: 'models.mjs', manifest: 'models.sha256' };
  folder('a', version, { patches: [], add: {}, models });
  folder('b', version, { patches: [], add: {} });
  folder('c', version, { patches: [], add: {}, models });
  folder('d', '0.0.0', { patches: [], add: {}, models });
  const sets = [
    { name: 'a', tier: 'exact', targets: [version] },
    { name: 'b', tier: 'exact', targets: [version] },
    { name: 'c', tier: 'fast', targets: [version] },
    { name: 'd', tier: 'exact', targets: ['0.0.0'] },
  ];
  assert.deepEqual(setModels(version, sets, dir), [
    { name: 'a', generator: `a/${version}/models.mjs`, manifest: `a/${version}/models.sha256` },
  ]);
});

test('every generator and manifest a set lists is in its folder', () => {
  for (const { generator, manifest } of setModels(version)) {
    for (const file of [generator, manifest]) assert.ok(existsSync(new URL(`../sets/${file}`, import.meta.url)), file);
  }
});
