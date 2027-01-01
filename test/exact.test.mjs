import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { bind, checkManifest, compare, runCase, setModels, verdict } from '../tools/exact.mjs';
import { newest, targetVersions } from '../tools/target.mjs';

const version = newest(targetVersions());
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
    mkdirSync(join(dir, 'wasm-simd'), { recursive: true });
    writeFileSync(join(dir, 'wasm-simd', 'e.wasm'), kind);
    pins[kind] = { 'wasm-simd': { 'e.wasm': sha(kind) } };
  }
  return { dist, pins };
}

test('both sides at their pins are bound', () => {
  const { dist, pins } = pinned();
  bind(dist, pins);
});

test('a side that is not its pinned bytes is refused, naming the side and the file', () => {
  const { dist, pins } = pinned();
  writeFileSync(join(dist, 'wasm-simd', 'e.wasm'), 'other');
  assert.throws(() => bind(dist, pins), /^Error: engine wasm-simd\/e\.wasm: expected [0-9a-f]{64}, got [0-9a-f]{64}$/);
  assert.throws(() => bind(dist, { ...pins, engine: pins.stock }), /engine wasm-simd\/e\.wasm/);
});

test('a side without pins is refused', () => {
  const { dist, pins } = pinned();
  assert.throws(() => bind(dist, { engine: pins.engine }), /stock wasm-simd: not pinned/);
  assert.throws(() => bind(dist, { ...pins, stock: {} }), /stock wasm-simd: not pinned/);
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

const at = '1 threads, level all';
const output = (...bits) => ({ dims: [bits.length], bytes: floats(...bits) });
const one = [output(0x3f800000)];
const other = [output(0x3f800001)];
const failed = (error) => ({ error });
const judge = (v, stock, engine, ...probes) =>
  verdict(v, [{ at, stock, engine }], probes.map((result) => ({ at, result })));

test('a vector passes when every output of every run is equal, or equal but for a NaN payload', () => {
  const nan = [[output(1), output(0x7fc00000)], [output(1), output(0xffc00000)]];
  assert.deepEqual(judge({}, one, one), { ok: true, text: 'equal', payload: false });
  assert.deepEqual(judge({}, ...nan), { ok: true, text: 'NaN payload', payload: true });
  assert.deepEqual(judge({}, [...one, ...one], [...one, ...other]), { ok: false, text: `differs at ${at}`, payload: false });
  assert.deepEqual(judge({}, one, [...one, ...one]), { ok: false, text: `differs at ${at}`, payload: false });
});

test('one bad level or thread count fails the vector and is named', () => {
  const results = [{ at, stock: one, engine: one }, { at: '4 threads, level basic', stock: one, engine: other }];
  assert.deepEqual(verdict({}, results), { ok: false, text: 'differs at 4 threads, level basic', payload: false });
});

test('a vector with no results fails', () => {
  for (const v of [{}, { control: true }, { fails: 'x' }]) assert.deepEqual(verdict(v, []), { ok: false, text: 'no results', payload: false });
});

test('the same bytes with other dims fail, and do not make a control differ', () => {
  const empty = (...dims) => [{ dims, bytes: floats() }];
  assert.deepEqual(judge({}, empty(0, 17), empty(0, 20)), { ok: false, text: `dims differ at ${at}`, payload: false });
  assert.equal(judge({}, empty(0, 17), empty(0, 17)).ok, true);
  assert.equal(judge({ control: true }, empty(0, 17), empty(0, 20)).ok, false);
});

test('a control passes only when it differs', () => {
  assert.equal(judge({ control: true }, one, other).ok, true);
  assert.equal(judge({ control: true }, one, one).ok, false);
  assert.equal(judge({ control: true }, one, failed('x')).ok, false);
});

test('an error fails a vector that does not expect one, on either side or on both', () => {
  assert.deepEqual(judge({}, failed('x\ny'), one), { ok: false, text: `stock fails: x at ${at}`, payload: false });
  assert.deepEqual(judge({}, one, failed('y')), { ok: false, text: `engine fails: y at ${at}`, payload: false });
  assert.equal(judge({}, failed('x'), failed('x')).ok, false);
});

test('a vector that expects failure passes only when both sides fail with its text, and shows both errors', () => {
  const v = { fails: 'x' };
  assert.deepEqual(judge(v, failed('1 x'), failed('2 x')), { ok: true, text: 'both fail: 1 x | 2 x', payload: false });
  for (const sides of [[failed('x'), one], [one, failed('x')], [one, one]]) assert.equal(judge(v, ...sides).ok, false);
  for (const sides of [[failed('x'), failed('y')], [failed('y'), failed('x')]]) assert.equal(judge(v, ...sides).ok, false);
  const text = `both fail: y | y at ${at} (both must fail with "x")`;
  assert.deepEqual(judge(v, failed('y'), failed('y')), { ok: false, text, payload: false });
  const results = [{ at, stock: failed('x'), engine: failed('x') }, { at, stock: one, engine: one }];
  assert.equal(verdict(v, results).ok, false);
});

test('a vector may expect another text from each side, and each side must give its own', () => {
  const v = { fails: { stock: 'x', engine: 'y' } };
  assert.deepEqual(judge(v, failed('1 x'), failed('2 y')), { ok: true, text: 'both fail: 1 x | 2 y', payload: false });
  for (const sides of [[failed('y'), failed('x')], [failed('x'), failed('x')], [failed('y'), failed('y')]]) assert.equal(judge(v, ...sides).ok, false);
  for (const sides of [[failed('x'), one], [one, failed('y')], [one, one]]) assert.equal(judge(v, ...sides).ok, false);
  const text = `both fail: x | x at ${at} (stock must fail with "x", the engine with "y")`;
  assert.deepEqual(judge(v, failed('x'), failed('x')), { ok: false, text, payload: false });
  assert.equal(judge({ fails: { stock: 'x' } }, failed('x'), failed('x')).ok, false);
  const probed = { ...v, probe: 'stock' };
  assert.equal(judge(probed, failed('x'), failed('y'), failed('y')).ok, true);
  assert.equal(judge(probed, failed('x'), failed('y'), failed('x')).ok, false);
});

test('the probe must take the expected path everywhere it ran', () => {
  const q4 = failed('status 1: q4 fast path');
  const u8 = failed('status 1: LmHeadU8 fast path');
  const ok = (v, ...probes) => judge(v, one, one, ...probes).ok;
  assert.equal(ok({ probe: 'fast' }, q4, q4), true);
  assert.equal(ok({ probe: 'fast' }, q4, one), false);
  assert.equal(ok({ probe: 'fast' }, u8), false);
  assert.equal(ok({ probe: 'LmHeadU8' }, u8), true);
  assert.equal(ok({ probe: 'LmHeadU8' }, one), false);
  assert.equal(ok({ probe: 'stock' }, one), true);
  assert.equal(ok({ probe: 'stock' }, u8), false);
  assert.equal(ok({ probe: 'stock' }, failed('another error')), false);
  assert.match(judge({ probe: 'fast' }, one, one, one).text, /probe stock \(expected fast\) at 1 threads, level all$/);
  const both = [failed('x'), failed('x')];
  assert.equal(judge({ fails: 'x', probe: 'stock' }, ...both, failed('x')).ok, true);
  assert.equal(judge({ fails: 'x', probe: 'stock' }, ...both, failed('y')).ok, false);
  assert.equal(judge({ fails: 'x', probe: 'stock' }, ...both, u8).ok, false);
});

// A stand-in for onnxruntime-web that logs its calls. A run's output is its input A; a run without A fails.
function fakeOrt(type = 'float32') {
  const log = [];
  let made = 0;
  class Tensor {
    constructor(type, data, dims) {
      Object.assign(this, { type, data, dims });
    }
  }
  const create = async (bytes, options) => {
    const id = ++made;
    log.push([`create ${id}`, options]);
    return {
      outputNames: ['Y'],
      run: async ({ A }) => {
        log.push(`run ${id}`);
        if (!A) throw new Error('no A');
        return { Y: new Tensor(type, A.data, A.dims) };
      },
      release: async () => log.push(`release ${id}`),
    };
  };
  return { log, Tensor, InferenceSession: { create } };
}
const feed = (...values) => ({ A: ['float32', Float32Array.from(values), [values.length, 1]] });
const outputOf = (...values) => ({ dims: [values.length, 1], bytes: new Uint8Array(Float32Array.from(values).buffer) });

test('a case runs every feed in one session, with its options and the level', async () => {
  const ort = fakeOrt();
  const options = { enableMemPattern: true, extra: { session: { disable_quant_qdq: '1' } } };
  const externalData = [{ path: 'B.data', data: Uint8Array.of(1) }];
  const outputs = await runCase(ort, { bytes: null, runs: [feed(1), feed(2, 3), feed(4)], options, externalData }, 'basic');
  assert.deepEqual(outputs, [outputOf(1), outputOf(2, 3), outputOf(4)]);
  const created = { executionProviders: ['wasm'], graphOptimizationLevel: 'basic', externalData, ...options };
  assert.deepEqual(ort.log, [['create 1', created], 'run 1', 'run 1', 'run 1', 'release 1']);
});

test('a case with two sessions creates both, then runs and releases one before the other', async () => {
  const ort = fakeOrt();
  const outputs = await runCase(ort, { bytes: null, runs: [feed(1)], sessions: 2 }, 'all');
  assert.deepEqual(outputs, [outputOf(1), outputOf(1)]);
  assert.deepEqual(ort.log.map((x) => (Array.isArray(x) ? x[0] : x)), ['create 1', 'create 2', 'run 1', 'release 1', 'run 2', 'release 2']);
});

test('a failing run releases every session, and an output that is not float32 is refused', async () => {
  const ort = fakeOrt();
  await assert.rejects(runCase(ort, { bytes: null, runs: [{}], sessions: 2 }, 'all'), /no A/);
  assert.deepEqual(ort.log.slice(2), ['run 1', 'release 1', 'release 2']);
  await assert.rejects(runCase(fakeOrt('int32'), { bytes: null, runs: [feed(1)] }, 'all'), /Y is int32, not float32/);
});
