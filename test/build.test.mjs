import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { checkPins, plan, setTests } from '../tools/build.mjs';
import { newest, targetVersions } from '../tools/target.mjs';

const version = newest(targetVersions());
const sha = (text) => createHash('sha256').update(text).digest('hex');

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'build-'));
  mkdirSync(join(dir, 'wasm-simd'));
  writeFileSync(join(dir, 'wasm-simd', 'ort-wasm-simd-threaded.mjs'), 'glue');
  writeFileSync(join(dir, 'wasm-simd', 'ort-wasm-simd-threaded.wasm'), 'engine');
  const pins = { 'wasm-simd': { 'ort-wasm-simd-threaded.mjs': sha('glue'), 'ort-wasm-simd-threaded.wasm': sha('engine') } };
  return { dir, pins };
}

test('files that match their pins pass the check', () => {
  const { dir, pins } = fixture();
  checkPins(dir, pins);
});

test('a wrong byte fails the check and names the file', () => {
  const { dir, pins } = fixture();
  writeFileSync(join(dir, 'wasm-simd', 'ort-wasm-simd-threaded.wasm'), 'enginE');
  assert.throws(() => checkPins(dir, pins), /ort-wasm-simd-threaded\.wasm.*expected [0-9a-f]{64}.*got [0-9a-f]{64}/s);
});

test('a missing file fails the check', () => {
  const { dir, pins } = fixture();
  rmSync(join(dir, 'wasm-simd', 'ort-wasm-simd-threaded.mjs'));
  assert.throws(() => checkPins(dir, pins), /ort-wasm-simd-threaded\.mjs.*missing/);
});

test('a folder with no pins fails the check', () => {
  const { dir, pins } = fixture();
  assert.throws(() => checkPins(dir, { ...pins, 'wasm-relaxed': undefined }), /wasm-relaxed.*not pinned/);
});

test('the flags are read', () => {
  assert.deepEqual(plan([version, '--stock']), {
    target: version, stock: true, variants: ['simd', 'relaxed'], clean: false, check: false, pin: false, tests: false, probe: false,
  });
  assert.deepEqual(plan([version, '--variant', 'relaxed', '--clean', '--check']).variants, ['relaxed']);
  assert.deepEqual(plan([version, '--probe']).variants, ['simd']);
  assert.equal(plan([version, '--tests', '--pin']).pin, true);
});

test('an unknown target is refused before Docker starts', () => {
  assert.throws(() => plan(['9.9.9', '--stock']), /No target 9\.9\.9/);
});

test('a bad call is refused with the usage line', () => {
  for (const args of [[], ['--stock'], [version, '--variant'], [version, '--variant', 'fast'], [version, '--quick']]) {
    assert.throws(() => plan(args), /^Error: usage: node tools\/build\.mjs/);
  }
});

test('--probe with --stock is refused', () => {
  assert.throws(() => plan([version, '--probe', '--stock']), /--probe.*--stock/);
});

test('--pin with --check or --probe is refused', () => {
  assert.throws(() => plan([version, '--pin', '--check']), /--pin.*--check/);
  assert.throws(() => plan([version, '--probe', '--pin']), /--probe.*--pin/);
});

test('--tests with --stock is refused', () => {
  assert.throws(() => plan([version, '--tests', '--stock']), /--tests.*--stock/);
});

test('--tests runs the tests of every exact set with a folder for the target, and no others', () => {
  const dir = mkdtempSync(join(tmpdir(), 'sets-'));
  const folder = (name, target, files) => {
    mkdirSync(join(dir, name, target), { recursive: true });
    writeFileSync(join(dir, name, target, 'files.json'), JSON.stringify(files));
  };
  folder('a', version, { patches: [], add: {}, tests: ['a_test.cc', 'b_test.cc'] });
  folder('b', version, { patches: [], add: {} });
  folder('c', version, { patches: [], add: {}, tests: ['c_test.cc'] });
  folder('d', '0.0.0', { patches: [], add: {}, tests: ['d_test.cc'] });
  const sets = [
    { name: 'a', tier: 'exact', targets: [version] },
    { name: 'b', tier: 'exact', targets: [version] },
    { name: 'c', tier: 'fast', targets: [version] },
    { name: 'd', tier: 'exact', targets: ['0.0.0'] },
  ];
  assert.deepEqual(setTests(version, sets, dir), [`a/${version}/a_test.cc`, `a/${version}/b_test.cc`]);
});

test('every test a set lists is in its folder', () => {
  for (const t of setTests(version)) assert.ok(existsSync(new URL(`../sets/${t}`, import.meta.url)), t);
});
