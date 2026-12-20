import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { checkPins, plan } from '../tools/build.mjs';

const version = readdirSync(new URL('../targets/', import.meta.url))[0].slice(0, -'.json'.length);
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
    target: version, stock: true, variants: ['simd', 'relaxed'], clean: false, check: false, tests: false, probe: false,
  });
  assert.deepEqual(plan([version, '--variant', 'relaxed', '--clean', '--check']).variants, ['relaxed']);
  assert.deepEqual(plan([version, '--probe']).variants, ['simd']);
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
