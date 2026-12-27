import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { differences, faults, setup } from '../tools/browser.mjs';
import { newest, targetVersions } from '../tools/target.mjs';

const versions = { 'onnxruntime-web': '9.9.9' };
const files = {
  '/lib/ort.mjs': { file: 'ort.mjs', pin: 'dd' },
  '/engine/ort-wasm.mjs': { file: 'a', pin: 'aa' },
  '/engine/ort-wasm.wasm': { file: 'b', pin: 'bb' },
  '/models/m.onnx': { file: 'c', pin: 'cc' },
};
const served = Object.entries(files).map(([path, { pin }]) => ({ path, sha256: pin }));
const good = { versions, isolated: true, threads: 4, workers: 3, served, asked: [], tokens: Array(32).fill(7), runs: 32, prompt: [1], outputs: 'ff' };
const check = (change, threads = 4) => faults({ ...good, ...change }, { threads, versions, files });

test('a page that did everything right has no faults', () => {
  assert.deepEqual(check({}), []);
  assert.deepEqual(check({ isolated: false, threads: 1, workers: 0 }, 1), []);
});

test('a served file with no pin is a fault', () => {
  const unpinned = { ...files, '/lib/ort.mjs': { file: 'ort.mjs' } };
  assert.equal(faults(good, { threads: 4, versions, files: unpinned }).length, 1);
});

test('each thing a page must do is a fault when it did not', () => {
  const wrong = {
    error: 'it broke',
    versions: { 'onnxruntime-web': '9.9.8' },
    isolated: false,
    threads: 1,
    workers: 0,
    asked: ['https://cdn.example/ort-wasm.wasm'],
    tokens: [7],
    runs: 0,
  };
  for (const [key, value] of Object.entries(wrong)) assert.equal(check({ [key]: value }).length, 1, key);
  assert.equal(check({ served: served.slice(0, -1) }).length, 1, 'a file never loaded');
  assert.equal(check({ served: [...served, { path: '/lib/ort.mjs', sha256: 'ee' }] }).length, 1, 'another library file');
  assert.equal(check({ served: [...served, { path: '/models/m.onnx', sha256: 'dd' }] }).length, 1, 'other bytes once');
  assert.equal(check({ served: [...served, { path: '/engine/ort-wasm.jsep.wasm' }] }).length, 1, 'another engine file');
});

test('two pages are equal only when both have results and all of them agree', () => {
  assert.deepEqual(differences(good, { ...good }), []);
  assert.deepEqual(differences(good, { ...good, outputs: 'fe' }), ['outputs']);
  assert.deepEqual(differences(good, { ...good, tokens: [8] }), ['tokens']);
  assert.deepEqual(differences({ error: 'x' }, { error: 'x' }), ['no result']);
});

test('the README code loads the pinned files from /engine/, and from /stock/ for the other side', () => {
  const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
  for (const file of Object.keys(JSON.parse(read(`pins/${newest(targetVersions())}.json`)).npm.dist)) {
    assert.ok(setup('engine').includes(`'/engine/${file}'`));
    assert.ok(setup('stock').includes(`'/stock/${file}'`));
  }
  assert.ok(!setup('stock').includes('/engine/'));
});
