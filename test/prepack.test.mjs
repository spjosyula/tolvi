import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkPackage } from '../tools/prepack.mjs';
import { targetVersions } from '../tools/target.mjs';

const sha = (text) => createHash('sha256').update(text).digest('hex');
const readJson = (path) => JSON.parse(readFileSync(new URL(`../${path}`, import.meta.url), 'utf8'));

function fixture() {
  const root = mkdtempSync(join(tmpdir(), 'prepack-'));
  const dir = join(root, 'dist', '9.9.9', 'wasm-simd');
  mkdirSync(dir, { recursive: true });
  mkdirSync(join(root, 'pins'));
  writeFileSync(join(dir, 'ort.mjs'), 'glue');
  writeFileSync(join(dir, 'ort.wasm'), 'engine');
  const files = ['dist/9.9.9/wasm-simd/ort.mjs', 'dist/9.9.9/wasm-simd/ort.wasm', 'LICENSE'];
  writeFileSync(join(root, 'package.json'), JSON.stringify({ files }));
  const engine = { 'wasm-simd': { 'ort.mjs': sha('glue'), 'ort.wasm': sha('engine') } };
  writeFileSync(join(root, 'pins', '9.9.9.json'), JSON.stringify({ engine }));
  return { root, dir };
}

test('engine files equal to their pins may be packed', () => {
  checkPackage(fixture().root);
});

test('a missing engine file is refused', () => {
  const { root, dir } = fixture();
  rmSync(join(dir, 'ort.wasm'));
  assert.throws(() => checkPackage(root), /ort\.wasm: missing/);
});

test('a changed byte is refused', () => {
  const { root, dir } = fixture();
  writeFileSync(join(dir, 'ort.wasm'), 'enginE');
  assert.throws(() => checkPackage(root), /ort\.wasm: expected [0-9a-f]{64}, got [0-9a-f]{64}/);
});

test('a listed file with no pin is refused', () => {
  const { root, dir } = fixture();
  writeFileSync(join(dir, 'extra.wasm'), 'extra');
  writeFileSync(join(root, 'package.json'), JSON.stringify({ files: ['dist/9.9.9/wasm-simd/extra.wasm'] }));
  assert.throws(() => checkPackage(root), /extra\.wasm: expected undefined/);
});

test('npm runs the script before it packs', () => {
  assert.equal(readJson('package.json').scripts.prepack, 'node tools/prepack.mjs');
});

test('the script run through a link exits 1 on a missing engine file', () => {
  const { root, dir } = fixture();
  rmSync(join(dir, 'ort.wasm'));
  cpSync(fileURLToPath(new URL('../tools', import.meta.url)), join(root, 'tools'), { recursive: true });
  symlinkSync(root, `${root}-link`, 'junction');
  const { status, stderr } = spawnSync(process.execPath, [join(`${root}-link`, 'tools', 'prepack.mjs')], { encoding: 'utf8' });
  assert.match(stderr, /ort\.wasm: missing/);
  assert.equal(status, 1);
});

test('the package lists every pinned engine file, the notices and nothing else', () => {
  const engine = targetVersions().flatMap((version) =>
    Object.entries(readJson(`pins/${version}.json`).engine).flatMap(([folder, files]) =>
      Object.keys(files).map((name) => `dist/${version}/${folder}/${name}`),
    ),
  );
  assert.deepEqual(readJson('package.json').files, [...engine, 'LICENSE', 'THIRD-PARTY-NOTICES.txt', 'README.md']);
});
