import { test } from 'node:test';
import assert from 'node:assert/strict';
import { loadTarget, newest, targetVersions } from '../tools/target.mjs';
import { readFileSync } from 'node:fs';

const HASH = /^[0-9a-f]{64}$/;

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
    for (const files of [t.flavours.wasm.files, t.flavours.wasm.relaxedFiles]) {
      assert.match(files.mjs, /\.mjs$/);
      assert.match(files.wasm, /\.wasm$/);
    }
  }
});

test('an unknown target names the ones that exist', () => {
  assert.throws(() => loadTarget('9.9.9'), /9\.9\.9.*1\.31\.1/s);
});

test('the README names the newest target and no other version', () => {
  const versions = readFileSync(new URL('../README.md', import.meta.url), 'utf8').match(/\b\d+\.\d+\.\d+\b/g) ?? [];
  assert.ok(versions.length);
  for (const v of versions) assert.equal(v, newest(targetVersions()));
});
