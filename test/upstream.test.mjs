import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { main, report, tryTag } from '../tools/upstream.mjs';

const SGEMM = 'onnxruntime/core/mlas/lib/sgemm.cpp';
const CONV = 'onnxruntime/core/mlas/lib/convolve.cpp';
const GONE = 'onnxruntime/core/mlas/lib/gone.cpp';

const npm = ({ latest, transformers = '9.0.0', ortWeb = latest }) => ({
  'onnxruntime-web': { version: latest, 'dist-tags': { latest, dev: '9.9.9-dev' } },
  '@huggingface/transformers': { version: transformers, dependencies: { 'onnxruntime-web': ortWeb } },
});

const network = (packages, mainOrtWeb = '9.9.9-dev') => ({
  npm: async (name) => packages[name],
  file: async (repo, ref, path) => {
    assert.deepEqual([repo, ref, path], ['huggingface/transformers.js', 'main', 'packages/transformers/package.json']);
    return JSON.stringify({ dependencies: { 'onnxruntime-web': mainOrtWeb } });
  },
});

test('nothing to do when npm latest equals the newest target', async () => {
  const r = await report(network(npm({ latest: '2.0.0', ortWeb: '1.0.0' }), '2.0.0'), { versions: ['2.0.0'] });
  assert.deepEqual(r, {
    newest: '2.0.0',
    ortWebLatest: '2.0.0',
    transformersLatest: { version: '9.0.0', ortWeb: '1.0.0' },
    transformersMainOrtWeb: '2.0.0',
    action: 'none',
  });
});

test('a newer npm latest asks for a new target', async () => {
  const r = await report(network(npm({ latest: '2.1.0' })), { versions: ['2.0.0'] });
  assert.equal(r.action, 'new-target');
});

test('a GitHub tag with no npm release asks for nothing', async () => {
  // transformers.js main and the dev dist-tag already point past the target; npm latest does not.
  const r = await report(network(npm({ latest: '2.0.0' }), '9.9.9-dev'), { versions: ['2.0.0'] });
  assert.equal(r.transformersMainOrtWeb, '9.9.9-dev');
  assert.equal(r.action, 'none');
});

test('versions compare as numbers, not as strings', async () => {
  const versions = ['2.0.9', '2.0.10'];
  assert.equal((await report(network(npm({ latest: '2.0.10' })), { versions })).newest, '2.0.10');
  assert.equal((await report(network(npm({ latest: '2.0.10' })), { versions })).action, 'none');
  assert.equal((await report(network(npm({ latest: '2.0.10' })), { versions: ['2.0.9'] })).action, 'new-target');
  assert.equal((await report(network(npm({ latest: '2.0.9' })), { versions: ['2.0.10'] })).action, 'none');
});

const PATCH = 'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO\n three\n';
const OTHER = 'diff --git a/b.txt b/b.txt\n--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-alpha\n+ALPHA\n';
const STALE = 'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,2 @@\n one\n-gamma\n+delta\n';

const write = (file, text) => {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, text);
};

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'upstream-'));
  const tree = join(dir, 'tree');
  write(join(tree, 'a.txt'), 'one\ntwo\nthree\n');
  write(join(tree, 'b.txt'), 'alpha\n');
  const git = (...args) => execFileSync('git', args, { cwd: tree, stdio: 'pipe' });
  git('init', '-q');
  git('config', 'core.autocrlf', 'false');
  git('add', '.');
  git('-c', 'user.name=test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'start');

  const setsRoot = join(dir, 'sets');
  const set = (name, patch, add = {}) => {
    write(join(setsRoot, name, 'next', 'files.json'), JSON.stringify({ patches: ['p.patch'], add, tests: [] }));
    write(join(setsRoot, name, 'next', 'p.patch'), patch);
  };
  set('gemm', PATCH, { 'k.h': 'include/kernels/k.h' });
  set('conv', OTHER);
  set('stale', STALE);
  for (const name of ['gemm', 'conv', 'stale']) write(join(setsRoot, name, 'next', 'k.h'), 'int k;\n');

  const sets = [
    { name: 'gemm', tier: 'exact', mirrors: [SGEMM], targets: ['next'] },
    { name: 'conv', tier: 'fast', mirrors: [CONV], targets: ['next'] },
    { name: 'stale', tier: 'exact', mirrors: [GONE], targets: ['next'] },
    { name: 'old', tier: 'exact', mirrors: [SGEMM], targets: ['elsewhere'] },
  ];
  const target = { version: 'next', ort: { tag: 'base-tag', commit: 'base' } };
  const asked = [];
  const fetchers = {
    blobs: async (repo, ref) => {
      assert.equal(repo, 'microsoft/onnxruntime');
      return ref === 'base' ? { [SGEMM]: 'a1a1', [CONV]: 'c1c1', [GONE]: 'd1d1' } : { [SGEMM]: 'b2b2', [CONV]: 'c1c1' };
    },
    withTree: async (tag, dirs, use) => {
      asked.push([tag, dirs]);
      return use(tree);
    },
  };
  return { sets, setsRoot, target, fetchers, asked };
}

test('a changed mirror is listed for the set that names it, and only that set', async () => {
  const { fetchers, sets, setsRoot, target, asked } = fixture();
  const results = await tryTag('new-tag', fetchers, { sets, setsRoot, target });
  assert.deepEqual(results.map((r) => [r.set, r.mirrorsChanged]), [['gemm', [SGEMM]], ['conv', []], ['stale', [GONE]]]);
  assert.deepEqual(asked, [['new-tag', ['include/kernels']]]);
});

test('a set that still applies but has a changed mirror is not called safe', async () => {
  const { fetchers, sets, setsRoot, target } = fixture();
  const [gemm, conv] = await tryTag('new-tag', fetchers, { sets, setsRoot, target });
  assert.deepEqual(gemm, { set: 'gemm', applies: true, mirrorsChanged: [SGEMM] });
  assert.deepEqual(conv, { set: 'conv', applies: true, mirrorsChanged: [] });
  const log = mock.method(console, 'log', () => {});
  try {
    await main(['--try', 'new-tag'], { fetchers, sets, setsRoot, target });
    assert.deepEqual(log.mock.calls.map((c) => c.arguments[0]).slice(0, 2), [
      `gemm: review: applies; mirrors changed: ${SGEMM}`,
      'conv: ok',
    ]);
  } finally {
    log.mock.restore();
  }
});

test('a set whose patch fails names the first failure, and a mirror missing at the tag counts as changed', async () => {
  const { fetchers, sets, setsRoot, target } = fixture();
  const stale = (await tryTag('new-tag', fetchers, { sets, setsRoot, target }))[2];
  assert.equal(stale.applies, false);
  assert.match(stale.firstFailure, /p\.patch.*a\.txt/);
  assert.deepEqual(stale.mirrorsChanged, [GONE]);
});

test('with no sets for the target nothing is fetched', async () => {
  const refuse = async () => assert.fail('fetched');
  const fetchers = { blobs: refuse, withTree: refuse };
  const target = { version: 'next', ort: { commit: 'base' } };
  assert.deepEqual(await tryTag('new-tag', fetchers, { sets: [], target }), []);
  const log = mock.method(console, 'log', () => {});
  try {
    await main(['--try', 'new-tag'], { fetchers, sets: [], target });
    assert.deepEqual(log.mock.calls.map((c) => c.arguments), [['no sets for next']]);
  } finally {
    log.mock.restore();
  }
});

test('a failing fetch prints one line and does not throw', async () => {
  const fetchers = { npm: async () => { throw new Error('HTTP 503: unavailable'); }, file: async () => '{}' };
  const error = mock.method(console, 'error', () => {});
  try {
    await main([], { fetchers });
    assert.deepEqual(error.mock.calls.map((c) => c.arguments), [['HTTP 503: unavailable']]);
  } finally {
    error.mock.restore();
  }
});

test('the command line answers a bad call with one usage line and exit code 0', () => {
  const tool = fileURLToPath(new URL('../tools/upstream.mjs', import.meta.url));
  for (const args of [['--try'], ['--try', '--x'], ['extra']]) {
    const { status, stdout, stderr } = spawnSync(process.execPath, [tool, ...args], { encoding: 'utf8' });
    assert.equal(status, 0);
    assert.equal(stdout, '');
    assert.equal(stderr, 'usage: node tools/upstream.mjs [--try <tag>]\n');
  }
});
