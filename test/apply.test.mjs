import { mock, test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { applySets, main } from '../tools/apply.mjs';
import { newest, targetVersions } from '../tools/target.mjs';

const target = { version: 'next' };

const PATCHES = {
  'two.patch': 'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO\n three\n',
  'digit.patch': 'diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,3 @@\n one\n-TWO\n+2\n three\n',
  'new.patch': 'diff --git a/new.txt b/new.txt\nnew file mode 100644\n--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+hello\n',
  'stale.patch': 'diff --git a/b.txt b/b.txt\n--- a/b.txt\n+++ b/b.txt\n@@ -1,2 +1,2 @@\n alpha\n-gamma\n+delta\n',
};

const write = (file, text) => {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, text);
};

const repo = (cwd, files) => {
  const git = (...args) => execFileSync('git', args, { cwd, encoding: 'utf8', stdio: 'pipe' });
  for (const [file, text] of Object.entries(files)) write(join(cwd, file), text);
  git('init', '-q');
  git('config', 'core.autocrlf', 'false');
  git('add', '.');
  git('-c', 'user.name=test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'start');
  return git;
};

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'apply-'));
  const tree = join(dir, 'tree');
  const git = repo(tree, { 'a.txt': 'one\ntwo\nthree\n', 'b.txt': 'alpha\nbeta\n' });

  const setsRoot = join(dir, 'sets');
  const set = (name, folder, patches, add = {}) => {
    const files = Object.fromEntries(Object.entries(add).map(([file, [dest]]) => [file, dest]));
    write(join(setsRoot, name, folder, 'files.json'), JSON.stringify({ patches, add: files, tests: [] }));
    for (const patch of patches) write(join(setsRoot, name, folder, patch), PATCHES[patch]);
    for (const [file, [, text]] of Object.entries(add)) write(join(setsRoot, name, folder, file), text);
  };
  set('first', 'next', ['two.patch', 'digit.patch', 'new.patch'], { 'extra.h': ['include/extra/extra.h', 'int x;\n'] });
  set('stale', 'next', ['stale.patch']);
  set('other', 'elsewhere', ['two.patch']);
  set('clash', 'next', [], { 'extra.h': ['b.txt', 'int x;\n'] });

  const status = () => git('status', '--porcelain', '--untracked-files=all');
  const read = (file) => readFileSync(join(tree, file), 'utf8');
  return { dir, tree, git, setsRoot, status, read };
}

test('a dry run reports a clean set and changes nothing', () => {
  const { tree, setsRoot, status, read } = fixture();
  assert.deepEqual(applySets(tree, target, ['first'], { dryRun: true, setsRoot }), [{ set: 'first', ok: true }]);
  assert.equal(status(), '');
  assert.equal(read('a.txt'), 'one\ntwo\nthree\n');
  assert.ok(!existsSync(join(tree, 'include')));
});

test('a set that does not apply names the set and the first failing hunk', () => {
  const { tree, setsRoot, status } = fixture();
  const [first, stale] = applySets(tree, target, ['first', 'stale'], { dryRun: true, setsRoot });
  assert.deepEqual(first, { set: 'first', ok: true });
  assert.equal(stale.ok, false);
  assert.match(stale.firstFailure, /stale\.patch.*b\.txt:1/);
  assert.throws(() => applySets(tree, target, ['stale'], { dryRun: false, setsRoot }), /stale.*b\.txt:1/);
  assert.equal(status(), '');
});

test('a failed apply leaves the tree as it was', () => {
  const { tree, setsRoot, status, read } = fixture();
  assert.throws(() => applySets(tree, target, ['first', 'stale'], { dryRun: false, setsRoot }), /stale/);
  assert.equal(status(), '');
  assert.equal(read('a.txt'), 'one\ntwo\nthree\n');
  assert.ok(!existsSync(join(tree, 'include')));
  assert.ok(!existsSync(join(tree, 'new.txt')));
});

test('added files land at the paths files.json gives', () => {
  const { tree, setsRoot, read } = fixture();
  assert.deepEqual(applySets(tree, target, ['first'], { dryRun: false, setsRoot }), [{ set: 'first', ok: true }]);
  assert.equal(read('include/extra/extra.h'), 'int x;\n');
  assert.equal(read('a.txt'), 'one\n2\nthree\n');
  assert.equal(read('new.txt'), 'hello\n');
});

test('a set with no folder for the target is refused by name', () => {
  const { tree, setsRoot, status } = fixture();
  assert.throws(() => applySets(tree, target, ['first', 'other'], { dryRun: false, setsRoot }), /other.*next/);
  assert.equal(status(), '');
});

test('a tree with changes is refused, naming the files', () => {
  const { tree, setsRoot, status } = fixture();
  write(join(tree, 'b.txt'), 'changed\n');
  assert.throws(() => applySets(tree, target, ['first'], { dryRun: true, setsRoot }), /b\.txt/);
  assert.equal(status(), ' M b.txt\n');
});

test('an added file whose destination exists is refused', () => {
  const { tree, setsRoot, status } = fixture();
  assert.throws(() => applySets(tree, target, ['clash'], { dryRun: false, setsRoot }), /clash.*b\.txt/);
  assert.equal(status(), '');
});

test('changes inside a submodule neither block a run nor are touched by a restore', () => {
  const { dir, tree, git, setsRoot } = fixture();
  repo(join(dir, 'dep'), { 'dep.txt': 'dep\n' });
  git('-c', 'protocol.file.allow=always', 'submodule', 'add', '-q', join(dir, 'dep'), 'sub');
  git('-c', 'user.name=test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'sub');
  write(join(tree, 'sub', 'installed.txt'), 'kept\n');
  assert.deepEqual(applySets(tree, target, ['first'], { dryRun: true, setsRoot }), [{ set: 'first', ok: true }]);
  assert.throws(() => applySets(tree, target, ['first', 'stale'], { dryRun: false, setsRoot }), /stale/);
  assert.equal(readFileSync(join(tree, 'sub', 'installed.txt'), 'utf8'), 'kept\n');
  assert.equal(git('status', '--porcelain', '--ignore-submodules=all'), '');
  assert.deepEqual(applySets(tree, target, ['first'], { dryRun: false, setsRoot }), [{ set: 'first', ok: true }]);
});

const cli = (...args) => spawnSync(process.execPath, [fileURLToPath(new URL('../tools/apply.mjs', import.meta.url)), ...args], { encoding: 'utf8' });

test('the command line answers a bad call with one usage line', () => {
  for (const args of [[], ['tree', 'next', '--sets']]) {
    const { status, stderr } = cli(...args);
    assert.equal(status, 1);
    assert.equal(stderr, 'usage: node tools/apply.mjs <tree> <target> [--sets a,b] [--dry-run]\n');
  }
  const { status, stderr } = cli('tree', 'none');
  assert.equal(status, 1);
  assert.match(stderr, /^No target none/);
  assert.doesNotMatch(stderr, /\bat /);
});

test('the command line says when there is nothing to apply', () => {
  const version = newest(targetVersions());
  const log = mock.method(console, 'log', () => {});
  try {
    assert.equal(main(['tree', version, '--dry-run'], { sets: [] }), 0);
    assert.deepEqual(log.mock.calls.map((c) => c.arguments), [[`no sets for ${version}`]]);
  } finally {
    log.mock.restore();
  }
});

test('the lm-head set registers nothing under Microsoft\'s domain', () => {
  const set = join(dirname(fileURLToPath(import.meta.url)), '..', 'sets', 'lm-head', newest(targetVersions()));
  assert.doesNotMatch(readFileSync(join(set, 'register-ops.patch'), 'utf8'), /^\+.*kMSDomain/m);
  for (const file of ['lm_head_u8.cc', 'lm_head_f32.cc', 'lm_head_f16.cc']) {
    assert.doesNotMatch(readFileSync(join(set, file), 'utf8'), /kMSDomain/);
  }
});
