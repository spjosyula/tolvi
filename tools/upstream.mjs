import { execFile } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { applySets } from './apply.mjs';
import { listSets, loadTarget } from './target.mjs';

const ORT = 'microsoft/onnxruntime';
const SETS = fileURLToPath(new URL('../sets/', import.meta.url));
const USAGE = 'usage: node tools/upstream.mjs [--try <tag>]';

const run = async (file, args, options) => {
  try {
    return (await promisify(execFile)(file, args, { encoding: 'utf8', maxBuffer: 1 << 28, ...options })).stdout;
  } catch (e) {
    throw new Error(String(e.stderr ?? '').split('\n').find(Boolean) ?? e.message);
  }
};

export const fetchers = {
  // npm is a script on Windows, so it runs through the shell; the names are fixed.
  npm: async (name) => JSON.parse(await run(`npm view ${name} --json`, [], { shell: true })),
  file: (repo, ref, path) => run('gh', ['api', '-H', 'Accept: application/vnd.github.raw', `repos/${repo}/contents/${path}?ref=${ref}`]),
  blobs: async (repo, ref) => {
    const { tree, truncated } = JSON.parse(await run('gh', ['api', `repos/${repo}/git/trees/${ref}?recursive=1`]));
    if (truncated) throw new Error(`The tree of ${repo} at ${ref} is too large to list`);
    return Object.fromEntries(tree.filter((e) => e.type === 'blob').map((e) => [e.path, e.sha]));
  },
  // A shallow, blobless, sparse clone: the dry run fetches only the blobs its patches touch,
  // and checks out only the folders that sets add files to.
  withTree: async (tag, dirs, use) => {
    const dir = mkdtempSync(join(tmpdir(), 'upstream-'));
    try {
      await run('git', ['clone', '-q', '--depth', '1', '--filter=blob:none', '--sparse', '--branch', tag, `https://github.com/${ORT}.git`, dir]);
      if (dirs.length) await run('git', ['sparse-checkout', 'add', ...dirs], { cwd: dir });
      return await use(dir);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  },
};

const compare = (a, b) => {
  const [x, y] = [a, b].map((v) => v.split('.').map(Number));
  return x.map((n, i) => n - y[i]).find(Boolean) ?? 0;
};

const targetVersions = () =>
  readdirSync(new URL('../targets/', import.meta.url)).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5));

const newest = (versions) => versions.reduce((a, b) => (compare(a, b) >= 0 ? a : b));

export async function report(fetchers, { versions = targetVersions() } = {}) {
  const [ortWeb, transformers, mainPackage] = await Promise.all([
    fetchers.npm('onnxruntime-web'),
    fetchers.npm('@huggingface/transformers'),
    fetchers.file('huggingface/transformers.js', 'main', 'packages/transformers/package.json'),
  ]);
  const target = newest(versions);
  const ortWebLatest = ortWeb['dist-tags'].latest;
  return {
    newest: target,
    ortWebLatest,
    transformersLatest: { version: transformers.version, ortWeb: transformers.dependencies['onnxruntime-web'] },
    transformersMainOrtWeb: JSON.parse(mainPackage).dependencies['onnxruntime-web'],
    action: compare(ortWebLatest, target) > 0 ? 'new-target' : 'none',
  };
}

export async function tryTag(tag, fetchers, { sets = listSets(), setsRoot = SETS, target = loadTarget(newest(targetVersions())) } = {}) {
  const mine = sets.filter((s) => s.targets.includes(target.version));
  if (!mine.length) return [];
  const added = mine.flatMap(({ name }) =>
    Object.values(JSON.parse(readFileSync(join(setsRoot, name, target.version, 'files.json'), 'utf8')).add),
  );
  const dirs = [...new Set(added.map(posix.dirname))].filter((d) => d !== '.');
  const [atTag, atTarget, applied] = await Promise.all([
    fetchers.blobs(ORT, tag),
    fetchers.blobs(ORT, target.ort.commit),
    fetchers.withTree(tag, dirs, (tree) => applySets(tree, target, mine.map((s) => s.name), { dryRun: true, setsRoot })),
  ]);
  return applied.map(({ set, ok, firstFailure }) => ({
    set,
    applies: ok,
    ...(ok ? {} : { firstFailure }),
    // A mirror missing at the tag counts as changed.
    mirrorsChanged: (mine.find((s) => s.name === set).mirrors ?? []).filter((p) => !atTag[p] || atTag[p] !== atTarget[p]),
  }));
}

const line = ({ set, applies, firstFailure, mirrorsChanged }) => {
  if (applies && !mirrorsChanged.length) return `${set}: ok`;
  const parts = [applies ? 'applies' : `does not apply: ${firstFailure}`];
  if (mirrorsChanged.length) parts.push(`mirrors changed: ${mirrorsChanged.join(', ')}`);
  return `${set}: review: ${parts.join('; ')}`;
};

// Reports and never gates: every outcome, a failed fetch included, ends with exit code 0.
export async function main(argv, { fetchers: f = fetchers, ...options } = {}) {
  const tryCall = argv.length === 2 && argv[0] === '--try' && !argv[1].startsWith('-');
  if (argv.length && !tryCall) return console.error(USAGE);
  try {
    if (tryCall) {
      const { target = loadTarget(newest(targetVersions())), ...rest } = options;
      const results = await tryTag(argv[1], f, { target, ...rest });
      if (!results.length) console.log(`no sets for ${target.version}`);
      for (const r of results) console.log(line(r));
      return;
    }
    const r = await report(f, options);
    console.log(`newest target: ${r.newest}`);
    console.log(`onnxruntime-web on npm: ${r.ortWebLatest}`);
    console.log(`@huggingface/transformers on npm: ${r.transformersLatest.version}, onnxruntime-web ${r.transformersLatest.ortWeb}`);
    console.log(`transformers.js main: onnxruntime-web ${r.transformersMainOrtWeb}`);
    console.log(`action: ${r.action === 'new-target' ? `new target for ${r.ortWebLatest}` : 'none'}`);
  } catch (e) {
    console.error(e.message);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main(process.argv.slice(2));
