import { execFileSync } from 'node:child_process';
import { constants, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { listSets, loadTarget } from './target.mjs';

const SETS = fileURLToPath(new URL('../sets/', import.meta.url));

const git = (tree, args, env) => execFileSync('git', args, { cwd: tree, encoding: 'utf8', stdio: 'pipe', env: { ...process.env, ...env } });

const gitError = (e) => String(e.stderr).split('\n').find(Boolean) ?? e.message;

function load(tree, version, sets, setsRoot) {
  const dirty = git(tree, ['status', '--porcelain', '--untracked-files=all', '--ignore-submodules=all']);
  if (dirty) throw new Error(`The tree has changes; commit or remove them first:\n${dirty}`);
  const taken = new Set();
  return sets.map((name) => {
    const dir = join(setsRoot, name, version);
    if (!existsSync(join(dir, 'files.json'))) throw new Error(`Set ${name} has no folder for ${version}`);
    const { patches, add } = JSON.parse(readFileSync(join(dir, 'files.json'), 'utf8'));
    for (const dest of Object.values(add)) {
      if (existsSync(join(tree, dest)) || taken.has(dest)) throw new Error(`Set ${name} adds ${dest}, which already exists`);
      taken.add(dest);
    }
    return { name, dir, patches, add };
  });
}

function check(tree, sets) {
  const temp = mkdtempSync(join(tmpdir(), 'apply-index-'));
  const env = { GIT_INDEX_FILE: join(temp, 'index') };
  try {
    git(tree, ['read-tree', 'HEAD'], env);
    return sets.map(({ name, dir, patches }) => {
      const before = git(tree, ['write-tree'], env).trim();
      for (const patch of patches) {
        try {
          git(tree, ['apply', '--cached', join(dir, patch)], env);
        } catch (e) {
          git(tree, ['read-tree', before], env);
          return { set: name, ok: false, firstFailure: `${patch}: ${gitError(e)}` };
        }
      }
      return { set: name, ok: true };
    });
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
}

function apply(tree, sets) {
  const made = [];
  try {
    for (const { name, dir, patches, add } of sets) {
      for (const patch of patches) {
        try {
          git(tree, ['apply', join(dir, patch)]);
        } catch (e) {
          throw new Error(`Set ${name} does not apply: ${patch}: ${gitError(e)}`);
        }
      }
      for (const [file, dest] of Object.entries(add)) {
        const to = join(tree, dest);
        made.push(mkdirSync(dirname(to), { recursive: true }) ?? to);
        copyFileSync(join(dir, file), to, constants.COPYFILE_EXCL);
      }
    }
  } catch (e) {
    for (const path of made.reverse()) rmSync(path, { recursive: true, force: true });
    git(tree, ['-c', 'submodule.recurse=false', 'checkout', '--', '.']);
    git(tree, ['clean', '-fdq']);
    throw e;
  }
  return sets.map(({ name }) => ({ set: name, ok: true }));
}

export function applySets(tree, target, sets, { dryRun = false, setsRoot = SETS } = {}) {
  const loaded = load(tree, target.version, sets, setsRoot);
  return dryRun ? check(tree, loaded) : apply(tree, loaded);
}

export function main(argv, { sets: known = listSets() } = {}) {
  const [tree, version, ...rest] = argv;
  const named = rest.includes('--sets') ? rest[rest.indexOf('--sets') + 1] : '';
  if (!tree || !version || named === undefined || named.startsWith('--')) {
    console.error('usage: node tools/apply.mjs <tree> <target> [--sets a,b] [--dry-run]');
    return 1;
  }
  try {
    const target = loadTarget(version);
    const sets = named
      ? named.split(',')
      : known.filter((s) => s.tier === 'exact' && s.targets.includes(version)).map((s) => s.name);
    if (!sets.length) {
      console.log(`no sets for ${version}`);
      return 0;
    }
    const results = applySets(tree, target, sets, { dryRun: rest.includes('--dry-run') });
    for (const r of results) console.log(r.ok ? `${r.set}: ok` : `${r.set}: ${r.firstFailure}`);
    return results.some((r) => !r.ok) ? 1 : 0;
  } catch (e) {
    console.error(e.message);
    return 1;
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) process.exit(main(process.argv.slice(2)));
