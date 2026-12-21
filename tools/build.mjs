import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { delimiter, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { listSets, loadTarget } from './target.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const FLAVOUR = 'wasm';
const IMAGE = 'onnx-runtime-build';
const VOLUME = 'onnx-runtime-work';
const DOCKER = 'C:\\Program Files\\Docker\\Docker\\resources\\bin\\docker.exe';
const FLAGS = ['--stock', '--clean', '--check', '--pin', '--tests', '--probe'];
const USAGE = 'usage: node tools/build.mjs <target> [--stock] [--variant simd|relaxed|both] [--clean] [--check|--pin] [--tests] [--probe]';

const sha256 = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');

export function plan(args) {
  const [target, ...rest] = args;
  const at = rest.indexOf('--variant');
  const variant = at < 0 ? 'both' : rest[at + 1];
  const known = rest.every((a, i) => FLAGS.includes(a) || (at >= 0 && (i === at || i === at + 1)));
  if (!target || target.startsWith('--') || !known || !['simd', 'relaxed', 'both'].includes(variant)) throw new Error(USAGE);
  loadTarget(target);
  const has = (flag) => rest.includes(flag);
  if (has('--probe') && has('--stock')) throw new Error('--probe builds the sets, so it cannot be --stock');
  if (has('--probe') && at >= 0 && variant !== 'simd') throw new Error('--probe builds only the simd engine');
  if (has('--probe') && has('--check')) throw new Error('--probe builds are never pinned, so there is nothing to check');
  if (has('--probe') && has('--pin')) throw new Error('--probe builds are never pinned, so they cannot be --pin');
  if (has('--pin') && has('--check')) throw new Error('--pin rewrites pins/ from this build, so it cannot be --check');
  if (has('--tests') && has('--stock')) throw new Error('--tests runs the tests of the sets, so it cannot be --stock');
  return {
    target,
    stock: has('--stock'),
    variants: has('--probe') ? ['simd'] : variant === 'both' ? ['simd', 'relaxed'] : [variant],
    clean: has('--clean'),
    check: has('--check'),
    pin: has('--pin'),
    tests: has('--tests'),
    probe: has('--probe'),
  };
}

export function checkPins(dir, pins) {
  const wrong = [];
  for (const [folder, files] of Object.entries(pins)) {
    if (!files) wrong.push(`${folder}: not pinned`);
    for (const [file, expected] of Object.entries(files ?? {})) {
      const path = join(dir, folder, file);
      if (!existsSync(path)) wrong.push(`${folder}/${file}: missing, expected ${expected}`);
      else if (sha256(path) !== expected) wrong.push(`${folder}/${file}: expected ${expected}, got ${sha256(path)}`);
    }
  }
  if (wrong.length) throw new Error(wrong.join('\n'));
}

// The C++ tests of every exact set with a folder for the target, as paths under sets/.
export function setTests(target, sets = listSets(), setsDir = join(ROOT, 'sets')) {
  return sets
    .filter((s) => s.tier === 'exact' && s.targets.includes(target))
    .flatMap((s) => {
      const { tests = [] } = JSON.parse(readFileSync(join(setsDir, s.name, target, 'files.json'), 'utf8'));
      return tests.map((file) => `${s.name}/${target}/${file}`);
    });
}

function docker() {
  const env = { ...process.env, MSYS_NO_PATHCONV: '1' };
  if (!spawnSync('docker', ['--version']).error) return { file: 'docker', env };
  // Docker Desktop's folder holds the helpers docker calls by name, so it goes on the path too.
  const path = Object.keys(env).find((k) => k.toUpperCase() === 'PATH') ?? 'PATH';
  return { file: DOCKER, env: { ...env, [path]: `${dirname(DOCKER)}${delimiter}${env[path]}` } };
}

// Builds the target's image and returns a function that runs a command in it, with the repo at /repo.
// The image is x86-64 only: the base image digest names every platform, and the tools it downloads are x86-64.
export function container(version, target, stdio = 'inherit') {
  const { file, env } = docker();
  const run = (args) => execFileSync(file, args, { stdio, env });
  const image = `${IMAGE}:${version}`;
  const platform = ['--platform', 'linux/amd64'];
  const args = Object.entries(target.build).flatMap(([k, v]) => ['--build-arg', `${k.toUpperCase()}=${v}`]);
  run(['build', ...platform, '-t', image, ...args, join(ROOT, 'build')]);
  return (options, ...command) => run(['run', '--rm', ...platform, ...options, '-v', `${ROOT}:/repo:ro`, image, ...command]);
}

function build(p, target, kind, tests) {
  const dist = join(ROOT, 'dist', p.target);
  mkdirSync(dist, { recursive: true });
  container(p.target, target)(
    ['-e', `TESTS=${tests.join(' ')}`, '-v', `${VOLUME}:/ort`, '-v', `${dist}:/out`],
    'bash', '/repo/build/inner.sh', p.target, FLAVOUR, kind, p.clean ? 'clean' : 'keep', ...p.variants,
  );
  return kind === 'stock' ? join(dist, 'stock') : dist;
}

export function main(argv) {
  try {
    const p = plan(argv);
    const target = loadTarget(p.target);
    const kind = p.probe ? 'probe' : p.stock ? 'stock' : 'engine';
    const tests = p.tests ? setTests(p.target) : [];
    if (p.tests && !tests.length) console.log(`no set tests for ${p.target}`);
    const out = build(p, target, kind, tests);
    if (kind === 'probe') return 0;
    const folders = p.variants.map((v) => `${FLAVOUR}-${v}`);
    const pinsFile = join(ROOT, 'pins', `${p.target}.json`);
    const pins = existsSync(pinsFile) ? JSON.parse(readFileSync(pinsFile, 'utf8')) : {};
    if (p.check) {
      checkPins(out, Object.fromEntries(folders.map((f) => [f, pins[kind]?.[f]])));
      console.log(`${kind} ${folders.join(', ')}: equal to pins/${p.target}.json`);
      return 0;
    }
    for (const f of folders) {
      const hashes = Object.fromEntries(readdirSync(join(out, f)).sort().map((name) => [name, sha256(join(out, f, name))]));
      pins[kind] = { ...pins[kind], [f]: hashes };
      for (const [name, hash] of Object.entries(hashes)) console.log(`${hash}  ${f}/${name}`);
    }
    if (!p.pin) return 0;
    mkdirSync(dirname(pinsFile), { recursive: true });
    writeFileSync(pinsFile, `${JSON.stringify(pins, null, 2)}\n`);
    return 0;
  } catch (e) {
    console.error(e.message);
    return 1;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) process.exit(main(process.argv.slice(2)));
