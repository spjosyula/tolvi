import { execSync, fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { checkPins, container } from './build.mjs';
import { model, random } from './onnx.mjs';
import { listSets, loadTarget } from './target.mjs';

// Runs every vector of every exact set on stock and on the engine, at each thread count and at both optimization
// levels, and requires the same output dims and bytes. The one allowed difference is "NaN payload": NaNs at the
// same positions that differ in payload or sign. A control vector must differ instead.
// A vector in vectors.json may also hold:
// - `levels`: a list to run it at, in place of LEVELS.
// - `options`: more session options, such as extra or freeDimensionOverrides.
// - `sessions`: how many sessions to hold at once; each does every run and is released before the next one runs.
// - `fails`: both sides must fail, each with this text in its error, or, as { stock, engine }, each with its own.
// - `probe`: the path the probe build must take: a value of PROBES, or 'stock' for none of them. Checked with
//   1 thread, at the vector's `levels` or at level all.
// A set lists its models in files.json as { "generator", "manifest" }: the generator runs in the build container and
// writes the set's vectors into a folder; the manifest is sha256sum's output for that folder.

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const SETS = join(ROOT, 'sets');
const FOLDER = 'wasm-simd';
const THREADS = [1, 4, 6];
const LEVELS = ['all', 'disabled'];
const ARRAYS = { float32: Float32Array, uint8: Uint8Array, int32: Int32Array, int64: BigInt64Array, bool: Uint8Array };
// What each probed kernel throws in a probe build, and the name of its path.
const PROBES = { 'q4 fast path': 'fast', 'LmHeadU8 fast path': 'LmHeadU8' };
const USAGE = 'usage: node tools/exact.mjs <target>';

const sha256 = (data) => createHash('sha256').update(data).digest('hex');
const isNaN32 = (u) => (u & 0x7fffffff) > 0x7f800000;
const words = (bytes) => new Uint32Array(bytes.slice().buffer);

// 'equal', 'NaN payload' (the same positions NaN, some with another payload or sign, the rest equal) or 'differs'.
export function compare(a, b) {
  if (a.length !== b.length) return 'differs';
  const [x, y] = [words(a), words(b)];
  let nan = false;
  for (let i = 0; i < x.length; i++) {
    if (x[i] === y[i]) continue;
    if (!isNaN32(x[i]) || !isNaN32(y[i])) return 'differs';
    nan = true;
  }
  return nan ? 'NaN payload' : 'equal';
}

const firstLine = (error) => error.split('\n')[0].slice(0, 160);

// One level and thread count: each side is a list of outputs, { dims, bytes }, or { error }.
function compareSides(stock, engine) {
  if (stock.error && engine.error) return `both fail: ${firstLine(stock.error)} | ${firstLine(engine.error)}`;
  if (stock.error) return `stock fails: ${firstLine(stock.error)}`;
  if (engine.error) return `engine fails: ${firstLine(engine.error)}`;
  if (stock.length !== engine.length) return 'differs';
  const found = stock.map((s, i) => (String(s.dims) === String(engine[i].dims) ? compare(s.bytes, engine[i].bytes) : 'dims differ'));
  return ['dims differ', 'differs', 'NaN payload'].find((c) => found.includes(c)) ?? 'equal';
}

// The text that the error of `side`, 'stock' or 'engine', must hold.
const expected = ({ fails }, side) => fails[side] ?? fails;

function probePath(v, { error }) {
  const hit = Object.keys(PROBES).find((message) => error?.includes(message));
  if (hit) return PROBES[hit];
  return !error || (v.fails && error.includes(expected(v, 'engine'))) ? 'stock' : `error: ${firstLine(error)}`;
}

// Whether vector `v` passes. `results` is a list of { at, stock, engine }, `probes` of { at, result }.
export function verdict(v, results, probes) {
  if (!results.length) return { ok: false, text: 'no results', payload: false };
  // Each class of result, with the first place it was seen.
  const seen = new Map();
  for (const { at, stock, engine } of results) {
    const c = compareSides(stock, engine);
    if (!seen.has(c)) seen.set(c, at);
  }
  const classes = [...seen.keys()];
  const payload = !v.control && seen.has('NaN payload');
  let ok, text;
  if (v.control) {
    ok = classes.length === 1 && classes[0] === 'differs';
    text = ok ? 'differs, as a control must' : `control gave ${classes.map((c) => `${c} at ${seen.get(c)}`).join('; ')}`;
  } else if (v.fails) {
    const [onStock, onEngine] = ['stock', 'engine'].map((side) => expected(v, side));
    const bad = results.find(({ stock, engine }) => !stock.error?.includes(onStock) || !engine.error?.includes(onEngine));
    const rule = onStock === onEngine ? `both must fail with "${onStock}"` : `stock must fail with "${onStock}", the engine with "${onEngine}"`;
    ok = !bad;
    text = bad ? `${compareSides(bad.stock, bad.engine)} at ${bad.at} (${rule})` : classes.join('; ');
  } else {
    const bad = classes.find((c) => c !== 'equal' && c !== 'NaN payload');
    ok = !bad;
    text = bad ? `${bad} at ${seen.get(bad)}` : payload ? 'NaN payload' : 'equal';
  }
  if (v.probe) {
    const paths = probes.map(({ at, result }) => ({ at, path: probePath(v, result) }));
    const bad = paths.find(({ path }) => path !== v.probe);
    ok &&= !bad;
    text += bad ? `, probe ${bad.path} (expected ${v.probe}) at ${bad.at}` : `, probe ${v.probe}`;
  }
  return { ok, text, payload };
}

// Stock and the engine embed the same commit id, so only their hashes tell them apart.
export function bind(dist, pins) {
  for (const [kind, dir] of [['stock', join(dist, 'stock')], ['engine', dist]]) {
    try {
      checkPins(dir, { [FOLDER]: pins[kind]?.[FOLDER] });
    } catch (e) {
      throw new Error(e.message.replace(/^/gm, `${kind} `));
    }
  }
}

// The files in `dir` against a manifest in sha256sum's format: every file listed, with its hash, and no other file.
export function checkManifest(dir, manifest) {
  const want = new Map(manifest.split('\n').filter(Boolean).map((line) => [line.slice(66), line.slice(0, 64)]));
  const wrong = [];
  for (const [file, hash] of want) {
    const path = join(dir, file);
    if (!existsSync(path)) wrong.push(`${file}: missing`);
    else if (sha256(readFileSync(path)) !== hash) wrong.push(`${file}: expected ${hash}, got ${sha256(readFileSync(path))}`);
  }
  for (const file of readdirSync(dir)) if (!want.has(file)) wrong.push(`${file}: not in the manifest`);
  if (wrong.length) throw new Error(wrong.join('\n'));
}

// The models of every exact set with a folder for the target, as paths under sets/.
export function setModels(target, sets = listSets(), setsDir = SETS) {
  return sets
    .filter((s) => s.tier === 'exact' && s.targets.includes(target))
    .flatMap((s) => {
      const { models } = JSON.parse(readFileSync(join(setsDir, s.name, target, 'files.json'), 'utf8'));
      const path = (file) => `${s.name}/${target}/${file}`;
      return models ? [{ name: s.name, generator: path(models.generator), manifest: path(models.manifest) }] : [];
    });
}

function generate(version, target, dir, sets) {
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const run = container(version, target, 'pipe');
  for (const s of sets) {
    run(['-v', `${dir}:/out`], 'node', `/repo/sets/${s.generator}`, `/out/${s.name}`);
    try {
      checkManifest(join(dir, s.name), readFileSync(join(SETS, s.manifest), 'utf8'));
    } catch (e) {
      throw new Error(`${s.name}: the models are not the manifest's:\n${e.message}`);
    }
  }
}

// npm's loader for the target's onnxruntime-web, installed once into dist/<target>/npm.
function npmLoader(target, dist) {
  const version = target.npm['onnxruntime-web'];
  const dir = join(dist, 'npm');
  const pkg = join(dir, 'node_modules', 'onnxruntime-web');
  if (!existsSync(join(pkg, 'package.json'))) {
    execSync(`npm install --prefix "${dir}" --no-save --no-audit --no-fund onnxruntime-web@${version}`, { stdio: 'pipe' });
  }
  const found = JSON.parse(readFileSync(join(pkg, 'package.json'), 'utf8')).version;
  if (found !== version) throw new Error(`${pkg} is ${found}, not ${version}`);
  return join(pkg, 'dist', 'ort.node.min.mjs');
}

// MatMul of A [3, 512] by B [512, 192], both graph inputs. MLAS picks its K block from each thread's columns, so 1, 4
// and 6 threads give three different outputs on stock: if they do not, the thread count did not take effect.
function canary() {
  const r = random(3);
  const inputs = { A: [r.floats(3 * 512), [3, 512]], B: [r.floats(512 * 192), [512, 192]] };
  const feeds = Object.fromEntries(Object.entries(inputs).map(([name, [data, dims]]) => [name, ['float32', data, dims]]));
  return { bytes: model({ nodes: [{ op: 'MatMul', inputs: ['A', 'B'] }], inputs, output: [3, 192] }), runs: [feeds] };
}

const load = ({ dir, model, inputs, runs = [], externalData, options, sessions }) => {
  const feeds = (list) =>
    Object.fromEntries(
      Object.entries(list).map(([name, { type, dims, file }]) => [
        name,
        [type, new ARRAYS[type](Uint8Array.from(readFileSync(join(dir, file))).buffer), dims],
      ]),
    );
  return {
    bytes: readFileSync(join(dir, model)),
    runs: [feeds(inputs), ...runs.map(feeds)],
    externalData: externalData?.map(({ path, file }) => ({ path, data: Uint8Array.from(readFileSync(join(dir, file))) })),
    options,
    sessions,
  };
};

// Every output of every run of every session, in that order.
export async function runCase(ort, { bytes, runs, externalData, options, sessions = 1 }, level) {
  const all = { executionProviders: ['wasm'], graphOptimizationLevel: level, ...(externalData && { externalData }), ...options };
  const open = [];
  const outputs = [];
  try {
    for (let i = 0; i < sessions; i++) open.push(await ort.InferenceSession.create(bytes, all));
    while (open.length) {
      for (const feeds of runs) {
        const tensors = Object.fromEntries(Object.entries(feeds).map(([name, t]) => [name, new ort.Tensor(...t)]));
        const results = await open[0].run(tensors);
        for (const name of open[0].outputNames) {
          const { type, dims, data } = results[name];
          if (type !== 'float32') throw new Error(`output ${name} is ${type}, not float32`);
          outputs.push({ dims, bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice() });
        }
      }
      await open.shift().release();
    }
    return outputs;
  } finally {
    for (const session of open) await session.release();
  }
}

// A child process: one build at one thread count, as the pool is fixed per process. Sends back the canary's output
// and, per vector, each of its levels with the outputs or the error.
async function side({ loader, dir, threads, vectors }) {
  const ort = await import(pathToFileURL(loader).href);
  const files = readdirSync(dir);
  const url = (ext) => pathToFileURL(join(dir, files.find((f) => f.endsWith(ext)))).href;
  ort.env.logLevel = 'fatal';
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = { mjs: url('.mjs'), wasm: url('.wasm') };
  const result = { canary: (await runCase(ort, canary(), 'all'))[0].bytes, outputs: [] };
  for (const v of vectors) {
    const loaded = load(v);
    const outputs = {};
    for (const level of v.levels) outputs[level] = await runCase(ort, loaded, level).catch((e) => ({ error: String(e.message ?? e) }));
    result.outputs.push(outputs);
  }
  process.send(result, () => process.exit(0));
}

const fork1 = (job) =>
  new Promise((done, fail) => {
    const stdio = ['ignore', 'ignore', 'inherit', 'ipc'];
    const child = fork(fileURLToPath(import.meta.url), [], { serialization: 'advanced', stdio });
    let result;
    child.on('message', (m) => (result = m));
    child.on('exit', (code) => (result ? done(result) : fail(new Error(`${job.dir}, ${job.threads} threads: exit ${code}`))));
    child.send(job);
  });

export async function main(argv) {
  const [version] = argv;
  if (argv.length !== 1 || version.startsWith('-')) {
    console.error(USAGE);
    return 1;
  }
  try {
    const target = loadTarget(version);
    const sets = setModels(version);
    if (!sets.length) {
      console.log(`no models for ${version}`);
      return 0;
    }
    const dist = join(ROOT, 'dist', version);
    bind(dist, JSON.parse(readFileSync(join(ROOT, 'pins', `${version}.json`), 'utf8')));
    const probe = join(dist, 'probe', FOLDER);
    if (!existsSync(probe)) throw new Error(`no probe build: node tools/build.mjs ${version} --probe`);
    const models = join(dist, 'models');
    generate(version, target, models, sets);
    console.log(`stock and engine equal to pins/${version}.json; models equal to their manifests`);

    const vectors = sets.flatMap(({ name }) =>
      JSON.parse(readFileSync(join(models, name, 'vectors.json'), 'utf8')).map((v) => ({ set: name, dir: join(models, name), ...v })),
    );
    const ort = npmLoader(target, dist);
    const run = async (dir, kind, vectors, threads, levels) => {
      const sides = vectors.map((v) => ({ ...v, ...v[kind], levels: v.levels ?? levels }));
      const out = {};
      for (const n of threads) out[n] = await fork1({ loader: ort, dir, threads: n, vectors: sides });
      return out;
    };
    const stock = await run(join(dist, 'stock', FOLDER), 'stock', vectors, THREADS, LEVELS);
    const engine = await run(join(dist, FOLDER), 'engine', vectors, THREADS, LEVELS);
    const probed = vectors.filter((v) => v.probe);
    const paths = await run(probe, 'engine', probed, [1], ['all']);
    // What a build gave for its vector i, in one order for every build.
    const places = (out, i) =>
      Object.entries(out).flatMap(([threads, { outputs }]) =>
        Object.entries(outputs[i]).map(([level, result]) => ({ at: `${threads} threads, level ${level}`, result })),
      );

    let failed = 0;
    const report = (ok, text) => {
      if (!ok) failed++;
      console.log(`${ok ? 'ok  ' : 'FAIL'} ${text}`);
    };
    const same = THREADS.every((t) => compare(engine[t].canary, stock[t].canary) === 'equal');
    const hashes = THREADS.map((t) => sha256(stock[t].canary).slice(0, 12));
    const text = THREADS.map((t, i) => `${t} threads ${hashes[i]}`).join(', ');
    report(new Set(hashes).size === THREADS.length && same, `canary on stock: ${text}; engine ${same ? 'the same' : 'differs'}`);
    let payload = 0;
    vectors.forEach((v, i) => {
      const other = places(engine, i);
      const results = places(stock, i).map(({ at, result }, j) => ({ at, stock: result, engine: other[j].result }));
      const { ok, text, payload: nan } = verdict(v, results, v.probe && places(paths, probed.indexOf(v)));
      if (nan) payload++;
      report(ok, `${v.set} ${v.name}: ${text}`);
    });
    console.log(`${vectors.length} vectors and the canary: ${failed} failed; NaN payload in ${payload}`);
    return failed ? 1 : 0;
  } catch (e) {
    console.error(e.message);
    return 1;
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (process.send) process.once('message', side); // forked by fork1
  else process.exit(await main(process.argv.slice(2)));
}
