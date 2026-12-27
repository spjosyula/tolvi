import { execSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, mkdirSync, readFileSync, realpathSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { basename, dirname, extname, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { checkPins } from './build.mjs';
import { loadTarget } from './target.mjs';

// Generates text in headless Chrome with the engine and with the files npm's onnxruntime-web brings, and requires the
// same tokens and the same bytes in every output tensor of every session run. Untimed. The page sets wasmPaths with the
// README's own code. The engine is dist/ if it is built, else the published package; either must equal its pins.
// Runs the first model of pins/models.json, or all of them with --all. Everything fetched is kept in
// dist/<target>/browser; delete that folder to start over.

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const FOLDER = 'wasm-simd';
const THREADS = [4, 1];
const NEW_TOKENS = 32;
const MESSAGES = [
  { role: 'system', content: 'You are a helpful assistant.' },
  { role: 'user', content: 'What is the capital of France?' },
];
const TIMEOUT_MINUTES = 10;
const ISOLATE = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };
// The library's two files, as the page asks for them and as npm installs them.
const LIB = {
  '/lib/transformers.js': '@huggingface/transformers/dist/transformers.web.js',
  '/lib/ort.mjs': 'onnxruntime-web/dist/ort.webgpu.bundle.min.mjs',
};
const TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const USAGE = 'usage: node tools/browser.mjs <target> [--all]';

const readJson = (...path) => JSON.parse(readFileSync(join(ROOT, ...path), 'utf8'));
const sha256 = (data) => createHash('sha256').update(data).digest('hex');
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// The README's code, which loads /engine/, or for the other side the same code with /stock/.
export const setup = (kind, readme = readFileSync(join(ROOT, 'README.md'), 'utf8')) =>
  readme.match(/```js\n(.*?)```/s)[1].replaceAll('/engine/', `/${kind}/`);

// What is wrong with one page's result. `files` maps each path the server knows to { file, pin }, the pin a SHA-256; the
// page must have loaded every one, and no other engine file.
export function faults(r, { threads, versions, files }) {
  if (r.error) return [r.error];
  const wrong = [];
  const expect = (what, got, want) => {
    if (!same(got, want)) wrong.push(`${what}: expected ${JSON.stringify(want)}, got ${JSON.stringify(got)}`);
  };
  const engine = (paths) => [...new Set(paths)].filter((path) => path.includes('ort-wasm')).sort();
  for (const [name, version] of Object.entries(versions)) expect(name, r.versions[name], version);
  expect('cross-origin isolated', r.isolated, threads > 1);
  expect('threads', r.threads, threads);
  expect('workers', r.workers, threads - 1);
  expect('engine files asked for', engine([...r.served.map((s) => s.path), ...r.asked]), engine(Object.keys(files)));
  for (const [path, { pin }] of Object.entries(files)) {
    expect(path, [...new Set(r.served.filter((s) => s.path === path).map((s) => s.sha256))], [pin]);
  }
  expect('new tokens', r.tokens.length, NEW_TOKENS);
  if (!(r.runs >= NEW_TOKENS)) wrong.push(`only ${r.runs} session runs hashed`);
  return wrong;
}

// What differs between two pages' results.
export const differences = (a, b) =>
  a.error || b.error ? ['no result'] : ['prompt', 'tokens', 'runs', 'outputs'].filter((key) => !same(a[key], b[key]));

function findChrome() {
  const { CHROME_PATH, ProgramFiles, LOCALAPPDATA, 'ProgramFiles(x86)': x86 } = process.env;
  const known = {
    win32: [ProgramFiles, x86, LOCALAPPDATA].filter(Boolean).map((dir) => join(dir, 'Google/Chrome/Application/chrome.exe')),
    darwin: ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'],
    linux: ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'].map((name) => `/usr/bin/${name}`),
  };
  const found = (CHROME_PATH ? [CHROME_PATH] : (known[process.platform] ?? [])).find((file) => existsSync(file));
  if (!found) throw new Error('no Chrome found; set CHROME_PATH to its program file');
  return found;
}

// Installs transformers.js with the onnxruntime-web it brings, and the published engine if `tolvi` is a version.
function install(dir, target, tolvi) {
  // Only Node uses these two, and they are large, so npm puts a small package the tree already has in their place.
  const unused = `npm:onnxruntime-common@${target.npm['onnxruntime-web']}`;
  const name = '@huggingface/transformers';
  const project = {
    private: true,
    dependencies: { [name]: target.npm[name], tolvi },
    overrides: { 'onnxruntime-node': unused, sharp: unused },
  };
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify(project));
  execSync('npm install --ignore-scripts --no-audit --no-fund', { cwd: dir, stdio: ['ignore', 'ignore', 'inherit'] });
  return join(dir, 'node_modules');
}

async function fetchModel(dir, { repo, revision, files }) {
  for (const [file, pin] of Object.entries(files)) {
    const to = join(dir, repo, file);
    if (!existsSync(to)) {
      const url = `https://huggingface.co/${repo}/resolve/${revision}/${file}`;
      console.log(`fetching ${url}`);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      mkdirSync(dirname(to), { recursive: true });
      await pipeline(Readable.fromWeb(res.body), createWriteStream(`${to}.part`));
      renameSync(`${to}.part`, to);
    }
    try {
      checkPins(dir, { [repo]: { [file]: pin } });
    } catch (e) {
      rmSync(to);
      throw new Error(`${e.message}; deleted, the next run fetches it again`);
    }
  }
}

// Runs in the browser: one text generation. Posts one JSON result to /result.
async function page({ repo, dtype, threads, newTokens, messages }) {
  const r = { workers: 0 };
  const send = (result) => fetch('/result', { method: 'POST', body: JSON.stringify(result) });
  const fail = (e) => send({ error: String(e?.stack ?? e) || 'unknown error' });
  // What the try below cannot catch, such as an error in a worker.
  window.addEventListener('error', (e) => fail(e.error ?? e.message));
  window.addEventListener('unhandledrejection', (e) => fail(e.reason));
  const digest = async (data) => new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  window.Worker = class extends Worker {
    constructor(...args) {
      super(...args);
      r.workers++;
    }
  };
  try {
    await import('/setup.js');
    const { env, pipeline } = await import('@huggingface/transformers');
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    const { wasm, versions } = env.backends.onnx;
    wasm.numThreads = threads;
    r.versions = { 'onnxruntime-web': versions.web, '@huggingface/transformers': env.version };
    r.isolated = self.crossOriginIsolated;
    const pipe = await pipeline('text-generation', repo, { device: 'wasm', dtype });
    r.threads = wasm.numThreads; // the library sets 1 when it cannot have more

    // A running hash over every output tensor of every session run, names sorted, in call order.
    let hash = new Uint8Array(32);
    r.runs = 0;
    for (const session of Object.values(pipe.model.sessions)) {
      const run = session.run.bind(session);
      session.run = async (...args) => {
        const out = await run(...args);
        for (const name of Object.keys(out).sort()) {
          const { buffer, byteOffset, byteLength } = out[name].data;
          const next = new Uint8Array(32 + byteLength);
          next.set(hash);
          next.set(new Uint8Array(buffer, byteOffset, byteLength), 32);
          hash = await digest(next);
        }
        r.runs++;
        return out;
      };
    }

    const ids = (tensor) => Array.from(tensor.tolist()[0], Number);
    const generate = pipe.model.generate.bind(pipe.model);
    pipe.model.generate = async (options) => {
      const out = await generate(options);
      r.prompt = ids(options.input_ids);
      r.tokens = ids(out).slice(r.prompt.length);
      return out;
    };
    const [{ generated_text }] = await pipe(messages, { max_new_tokens: newTokens, min_new_tokens: newTokens, do_sample: false });
    r.text = generated_text.at(-1).content;
    r.outputs = Array.from(hash, (byte) => byte.toString(16).padStart(2, '0')).join('');
    // The server logs what reached it; this adds anything asked of another host.
    r.asked = performance.getEntriesByType('resource').map((e) => e.name.replace(`${location.origin}/`, '/'));
    r.userAgent = navigator.userAgent;
    await send(r);
  } catch (e) {
    await fail(e);
  }
}

const html = (job) => `<!DOCTYPE html>
<meta charset="utf-8"><title>tolvi</title><link rel="icon" href="data:,">
<script type="importmap">
{ "imports": { "@huggingface/transformers": "/lib/transformers.js", "onnxruntime-web/webgpu": "/lib/ort.mjs" } }
</script>
<script type="module">(${page})(${JSON.stringify(job)});</script>
`;

// Opens one page in a Chrome with a fresh profile. Returns the page's result with `served`: every path asked for, and
// the hash of the bytes sent.
async function open({ chrome, profile, isolated, files, script, job }) {
  const served = [];
  let post;
  const result = new Promise((done) => (post = done));
  const server = createServer((req, res) => {
    const path = new URL(req.url, 'http://localhost').pathname;
    const send = (status, type, body = '') => {
      res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store', ...(isolated && ISOLATE) });
      res.end(body);
    };
    if (path === '/') return send(200, 'text/html', html(job));
    if (path === '/setup.js') return send(200, 'text/javascript', script);
    if (path === '/result') {
      const chunks = [];
      req.on('data', (chunk) => chunks.push(chunk));
      req.on('end', () => {
        send(204, 'text/plain');
        post(JSON.parse(Buffer.concat(chunks).toString()));
      });
      return;
    }
    const body = files[path] && readFileSync(files[path].file);
    served.push({ path, sha256: body && sha256(body) });
    if (!body) return send(404, 'text/plain');
    send(200, TYPES[extname(path)] ?? 'application/octet-stream', body);
  });
  await new Promise((done, fail) => server.once('error', fail).listen(0, '127.0.0.1', done));

  const remove = () => rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 500 });
  remove();
  const browser = spawn(
    chrome,
    [
      '--headless=new', '--no-first-run', '--no-default-browser-check',
      '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
      // No host but localhost resolves, so an engine file cannot come from a CDN.
      '--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost', '--no-proxy-server',
      '--remote-debugging-port=0', // unused; headless Chrome has been known to exit at once without it
      `--user-data-dir=${profile}`,
      `http://localhost:${server.address().port}/`,
    ],
    { stdio: 'ignore' },
  );
  const closed = new Promise((done) => browser.once('exit', done).once('error', done));
  let timer;
  const late = new Promise((done) => (timer = setTimeout(done, TIMEOUT_MINUTES * 60000)));
  try {
    return await Promise.race([
      result.then((r) => ({ ...r, served })),
      closed.then((why) => ({ error: `Chrome closed before the page was done: ${why}` })),
      late.then(() => ({ error: `no result after ${TIMEOUT_MINUTES} minutes` })),
    ]);
  } finally {
    clearTimeout(timer);
    browser.kill('SIGKILL');
    await closed;
    server.close();
    server.closeAllConnections();
    try {
      remove();
    } catch {
      console.log(`left behind: ${profile}`);
    }
  }
}

export async function main(argv) {
  const [version, all] = argv;
  if (!version || version.startsWith('-') || argv.length > 2 || (all && all !== '--all')) {
    console.error(USAGE);
    return 1;
  }
  try {
    const target = loadTarget(version);
    const pins = readJson('pins', `${version}.json`);
    const chrome = findChrome();
    const dir = join(ROOT, 'dist', version, 'browser');
    const built = existsSync(join(ROOT, 'dist', version, FOLDER));
    const published = built ? undefined : readJson('package.json').version;
    const modules = install(dir, target, published);

    const sides = {
      engine: { dir: join(built ? ROOT : join(modules, 'tolvi'), 'dist', version, FOLDER), pins: pins.engine?.[FOLDER] },
      stock: { dir: join(modules, 'onnxruntime-web', 'dist'), pins: pins.npm?.dist },
    };
    for (const side of Object.values(sides)) checkPins(dirname(side.dir), { [basename(side.dir)]: side.pins });
    checkPins(dir, { node_modules: pins.npm?.lib });
    console.log(`engine from ${built ? 'dist/' : `tolvi ${published} on npm`}, equal to pins/${version}.json`);

    const models = readJson('pins', 'models.json').slice(0, all ? undefined : 1);
    for (const model of models) await fetchModel(join(dir, 'models'), model);

    let failed = 0;
    let browser;
    const report = (ok, text) => {
      if (!ok) failed++;
      console.log(`${ok ? 'ok  ' : 'FAIL'} ${text}`);
    };
    for (const model of models) {
      const { repo, dtype } = model;
      console.log(`${repo} ${Object.keys(model.files).find((file) => file.endsWith('.onnx'))}`);
      const results = {};
      for (const threads of THREADS) {
        for (const [kind, side] of Object.entries(sides)) {
          const files = {};
          for (const [path, name] of Object.entries(LIB)) files[path] = { file: join(modules, name), pin: pins.npm.lib[name] };
          for (const [name, pin] of Object.entries(side.pins)) files[`/${kind}/${name}`] = { file: join(side.dir, name), pin };
          for (const [name, pin] of Object.entries(model.files)) {
            files[`/models/${repo}/${name}`] = { file: join(dir, 'models', repo, name), pin };
          }
          // Every page asks for the most threads; one without the headers must fall back to 1.
          const job = { repo, dtype, threads: Math.max(...THREADS), newTokens: NEW_TOKENS, messages: MESSAGES };
          const r = await open({ chrome, profile: join(dir, 'profile'), isolated: threads > 1, files, script: setup(kind), job });
          const wrong = faults(r, { threads, versions: target.npm, files });
          report(!wrong.length, `${kind}, ${threads} threads: ${wrong.join('\n     ') || `outputs ${r.outputs}`}`);
          results[`${kind} ${threads}`] = r;
          browser ??= r.userAgent;
        }
        const differ = differences(results[`engine ${threads}`], results[`stock ${threads}`]);
        report(!differ.length, `${threads} threads: ${differ.length ? `differs: ${differ.join(', ')}` : 'same tokens, same output bytes'}`);
        for (const kind of differ.length ? Object.keys(sides) : []) {
          const { tokens, text } = results[`${kind} ${threads}`];
          if (tokens) console.log(`     ${kind}: ${tokens.join()} ${JSON.stringify(text)}`);
        }
      }
      // Rounding depends on the thread count in the first model (not in every one), so a hash that sees it must differ.
      if (model === models[0]) {
        const differ = differences(...THREADS.map((threads) => results[`stock ${threads}`]));
        report(differ.includes('outputs'), `canary: ${THREADS.join(' and ')} threads give different output bytes on stock`);
      }
    }
    console.log(`${models.length} model${all ? 's' : ''}, ${failed} failed; ${browser ?? 'no page reported its browser'}`);
    return failed ? 1 : 0;
  } catch (e) {
    console.error(e.message);
    return 1;
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) process.exit(await main(process.argv.slice(2)));
