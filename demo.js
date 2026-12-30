const CDN = 'https://cdn.jsdelivr.net/npm';

const CONFIG = {
  library: `${CDN}/@huggingface/transformers@4.4.0/dist/transformers.min.js`,
  engines: {
    stock: { name: 'Stock', files: `${CDN}/onnxruntime-web@1.31.1/dist/` },
    tolvi: { name: 'tolvi', files: `${CDN}/tolvi@0.1.2/dist/1.31.1/wasm-simd/` },
  },
  // Each engine goes once before and once after the other, so a computer that slows down or speeds up favours neither.
  // tolvi opens, so a one-off cost such as saving the download falls on it and not on stock.
  order: ['tolvi', 'stock', 'stock', 'tolvi'],
  model: {
    id: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    revision: '12fd25f77366fa6b3b4b768ec3050bf629380bac',
    dtype: 'q4',
    licence: 'Apache 2.0',
    megabytes: 182,
  },
  downloadMegabytes: 191, // the model, its tokenizer, the library and both engines, as sent over the network
  prompt: 'Write a short story about a lighthouse keeper who finds a letter in a bottle.',
  warmupTokens: 8,
  newTokens: 64,
  stallSeconds: 120, // while loading, how long nothing may arrive before the run is stopped
};

// A module that uses WebAssembly SIMD, from onnxruntime-web's own check.
const SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 10, 30, 1, 28, 0, 65, 0, 253, 15,
  253, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 253, 186, 1, 26, 11]);

const $ = (id) => document.getElementById(id);
const sum = (list) => list.reduce((a, b) => a + b, 0);
const perSecond = (runs) => (sum(runs.map((r) => r.decoded)) / sum(runs.map((r) => r.decodeMs))) * 1000;
const seconds = (ms) => `${(ms / 1000).toFixed(2)} s`;
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// This site cannot send the headers that allow threads. sw.js adds them, and the page loads once more to get them.
if (!self.crossOriginIsolated && navigator.serviceWorker && !sessionStorage.getItem('reloaded')) {
  try {
    await navigator.serviceWorker.register('sw.js');
    await navigator.serviceWorker.ready;
    sessionStorage.setItem('reloaded', '1');
    location.reload();
    await new Promise(() => {});
  } catch {
    // No service worker here: the test runs with one thread and says so.
  }
}

// onnxruntime-web's own default: half the logical processors, at most 4, and one without cross-origin isolation.
const threads = self.crossOriginIsolated ? Math.min(4, Math.ceil((navigator.hardwareConcurrency || 1) / 2)) : 1;

$('model').textContent = CONFIG.model.id;
$('model').href = `https://huggingface.co/${CONFIG.model.id}`;
$('licence').textContent = CONFIG.model.licence;
$('model-size').textContent = CONFIG.model.megabytes;
$('download-size').textContent = CONFIG.downloadMegabytes;
$('prompt').textContent = CONFIG.prompt;
$('threads').textContent = plural(threads, 'thread')
  + (self.crossOriginIsolated ? '.' : ', because this page was opened without the headers that allow more.');
const rows = CONFIG.order.map((engine, i) => {
  const row = $('runs').insertRow();
  for (const text of [i + 1, CONFIG.engines[engine].name, '', '']) row.insertCell().textContent = text;
  return row;
});

// The library keeps its downloads in Cache Storage. Some private windows have none, and every run then downloads again.
try {
  await caches.open('transformers-cache');
} catch {
  const { model, order } = CONFIG;
  $('keep').textContent = 'This window does not let the page save files, as in some private windows, so each of the '
    + `${order.length} runs may download the model again: up to ${CONFIG.downloadMegabytes + (order.length - 1) * model.megabytes} MB in all.`;
  $('keep').className = 'bad';
}

// With ?auto in the address the test starts by itself and leaves its result as JSON in the title and in <pre id="result">.
const auto = new URLSearchParams(location.search).has('auto');
function report(result) {
  if (!auto) return;
  document.title = $('result').textContent = JSON.stringify(result);
  $('result').hidden = false;
}

function show(row, r) {
  row.cells[2].textContent = seconds(r.firstMs);
  row.cells[3].textContent = r.decoded > 0 ? perSecond([r]).toFixed(1) : '';
}

function run(engine, row, label) {
  const output = $(engine);
  let shown;
  const status = (text) => {
    if (text !== shown) $('status').textContent = `${label}: ${text}`;
    shown = text;
  };
  status('loading');
  output.textContent = '';
  const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
  let timer;
  return new Promise((resolve, reject) => {
    const waitFor = (what) => {
      clearTimeout(timer);
      timer = setTimeout(() => reject(new Error(`${what} did not arrive, with no progress for ${CONFIG.stallSeconds} seconds`)), CONFIG.stallSeconds * 1000);
    };
    waitFor('the library from cdn.jsdelivr.net');
    worker.onerror = (e) => reject(new Error(e.message || 'the worker did not start'));
    worker.onmessage = ({ data }) => {
      if (data.type === 'library') waitFor('the model from huggingface.co');
      if (data.type === 'loading') {
        waitFor(data.loaded < data.total ? 'the model from huggingface.co' : 'the engine files from cdn.jsdelivr.net');
        status(`loading, ${Math.round(data.loaded / 1e6)} of ${Math.round(data.total / 1e6)} MB`);
        $('progress').max = data.total;
        $('progress').value = data.loaded;
      }
      if (data.type === 'warmup') {
        clearTimeout(timer);
        status('warming up, not counted');
      }
      if (data.type === 'generating') status('generating');
      if (data.type === 'text') {
        output.append(data.text);
        show(row, data);
      }
      if (data.type === 'done') {
        show(row, data);
        resolve({ engine, ...data });
      }
      if (data.type === 'error') reject(new Error(data.message));
    };
    const { library, engines, model, prompt, warmupTokens, newTokens } = CONFIG;
    worker.postMessage({ library, files: engines[engine].files, model, prompt, warmupTokens, newTokens, threads });
  }).finally(() => {
    clearTimeout(timer);
    worker.terminate();
  });
}

function summarise(runs, wasHidden) {
  const of = (engine) => runs.filter((r) => r.engine === engine);
  const [stock, tolvi] = [perSecond(of('stock')), perSecond(of('tolvi'))];
  const first = (engine) => seconds(sum(of(engine).map((r) => r.firstMs)) / of(engine).length);
  const spread = Math.max(...['stock', 'tolvi'].map((engine) => {
    const rates = of(engine).map((r) => perSecond([r]));
    return Math.max(...rates) / Math.min(...rates) - 1;
  }));
  const same = runs.every((r) => r.tokens.join() === runs[0].tokens.join());

  $('same').textContent = same
    ? `Same tokens: all ${runs.length} runs gave the same ${runs[0].tokens.length} token ids, in the same order.`
    : 'Different tokens: the runs did not all give the same token ids. That should not happen. Please report it.';
  $('same').className = same ? '' : 'bad';
  $('speed').textContent = `After the first token, on this computer with ${plural(runs[0].threads, 'thread')}: `
    + `${stock.toFixed(1)} tokens per second with the stock files, ${tolvi.toFixed(1)} with tolvi. `
    + `That is ${(tolvi / stock).toFixed(1)} times the stock speed.`;
  $('first').textContent = `Time to first token, on average: ${first('stock')} stock, ${first('tolvi')} tolvi. `
    + 'tolvi is not meant to change this one.';
  $('noise').textContent = `Two runs with the same files differed by up to ${Math.round(spread * 100)}% in speed.`
    + (wasHidden ? ' This page was in the background for part of the test, so the speeds may be wrong.' : '');
  const wasm = (engine) => of(engine)[0].wasm;
  const equal = wasm('stock') === wasm('tolvi');
  $('files').textContent = wasm('stock') && wasm('tolvi')
    ? `SHA-256 of the .wasm file each side was given: ${wasm('stock').slice(0, 12)} stock, ${wasm('tolvi').slice(0, 12)} tolvi. `
      + (equal ? 'They are equal: both sides ran the same engine, so this comparison means nothing. Please report it.' : 'They differ, as they should.')
    : 'The page could not read the .wasm files the two sides were given, so it cannot show that they differ.';
  $('files').className = equal ? 'bad' : '';
  $('summary').hidden = false;
  return {
    sameTokens: same, stockPerSecond: stock, tolviPerSecond: tolvi, ratio: tolvi / stock, spread, wasHidden,
    stockWasm: wasm('stock'), tolviWasm: wasm('tolvi'), runs,
  };
}

async function start() {
  let wasHidden = document.hidden;
  const watch = () => { wasHidden ||= document.hidden; };
  document.addEventListener('visibilitychange', watch);
  $('start').disabled = true;
  $('summary').hidden = true;
  $('progress').hidden = false;
  for (const row of rows) row.cells[2].textContent = row.cells[3].textContent = '';
  const runs = [];
  try {
    for (const [i, engine] of CONFIG.order.entries()) {
      runs.push(await run(engine, rows[i], `Run ${i + 1} of ${rows.length}, ${CONFIG.engines[engine].name}`));
    }
    const result = summarise(runs, wasHidden);
    $('status').textContent = 'Done.';
    report(result);
  } catch (error) {
    $('status').textContent = `Run ${runs.length + 1} stopped: ${error.message}. `
      + 'The usual causes are a blocked download and too little memory.';
    report({ error: $('status').textContent, runs });
  }
  document.removeEventListener('visibilitychange', watch);
  $('progress').hidden = true;
  $('start').textContent = 'Run again';
  $('start').disabled = false;
}

$('start').onclick = start;
if (WebAssembly.validate(SIMD)) {
  $('start').disabled = false;
  if (auto) start();
} else {
  $('status').textContent = 'This browser has no WebAssembly SIMD. Both engines need it, so the test cannot run here.';
  report({ error: $('status').textContent });
}
