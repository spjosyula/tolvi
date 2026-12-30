// One run of one engine. onnxruntime-web sets up its WebAssembly module once per context, so every run gets a new worker.
const post = (type, data) => self.postMessage({ type, ...data });
const sha256 = async (bytes) => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (b) => b.toString(16).padStart(2, '0')).join('');

self.onmessage = async ({ data: job }) => {
  try {
    const { env, pipeline, TextStreamer } = await import(job.library);
    post('library');
    const { wasm } = env.backends.onnx;
    wasm.wasmPaths = {
      mjs: `${job.files}ort-wasm-simd-threaded.mjs`,
      wasm: `${job.files}ort-wasm-simd-threaded.wasm`,
    };
    wasm.numThreads = job.threads;

    const generator = await pipeline('text-generation', job.model.id, {
      revision: job.model.revision,
      dtype: job.model.dtype,
      device: 'wasm',
      progress_callback: (p) => p.status === 'progress_total' && post('loading', { loaded: p.loaded, total: p.total }),
    });
    const messages = [{ role: 'user', content: job.prompt }];
    const generate = (options) => generator(messages, { do_sample: false, ...options });

    // Not counted: the browser is still compiling the engine during the first tokens.
    post('warmup');
    await generate({ max_new_tokens: job.warmupTokens });

    const tokens = [];
    const times = [];
    const timing = () => ({ firstMs: times[0] - start, decodeMs: times.at(-1) - times[0], decoded: tokens.length - 1 });
    const streamer = new TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      token_callback_function: ([token]) => {
        times.push(performance.now());
        tokens.push(Number(token));
      },
      callback_function: (text) => post('text', { text, ...timing() }),
    });
    post('generating');
    const start = performance.now();
    await generate({ max_new_tokens: job.newTokens, streamer });
    // The library puts the .wasm bytes it fetched in wasmBinary. Without Cache Storage it leaves the fetching to onnxruntime-web.
    const hash = wasm.wasmBinary ? await sha256(wasm.wasmBinary) : null;
    // The library sets numThreads to 1 when it cannot use more.
    post('done', { ...timing(), tokens, threads: wasm.numThreads, wasm: hash });
  } catch (error) {
    post('error', { message: String(error?.message ?? error) });
  }
};
