# tolvi

ONNX Runtime Web 1.31.1, rebuilt with changes to its CPU (WebAssembly) kernels. The output bits are the same as the stock build's. It is two files that replace the ones `onnxruntime-web` loads.

On the two language models timed below, a generated token took 0.14 to 0.18 of the time it took with the files in the `onnxruntime-web` package.

Stock means the same source built here without the changes, not the files in the `onnxruntime-web` package. Engine means the two files built with the changes.

## Use

```sh
npm install tolvi
```

Copy the two files in `node_modules/tolvi/dist/1.31.1/wasm-simd/` to your site, here to `/engine/`. A build (see Build and verify) gives the same two files in `dist/1.31.1/wasm-simd/`.

Set both paths before the first session; with `wasm` alone the library can pair its own `.mjs` with this wasm. With transformers.js:

```js
import { env } from '@huggingface/transformers';

env.backends.onnx.wasm.wasmPaths = {
  mjs:  '/engine/ort-wasm-simd-threaded.mjs',
  wasm: '/engine/ort-wasm-simd-threaded.wasm',
};
```

With `onnxruntime-web`, set the same object on `ort.env.wasm.wasmPaths`.

- The files are built for `onnxruntime-web` 1.31.1. With another version they may fail to start or misbehave, and nothing detects the mismatch. transformers.js brings its own version, which `npm ls onnxruntime-web` shows; today only its `next` release brings 1.31.1.
- CPU only: `device: 'webgpu'` and the WebGPU and WebNN providers do not work with these files.
- Threads need a cross-origin isolated page (COOP and COEP headers); without one the library uses 1 thread.
- Use full URLs if the library itself is loaded from another origin; a relative path may be resolved against the library's URL, not the page's.
- transformers.js caches these two files in the browser by URL, so use a new folder when you upgrade.
- A bundler may still copy the library's own wasm into the build.

To check the files, compare their SHA-256 with the `engine` hashes in this repo's `pins/1.31.1.json`; letter case does not matter. From the folder that holds `dist/`:

```sh
sha256sum dist/1.31.1/wasm-simd/*       # Linux
shasum -a 256 dist/1.31.1/wasm-simd/*   # macOS
Get-FileHash dist/1.31.1/wasm-simd/*    # PowerShell
```

## Measured

Time per generated token, these changes against the files in the `onnxruntime-web` 1.31.1 package, on the same model file. The tokens were the same in every round.

| Model | File | Time per token, as a fraction of npm's | Tokens per second, npm | with the changes |
|---|---|---|---|---|
| `onnx-community/gemma-3-270m-it-ONNX` | `model_quantized.onnx`, 8-bit | 0.184 (0.180 to 0.187) | 2.68 | 14.44 |
| `onnx-community/gemma-3-270m-it-ONNX` | `model_q4.onnx`, 4-bit | 0.149 (0.137 to 0.154) | 2.26 | 15.01 |
| `onnx-community/LFM2-350M-ONNX` | `model_quantized.onnx`, 8-bit | 0.164 (0.163 to 0.175) | 4.46 | 27.25 |
| `onnx-community/LFM2-350M-ONNX` | `model_q4.onnx`, 4-bit | 0.138 (0.137 to 0.140) | 3.65 | 26.39 |

How it was timed:

- Median of 11 rounds (gemma) or 12 (LFM2), with its 95% interval.
- Chrome 159 headless on one laptop (Core Ultra 7 165H, Windows 11), 4 threads.
- A prompt of 23 tokens (gemma) or 27 (LFM2), 128 new tokens, the second reply on a loaded model.
- The library was the `latest` release of transformers.js, whose own `onnxruntime-web` is a development build from before 1.31.1; both sides had their two files replaced.
- The machine ran at two speeds during these runs, about a factor of two apart, cause not found. Compare tokens per second only within a model.

What to know when reading it:

- At 1 thread the 8-bit ratios were 0.169 (gemma) and 0.179 (LFM2).
- The changed path runs only in `MatMulNBits` calls of at most 16 rows, as in token-by-token generation. A prompt pass or an encoder with more rows runs stock code, and so does a model with no `MatMulNBits` node. Many 8-bit files made for transformers.js use `MatMulInteger` instead.
- The time to the first token of a reply is therefore not expected to fall, and on gemma it did not.
- The heap after the reply was the same on gemma. On LFM2 it was 0.655 of npm's on the 8-bit file and 0.490 on the 4-bit file.
- The comparison is with the same quantized file. An fp32 file can be faster than either: on gemma it was, on the npm files, in the one round timed, with 2.6 times the heap.
- The pinned files were not timed themselves. The 8-bit rows come from a build whose `q4-matmul` source differs from this release's only in comments, the 4-bit rows from the build before the 8-bit path was added.

## What changes

Each change is called a set and lives in `sets/<name>/`.

- `q4-matmul`: `MatMulNBits` unpacks 4-bit and 8-bit weights one 16-column tile (a small block of the matrix) at a time, instead of the whole matrix on every call. It applies only to 4-bit and 8-bit weights with block size 32, uint8 zero points or none, and no `g_idx`, at the shapes its patch lists; everything else runs stock code.
- `lm-head`: three operators, `LmHeadF32`, `LmHeadF16` and `LmHeadU8`, in this project's own domain, `tolvi` (version 1). Only models that use them are affected.
  - Each multiplies against a vocabulary table in place, instead of a packed, widened or dequantized copy.
  - `LmHeadF16` keeps an fp16 table in fp16 and widens each value in registers.
  - `LmHeadU8` equals stock only against a table supplied at run time (see its `set.json`). For some small tables, depending on the thread count, it dequantizes the table for the call, as stock does.

The stock graph each operator equals is in the set's `set.json`.

## What exact means

The engine gives every output element the same 32 bits as stock on the same machine. The one exception: a NaN may differ in payload or sign. It is checked three ways:

1. Arithmetic: each set's C++ test compares its code with MLAS, ONNX Runtime's math library, bit for bit.
2. Sessions: `tools/exact.mjs` runs each set's models on stock and on the engine at 1, 4 and 6 threads and requires the same output bytes.
3. Bytes: two clean builds on one x86-64 machine gave the same bytes, and `pins/1.31.1.json` holds the SHA-256 of the stock and engine files.

At the shapes `q4-matmul` changes, stock allocates the whole unpacked matrix and throws if that fails; the engine allocates only its tiles, so it may succeed there.

## Build and verify

Needs an x86-64 machine with Docker, and Node 26. Run these from a checkout of the repo. Each build takes a long time and keeps its state in a Docker volume.

```sh
node tools/build.mjs 1.31.1 --stock --check   # stock ONNX Runtime, compared with pins/
node tools/build.mjs 1.31.1 --tests --check   # the engine, then each set's C++ test, compared with pins/
node tools/build.mjs 1.31.1 --probe           # a build where the changed q4-matmul path throws; exact.mjs uses it to see which models take it
node tools/exact.mjs 1.31.1                   # whole sessions, stock against engine; needs Docker and fetches onnxruntime-web from npm
npm test                                      # the tools' own tests, no Docker
```

Builds land in `dist/1.31.1/`; the engine is in `wasm-simd/`.

## Status

- No converter here writes a model that uses `LmHeadF32`, `LmHeadF16` or `LmHeadU8`.
- The repo's checks run in Node; it has no browser test yet.
- The timings above were made with a script that is not in this repo.

## Contributing

To report a problem, add a set or carry a set to a new upstream version, see [CONTRIBUTING.md](CONTRIBUTING.md).

## AI use

Written with the help of Claude, Anthropic's AI model. What is merged is decided by the checks above.

## Licence

MIT. ONNX Runtime's licence and notices are in `THIRD-PARTY-NOTICES.txt`.
