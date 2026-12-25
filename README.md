# tolvi

ONNX Runtime Web 1.31.1, rebuilt with CPU (WebAssembly) kernel changes that give the same output bits as the stock build. Stock here means the same source built here without the changes, not the files in the `onnxruntime-web` package.

## What changes

Each change is a set, kept in `sets/<name>/`.

- `q4-matmul`: `MatMulNBits` unpacks 4-bit and 8-bit weights one tile at a time instead of the whole matrix on every call. It applies only to 4-bit and 8-bit weights with block size 32, uint8 zero points or none, and no `g_idx`, at the shapes its patch lists; everything else runs stock code.
- `lm-head`: three operators in this project's own domain, `tolvi` (version 1), `LmHeadF32`, `LmHeadF16` and `LmHeadU8`, multiply against a vocabulary table in place instead of a packed, widened or dequantized copy; `LmHeadF16` keeps an fp16 table in fp16 and widens each value in registers. `LmHeadU8` equals stock only against a table supplied at run time (see its `set.json`), and for some small tables, depending on the thread count, it dequantizes the table for the call, as stock does. Only models that use them are affected.

The stock graph each operator equals is in the set's `set.json`.

## What exact means

The engine gives every output element the same 32 bits as stock on the same machine. The one exception: a NaN may differ in payload or sign. It is checked three ways:

1. Arithmetic: each set's C++ test compares its code with MLAS, ONNX Runtime's math library, bit for bit.
2. Sessions: `tools/exact.mjs` runs each set's models on stock and on the engine at 1, 4 and 6 threads and requires the same output bytes.
3. Bytes: two clean builds on one x86-64 machine gave the same bytes, and `pins/` holds the SHA-256 of every file.

At the shapes `q4-matmul` changes, stock allocates the whole unpacked matrix and throws if that fails; the engine allocates only its tiles, so it may succeed there.

## Build and verify

Needs an x86-64 machine with Docker, and Node 24 or later. Run these from a checkout of the repo. Each build takes a long time and keeps its state in a Docker volume.

```sh
node tools/build.mjs 1.31.1 --stock --check   # stock ONNX Runtime, compared with pins/
node tools/build.mjs 1.31.1 --tests --check   # the engine, then each set's C++ test, compared with pins/
node tools/build.mjs 1.31.1 --probe           # a build where the changed q4-matmul path throws; exact.mjs uses it to see which models take it
node tools/exact.mjs 1.31.1                   # whole sessions, stock against engine
npm test                                      # the tools' own tests, no Docker
```

Builds land in `dist/1.31.1/`; the engine is in `wasm-simd/`.

## Use

Not on npm yet. Until it is, build the engine as above and copy the two files in `dist/1.31.1/wasm-simd/` to your site, here to `/engine/`.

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

To check the files, compare their SHA-256 with the `engine` hashes in `pins/1.31.1.json`; letter case does not matter:

```sh
sha256sum dist/1.31.1/wasm-simd/*       # Linux
shasum -a 256 dist/1.31.1/wasm-simd/*   # macOS
Get-FileHash dist/1.31.1/wasm-simd/*    # PowerShell
```

## Status

- No converter here writes a model that uses `LmHeadF32`, `LmHeadF16` or `LmHeadU8`.
- The repo's checks run in Node; it has no browser test yet.

## Licence

MIT. ONNX Runtime's licence and notices are in `THIRD-PARTY-NOTICES.txt`. To add a set or a new upstream version, see [CONTRIBUTING.md](CONTRIBUTING.md).
