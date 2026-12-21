# onnx-runtime

ONNX Runtime Web 1.31.1, rebuilt with CPU (WebAssembly) kernel changes that give the same output bits as the stock build.

## What changes

Each change is a set, kept in `sets/<name>/`.

- `q4-matmul`: `MatMulNBits` unpacks 4-bit weights one tile at a time instead of the whole matrix on every call. It applies only to 4-bit weights with block size 32 and no zero points, at the shapes its patch lists; everything else runs stock code.
- `lm-head`: two operators in the `com.microsoft` domain, `LmHeadF32` and `LmHeadU8`, multiply against a vocabulary table in place instead of a packed or dequantized copy. Only models that use them are affected.

The stock graph each operator equals is in the set's `set.json`.

## What exact means

Every output element has the same 32 bits as stock gives. The one exception: a NaN may differ in payload or sign. It is checked three ways:

1. Arithmetic: each set's C++ test compares its code with MLAS, ONNX Runtime's math library, bit for bit.
2. Sessions: `tools/exact.mjs` runs each set's models on stock and on the engine at 1, 4 and 6 threads and requires the same output bytes.
3. Bytes: builds reproduce byte for byte, and `pins/` holds the SHA-256 of every file.

## Build and verify

Needs Docker and Node 24 or later.

```sh
node tools/build.mjs 1.31.1 --stock   # stock ONNX Runtime
node tools/build.mjs 1.31.1 --tests   # the engine, then each set's C++ test
node tools/build.mjs 1.31.1 --probe   # a build that reports which path a model takes
node tools/build.mjs 1.31.1 --check   # build again and compare with pins/
node tools/exact.mjs 1.31.1           # whole sessions, stock against engine
npm test                              # the tools' own tests, no Docker
```

Builds land in `dist/1.31.1/`.

## Use

A build gives two folders, `wasm-simd/` and `wasm-relaxed/` (relaxed SIMD). Load either with `onnxruntime-web` 1.31.1. `pick()` chooses relaxed SIMD on x86 browsers that support it and simd everywhere else:

```js
import { pick } from './src/pick.mjs';
ort.env.wasm.wasmPaths = (await pick('/engine')).wasmPaths; // /engine holds both folders
```

## Status

- Not on npm.
- No converter here writes a model that uses `LmHeadF32` or `LmHeadU8`.
- Tested in Node, not yet in browsers.
- WebAssembly CPU only; no WebGPU build.

## Licence

MIT. ONNX Runtime's licence and notices are in `THIRD-PARTY-NOTICES.txt`. To add a set or a new upstream version, see [CONTRIBUTING.md](CONTRIBUTING.md).
