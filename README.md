# onnx-runtime

ONNX Runtime Web built from a pinned upstream release with sets of CPU (WebAssembly) kernel changes applied, each proven to give stock's output bits.

A set is one change to ONNX Runtime, kept in `sets/<name>/` as patches and added files for each supported upstream version. There are two:

- `q4-matmul` changes `MatMulNBits` with 4-bit weights, block size 32, no zero points or `g_idx`, one batch, M from 1 to 16, N a multiple of 16 and greater than M, and K a multiple of 32. It unpacks one 16-column tile of weights per K block instead of the whole weight matrix on every call. Every other shape runs stock code.
- `lm-head` adds two operators in the `com.microsoft` domain. `LmHeadF32` gives the bits of `FusedMatMul(transB=1)` with a constant B, reading B in place instead of a pre-packed copy. `LmHeadU8` gives the bits of `DequantizeLinear` then `MatMul` over an 8-bit table supplied at run time; where its own order would differ from MLAS's for the shape and thread count, it dequantizes the table and calls MLAS as stock does. Models that do not use them are not affected.

## What exact means

Every output element has the same 32 bits as stock gives for the same computation (for the `lm-head` operators, the stock graph each one replaces). The one exception: a NaN result may differ from stock's in payload or sign. Three checks prove it:

1. Kernels: each set's C++ test, built against each engine build's own MLAS (ONNX Runtime's math library), compares the set's arithmetic with MLAS bit for bit and must report a deliberately wrong version as different.
2. Sessions: `tools/exact.mjs` runs each set's generated models on stock and on the engine at 1, 4 and 6 threads, on the simd and relaxed SIMD builds, with graph optimization `all` and `disabled`, and requires the same output bytes; control models must differ.
3. Bytes: builds run in a pinned container and reproduce byte for byte; `pins/` holds the SHA-256 of every stock and engine file, and `tools/exact.mjs` refuses stock or engine files with other bytes.

## Build and verify

Needs Docker and Node 24 or later. `<version>` is the name of a file in `targets/` without `.json`; that file pins the upstream commit, Emscripten SDK, container image and build tools. Supported upstream versions are the files in `targets/`; today there is one.

```sh
node tools/build.mjs <version> --stock   # stock ONNX Runtime, into dist/<version>/stock/
node tools/build.mjs <version> --tests   # the engine, into dist/<version>/, then each set's C++ test
node tools/build.mjs <version> --probe   # the probe build, into dist/<version>/probe/
node tools/build.mjs <version> --check   # build again and compare with pins/<version>.json
node tools/exact.mjs <version>           # whole sessions, stock against engine
npm test                                 # the tools' own tests, without Docker
```

A build without `--check` writes the hashes of what it built into `pins/<version>.json`. `--clean` starts from a fresh checkout of the upstream source, and `--variant simd` or `--variant relaxed` builds only one of the two. The probe build is the simd engine compiled with `KERNEL_PROBE`, which makes the changed `q4-matmul` path throw instead of compute, so `tools/exact.mjs` can check which shapes take it. `tools/exact.mjs` needs the stock, engine and probe builds, and installs `onnxruntime-web` from npm into `dist/` the first time.

## Using the builds

Each version gives two builds: `wasm-simd/` (`ort-wasm-simd-threaded.mjs` and `.wasm`) and `wasm-relaxed/`, built with relaxed SIMD (`ort-wasm-relaxedsimd-threaded.mjs` and `.wasm`). Load them with `onnxruntime-web` of the same version through `env.wasm.wasmPaths`. `src/pick.mjs` chooses between them: the relaxed files when the browser validates relaxed SIMD and reports an x86 processor, the simd files otherwise.

```js
import { pick } from './src/pick.mjs';
ort.env.wasm.wasmPaths = (await pick('/engine')).wasmPaths; // /engine holds wasm-simd/ and wasm-relaxed/
```

## Status

- Not packaged for npm.
- `LmHeadF32` and `LmHeadU8` run only in a model that uses them; this repository has no converter that writes one.
- Tested in Node only, not in browsers.
- Only the WebAssembly CPU build is made; the WebGPU build is not.

To add a set or an upstream version, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT, in `LICENSE`. ONNX Runtime's licence and third-party notices are in `THIRD-PARTY-NOTICES.txt`.
