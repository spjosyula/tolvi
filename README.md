# tolvi

Two files that replace the ones `onnxruntime-web` 1.31.1 loads. Text generation with 4-bit and 8-bit models runs faster on the CPU, and the output bits stay the same.

It comes from [Ratproof](https://ratproof.app), a transcription app that runs in the browser.

## Use

```sh
npm install tolvi
```

Copy the two files in `node_modules/tolvi/dist/1.31.1/wasm-simd/` to your site, here to `/engine/`, and set both paths before the first session:

```js
import { env } from '@huggingface/transformers';

const version = env.backends.onnx.versions.web;
if (version !== '1.31.1') console.warn(`tolvi is made for onnxruntime-web 1.31.1, not ${version}`);

env.backends.onnx.wasm.wasmPaths = {
  mjs:  '/engine/ort-wasm-simd-threaded.mjs',
  wasm: '/engine/ort-wasm-simd-threaded.wasm',
};
```

To try it without installing, put `https://cdn.jsdelivr.net/npm/tolvi@0.2/dist/1.31.1/wasm-simd/` in place of `/engine/`. Checked with transformers.js; for a real site, copy the files.

With `onnxruntime-web` alone, check `ort.env.versions.web` and set the same object on `ort.env.wasm.wasmPaths`.

- Made for `onnxruntime-web` 1.31.1; only the check above reports another version. `npm ls onnxruntime-web` shows it. transformers.js 4.4 brings it.
- transformers.js 4.3 brings an older build. There, three models gave the same tokens with these files as with its own, but not the same bits: that older build's own output differs from 1.31.1.
- CPU only; see With WebGPU. WebNN does not work with these files.
- Threads need a cross-origin isolated page (COOP and COEP headers).

### With WebGPU

These files have no WebGPU in them. With the paths set, a model on `webgpu` alone fails to load, and one with a CPU fallback (`device: 'auto'`, or `['webgpu', 'wasm']` in `onnxruntime-web`) runs on the CPU with only a console warning. If your app uses WebGPU when the browser has it, put this in place of the assignment above, so the paths are set only when it has not:

```js
const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
if (!adapter) {
  env.backends.onnx.wasm.wasmPaths = {
    mjs:  '/engine/ort-wasm-simd-threaded.mjs',
    wasm: '/engine/ort-wasm-simd-threaded.wasm',
  };
}
const device = adapter ? 'webgpu' : 'wasm';
```

Pass `device` to `pipeline()` or `from_pretrained()`. A page or worker loads one engine. If it starts on WebGPU and falls back to the CPU later, it runs without these files.

## Measured

Time per generated token against the files in the `onnxruntime-web` package, same model file, same tokens out.

| Model | File | Time per token, as a fraction of npm's | Tokens per second, npm | tolvi |
|---|---|---|---|---|
| `onnx-community/gemma-3-270m-it-ONNX` | `model_quantized.onnx`, 8-bit | 0.184 (0.180 to 0.187) | 2.68 | 14.44 |
| `onnx-community/gemma-3-270m-it-ONNX` | `model_q4.onnx`, 4-bit | 0.144 (0.142 to 0.149) | 4.79 | 33.13 |
| `onnx-community/LFM2-350M-ONNX` | `model_quantized.onnx`, 8-bit | 0.163 (0.161 to 0.164) | 4.43 | 27.27 |
| `onnx-community/LFM2-350M-ONNX` | `model_q4.onnx`, 4-bit | 0.137 (0.136 to 0.139) | 3.65 | 26.70 |

Median of 34 rounds with its 95% interval, the published files, a pre-release of transformers.js 4.4, Chrome 159 on one laptop (Core Ultra 7 165H), 4 threads, 128 new tokens. npm's files are the plain `ort-wasm-simd-threaded` pair, not the asyncify pair transformers.js loads by default. Rounds in which the laptop ran below its full speed were left out (9 of 111).

- The gain is in token-by-token generation: `MatMulNBits` calls of at most 16 rows. A prompt pass or an encoder with more rows runs stock code, so the first token gains much less, or nothing.
- A file gains if it has `MatMulNBits` nodes, or an 8-bit vocabulary table read through `DequantizeLinear` into `MatMul`. Files that use `MatMulInteger` instead gain nothing.
- The gemma-3-270m 8-bit row was timed on an earlier build with the same kernel code, not on the published files, in 11 or 12 rounds.
- On gemma-3-270m, `model_q4.onnx`, with 4 threads, the first token of a 138-token prompt after a warm-up took 1.008 (1.003 to 1.012) of npm's time.

Published 8-bit decoders, with no conversion. Time of one decoder step for a later token, against npm's files, same model file, same output bytes.

| Model | File | 1 thread | 4 threads |
|---|---|---|---|
| `onnx-community/whisper-tiny.en` | `decoder_model_merged_quantized.onnx` | 0.599 (0.596 to 0.606) | 0.441 (0.432 to 0.450) |
| `onnx-community/whisper-base` | same | 0.698 (0.695 to 0.702) | 0.526 (0.519 to 0.531) |
| `onnx-community/whisper-small` | same | 0.827 (0.823 to 0.834) | 0.671 (0.670 to 0.677) |
| `onnx-community/whisper-large-v3-turbo` | same | 0.678 (0.672 to 0.681) | 0.452 (0.450 to 0.453) |
| `onnx-community/moonshine-base-ONNX` | same | 0.696 (0.688 to 0.699) | 0.582 (0.577 to 0.587) |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `model_quantized.onnx` | 0.718 (0.712 to 0.727) | 0.526 (0.523 to 0.529) |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | same | 0.800 (0.786 to 0.805) | 0.592 (0.589 to 0.598) |
| `onnx-community/Qwen2.5-0.5B-Instruct` | same | 0.693 (0.686 to 0.698) | 0.429 (0.428 to 0.443) |
| `onnx-community/Qwen3-0.6B-ONNX` | same | 0.751 (0.743 to 0.756) | 0.463 (0.457 to 0.466) |

Median of 9 to 17 rounds with its sign-test interval, `onnxruntime-web` alone, Chrome 159 on the same laptop. The decoder step only, with a short context and a made-up encoder output. Rounds in which the laptop ran below its full speed were left out.

A whole Whisper transcription through transformers.js 4.4, 8-bit encoder and decoder, same text out. Time of one call, against npm's files.

| Model | 1 thread, 6 s clip | 1 thread, 29 s clip | 4 threads, 6 s clip | 4 threads, 29 s clip |
|---|---|---|---|---|
| `onnx-community/whisper-tiny.en` | 0.895 (0.885 to 0.901) | 0.765 (0.761 to 0.774) | 0.763 (0.757 to 0.775) | 0.592 (0.583 to 0.605) |
| `onnx-community/whisper-base` | 0.940 (0.937 to 0.952) | 0.865 (0.862 to 0.876) | 0.839 (0.800 to 0.884) | 0.677 (0.658 to 0.706) |
| `onnx-community/whisper-small` | 0.976 (0.968 to 0.978) | 0.932 (0.926 to 0.934) | 0.954 (0.866 to 0.985) | 0.837 (0.735 to 0.868) |

Median of 7 to 16 rounds, two LibriSpeech clips (CC BY 4.0), greedy, no timestamps, on the main thread. The encoder runs stock code, so the gain grows with the length of the text.

- Starting a session took 1.01 to 1.08 of npm's time. Start plus the first step took 0.88 to 1.02.
- At 1 thread, after the first tokens, the heap was smaller on six of the nine models (Qwen3: 1743 MiB against 2102), larger on the two SmolLM2 models (360M: 941 against 851) and the same on large-v3-turbo.
- Nothing on these models was slower. Of seven small made-up layers, one (768 to 320, 8 rows, 4 threads) read 1.06 (0.97 to 1.10) of npm's time.
- All of this is one laptop and one browser. Other processors and browsers are not measured yet.

## What changes

Each change is a set in `sets/<name>/`; its `set.json` has the details.

- `q4-matmul`: `MatMulNBits` unpacks 4-bit and 8-bit weights one small block at a time, instead of the whole matrix on every call.
- `lm-head`: three operators in this project's own domain, `tolvi`, that multiply against a vocabulary table in place. When a session starts, the engine replaces each `DequantizeLinear` of a constant 8-bit table followed by `MatMul` with one of them, so published 8-bit decoders need no conversion.

## What exact means

Every output element has the same 32 bits as the same source built without the changes, on the same machine. The one exception is a NaN's payload or sign. Three checks:

1. Arithmetic: each set's C++ test compares its code with ONNX Runtime's math library, bit for bit.
2. Sessions: `tools/exact.mjs` runs each set's models with and without the changes at 1, 4 and 6 threads and requires the same output bytes.
3. Bytes: two clean builds gave the same files, and `pins/1.31.1.json` holds their SHA-256.

## Build and verify

Needs an x86-64 machine with Docker, and Node 26. Each build takes a long time.

```sh
node tools/build.mjs 1.31.1 --stock --check   # without the changes, compared with pins/
node tools/build.mjs 1.31.1 --tests --check   # with the changes, then each set's C++ test, compared with pins/
node tools/build.mjs 1.31.1 --probe           # a build that exact.mjs uses to see which models take the changed path
node tools/exact.mjs 1.31.1                   # whole sessions, with against without
npm test                                      # the tools' own tests, no Docker
```

The two files land in `dist/1.31.1/wasm-simd/`.

The same bits can be checked in a browser without Docker or a build, with Node 26 and Chrome (set `CHROME_PATH` if it is not found):

```sh
node tools/browser.mjs 1.31.1                 # one 4-bit model, about 230 MB to download
node tools/browser.mjs 1.31.1 --all           # also the four files under Measured, about 1.9 GB in all
```

It generates text in headless Chrome with these files and with npm's, at 4 threads and at 1, and requires the same tokens and the same bytes in every output tensor. Without a build it takes these files from npm. Models come from Hugging Face, each under its own licence.

To report a problem or add a set, see [CONTRIBUTING.md](CONTRIBUTING.md).

## AI use

Written with the help of Claude, Anthropic's AI model. What is merged is decided by the checks above.

## Licence

MIT. ONNX Runtime's licence and notices are in `THIRD-PARTY-NOTICES.txt`.
