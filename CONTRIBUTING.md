# Contributing

## Sets

A set is one change to ONNX Runtime. Its folder holds `set.json` and one folder per upstream version it supports:

```
sets/q4-matmul/
  set.json                  description, tier, mirrors
  <version>/
    files.json              patches, added files, tests, models
    matmul-nbits-q4.patch   applied to the upstream tree with git apply
    q4_math.h               added at the path files.json gives
    q4_test.cc              the C++ test
    models.mjs              the model generator
    models.sha256           the generator's manifest
```

The mirrors are the upstream files whose code the set reproduces or depends on. `tools/upstream.mjs --try` flags the set when any of them changes, even if its patch still applies.

The tier is `exact` or `fast`. The tools apply, test and check only `exact` sets: a build applies every exact set with a folder for the version, `--tests` runs their C++ tests, and `tools/exact.mjs` runs their models. A `fast` set is applied only when named (`node tools/apply.mjs <tree> <version> --sets <name>`) and is still reported by `tools/upstream.mjs`. No `fast` set exists today.

An exact set ships:

- `set.json` with `"tier": "exact"` and its mirrors.
- Its patches and added files, listed in `files.json`. An added file must not exist upstream.
- A C++ test, compiled with the engine build tree's flags, linked against that tree's MLAS and run under Node in the build container. It compares the set's arithmetic with MLAS bit for bit, exits non-zero on any difference, and shows it can fail: a deliberately wrong version (a different K block, say) must be reported as different.
- A model generator and its manifest. The generator runs as `node models.mjs <folder>` and writes its vectors with `vectors()` from `tools/onnx.mjs`: per vector, the model the engine runs and, when stock needs another, the reference stock runs. A `control` vector must differ from stock. A `probe` vector names the path the probe build (the simd engine compiled with `KERNEL_PROBE`) must take; `tools/exact.mjs` recognises only the `q4 fast path` error today. The manifest is `sha256sum` output for the generator's folder.

## Adding a set

Copy the layout of `sets/q4-matmul/` and work in this order.

1. The C++ test, with its wrong version: `node tools/build.mjs <version> --tests`.
2. The models and their manifest:
   ```sh
   node sets/<name>/<version>/models.mjs dist/models-<name>
   (cd dist/models-<name> && sha256sum -t *) > sets/<name>/<version>/models.sha256
   ```
3. The sessions: `node tools/build.mjs <version> --stock`, then `--probe`, then `node tools/exact.mjs <version>`, which generates the models again in the build container and fails if they are not the manifest's.

## A new upstream version

```sh
node tools/upstream.mjs             # is npm's onnxruntime-web newer than the newest target?
node tools/upstream.mjs --try <tag> # does each set apply at <tag>, and did its mirrors change?
```

They need `npm`, `git` and a signed-in `gh`, and only report: they always exit 0. Add `targets/<version>.json`, copied from the newest target with every version, commit and digest updated. Each set that should be in the new build needs a `<version>/` folder: a set reported `ok` can be copied unchanged; a set reported `review` needs its patch and the code it mirrors read again against the new tag first. Then build, pin and check it as below.

## Flow

Work on a branch and open a pull request. CI runs only `npm test`, which also refuses version numbers and commit ids outside `targets/` and `pins/` (the few exceptions are named in `test/clean.test.mjs`). Builds and `tools/exact.mjs` are run locally. A change to the engine's bytes updates `pins/<version>.json` once two builds agree, the second from a clean checkout:

```sh
node tools/build.mjs <version> --tests          # writes the new hashes into pins/<version>.json
node tools/build.mjs <version> --clean --check  # must give the same bytes
node tools/exact.mjs <version>
npm test
```

## Commit messages

One plain sentence saying what was chosen and over what, as in `git log`:

```
Unpack 4-bit weights one tile at a time instead of the whole matrix on every call
```
