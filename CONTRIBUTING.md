# Contributing

## A set

A set is one change to ONNX Runtime:

```
sets/q4-matmul/
  set.json                  description, tier, mirrors
  <version>/
    files.json              patches, added files, tests, models
    matmul-nbits-q4.patch
    q4_math.h               an added file
    q4_test.cc              the C++ test
    models.mjs              the model generator
    models.sha256           what the generator must write
```

- `mirrors` are the upstream files whose arithmetic the set reproduces. A change to any of them flags the set for review.
- `tier` is `exact` or `fast`. Builds, tests and checks cover only `exact` sets. No `fast` set exists yet.

An exact set must ship:

- a C++ test that compares its arithmetic with MLAS bit for bit, and reports a deliberately wrong version as different;
- a model generator whose models run on stock and on the engine, with one control model that must differ.

## Adding a set

Copy the layout of `sets/q4-matmul/`, then in this order:

```sh
node tools/build.mjs <version> --tests                  # 1. the C++ test
node sets/<name>/<version>/models.mjs dist/models-<name>   # 2. the models
(cd dist/models-<name> && sha256sum -t *) > sets/<name>/<version>/models.sha256
node tools/build.mjs <version> --stock                  # 3. the sessions
node tools/build.mjs <version> --probe
node tools/exact.mjs <version>
```

## A new upstream version

```sh
node tools/upstream.mjs               # is there a newer onnxruntime-web?
node tools/upstream.mjs --try <tag>   # does each set still apply, and did its mirrors change?
```

Add `targets/<version>.json` and a `<version>/` folder in each set. A set reported `ok` can be copied unchanged; one reported `review` needs its patch read against the new code first.

## Pull requests

Work on a branch and open a pull request. CI runs `npm test`; builds and `tools/exact.mjs` are run locally. If the engine's bytes change, update `pins/` once two builds agree:

```sh
node tools/build.mjs <version> --tests           # writes the new hashes
node tools/build.mjs <version> --clean --check   # must give the same bytes
node tools/exact.mjs <version>
```

## Commit messages

One plain sentence saying what was chosen and over what:

```
Unpack 4-bit weights one tile at a time instead of the whole matrix on every call
```
