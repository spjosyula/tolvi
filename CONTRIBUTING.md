# Contributing

Stock means ONNX Runtime built here without the changes; the engine is the build with them.

## Reporting a problem

Open an issue with the model (repo and file), the browser and its version, the thread count, and what went wrong. An output that differs from stock by one bit is the most serious bug here; the one allowed difference is a NaN's payload or sign.

## What is welcome

- A new set, or an existing set carried to a new upstream version, with the proofs listed under "A set".
- A fix, with a test that fails without it.
- A speed claim, with its measurement: machine, browser, model file, number of rounds, and the comparison with the files in the `onnxruntime-web` package.

## AI use

Say in the pull request whether AI was used, for what, and with which tool and model. You must have read, understood and run every line yourself. The proofs are required either way.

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

- `mirrors` are the upstream files the set depends on: the arithmetic it reproduces and the code it changes or relies on. A change to any of them flags the set for review.
- `tier` is `exact` or `fast`. Builds, tests and checks cover only `exact` sets. No `fast` set exists yet.

An exact set must ship:

- a C++ test that compares its arithmetic with MLAS bit for bit, and reports a deliberately wrong version as different;
- a model generator whose models run on stock and on the engine, with at least one control model that must differ.

## Adding a set

Copy the layout of `sets/q4-matmul/`, then in this order, in a POSIX shell (Git Bash on Windows):

```sh
node tools/build.mjs <version> --tests                     # 1. the C++ test
rm -rf dist/models-<name>                                  # 2. the models; a stale file would enter the manifest
node sets/<name>/<version>/models.mjs dist/models-<name>
(cd dist/models-<name> && sha256sum -t *) > sets/<name>/<version>/models.sha256
```

3. The sessions: pin the engine and run `tools/exact.mjs` as under pull requests.

## A new upstream version

```sh
node tools/upstream.mjs               # is there a newer onnxruntime-web?
node tools/upstream.mjs --try <tag>   # does each set still apply, and did its mirrors change?
```

Both need `gh`, the GitHub CLI, signed in.

Add `targets/<version>.json` and a `<version>/` folder in each set. The target needs every `build` hash (the image build prints the package list's hash when it differs from `apt_sha256`) and `emsdkDownloads`: each archive emsdk unpacks, with its URL and SHA-256. `tools/browser.mjs` needs the transformers.js release that brings this version, under `npm` in the target, and the hashes of npm's two files and of the two library files the page loads, under `npm` in `pins/<version>.json`. A set reported `ok` can be copied unchanged; one reported `review` needs its patch read against the new code first.

## Pull requests

Work on a branch and open a pull request. CI runs `npm test`; builds and `tools/exact.mjs` are run locally. `tools/exact.mjs` needs stock built once (`--stock --check`, or `--stock --pin` for a new version). If the engine's bytes change, update `pins/` once two builds agree, then rebuild the probe from the changed source:

```sh
node tools/build.mjs <version> --tests --pin     # writes the new hashes
node tools/build.mjs <version> --clean --check   # must give the same bytes
node tools/build.mjs <version> --probe
node tools/exact.mjs <version>
```

`--clean` removes every build tree in the Docker volume, stock's and the probe's too; the files in `dist/` stay.

## A release

With `dist/` built and equal to `pins/`, and `version` in `package.json` set and merged:

```sh
git switch main && git pull && git status   # must be clean: npm publishes the folder, not the tag
node tools/browser.mjs <version> --all      # the same output bytes as npm's files, in Chrome
npm pack --dry-run                          # runs the pin check and lists what will be published
npm publish                                 # needs `npm login`; a version can never be published twice
git tag v<package version>
git push origin v<package version>
```

## Commit messages

One plain sentence saying what was chosen and over what:

```
Unpack 4-bit weights one tile at a time instead of the whole matrix on every call
```
