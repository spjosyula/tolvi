#!/usr/bin/env bash
# Runs inside the build container, started by tools/build.mjs with the repo at /repo and the output folder at /out:
#   bash /repo/build/inner.sh <target> <flavour> <stock|engine|probe> <clean|keep> <variant>...
# Sources are at /ort/src/onnxruntime and build trees at /ort/build/<kind>/<flavour>-<variant>, in a Docker volume.
# Both paths are compiled into the engine, so they never change: the same inputs give the same bytes.
# TESTS lists the sets' C++ tests to run after each variant is built, as paths under /repo/sets (from --tests).
set -euo pipefail

target="$1" flavour="$2" kind="$3" clean="$4"
shift 4
SRC=/ort/src/onnxruntime

field() { node -p "const t = require('/repo/targets/$target.json'); $1"; }
commit="$(field t.ort.commit)"
emsdk="$(field t.emsdk)"
mapfile -t flags < <(field "t.flavours['$flavour'].flags.join('\n')")
for i in "${!flags[@]}"; do
  case "${flags[$i]}" in onnxruntime/*) flags[$i]="$SRC/${flags[$i]}" ;; esac
done

git config --global --add safe.directory '*'
[ "$clean" = clean ] && rm -rf /ort/src /ort/build
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$commit" ]; then
  rm -rf /ort/src
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin https://github.com/microsoft/onnxruntime.git
  git -C "$SRC" fetch -q --depth 1 origin "$commit"
  git -C "$SRC" checkout -q FETCH_HEAD
  git -C "$SRC" submodule update --init --depth 1 --recursive
fi
# The engine embeds `git log -1 --format=%h`, whose length git otherwise picks from the size of the clone.
git -C "$SRC" config core.abbrev 10
git -C "$SRC" -c submodule.recurse=false checkout -q -- .
git -C "$SRC" clean -fdq
[ "$kind" = stock ] || node /repo/tools/apply.mjs "$SRC" "$target"

cd "$SRC/cmake/external/emsdk"
# With EMSDK_KEEP_DOWNLOADS, emsdk unpacks a file already in downloads/ instead of fetching it. So the archives the
# target lists are fetched and checked here first. One with the wrong hash (a cut-off download) is fetched again,
# unless emsdk has already installed something (a .emsdk_version file), as that may have come from it.
mkdir -p downloads
ok() { echo "$hash  downloads/$file" | sha256sum -c --status - 2>/dev/null; }
while read -r file url hash; do
  ok || [ -n "$(find . -name .emsdk_version -print -quit)" ] || curl -fsSL -o "downloads/$file" "$url"
  ok || { echo "=== downloads/$file is missing or its SHA-256 is not $hash; if emsdk installed it, build with --clean"; exit 1; }
done < <(field "Object.entries(t.emsdkDownloads).map(([f, d]) => [f, d.url, d.sha256].join(' ')).join('\n')")
EMSDK_KEEP_DOWNLOADS=1 ./emsdk install "$emsdk" >/dev/null
# emsdk must have used only those: downloads/ holds exactly the files the target lists.
diff <(ls downloads) <(field "Object.keys(t.emsdkDownloads).sort().join('\n')") || {
  echo "=== emsdk downloads/ is not the target's list: < marks a file emsdk fetched, > a listed file that is gone"
  exit 1
}
./emsdk activate "$emsdk" >/dev/null
source ./emsdk_env.sh >/dev/null

# A test is compiled with the flags this build tree compiled the kernels with, except the warning flags (the engine
# build already holds the kernels to those), linked against the tree's own MLAS and run under node.
failed=0
run_tests() {  # variant, build tree
  local cxx=() f t name js
  for f in $(sed -n 's/^CXX_DEFINES = //p; s/^CXX_FLAGS = //p' "$2/Release/CMakeFiles/onnxruntime_providers.dir/flags.make"); do
    [[ "$f" = -W* ]] || cxx+=("$f")
  done
  for t in $TESTS; do
    name="${t%%/*} $(basename "$t") $1"
    js="/tmp/tests/$1/${t%.*}.js"
    mkdir -p "$(dirname "$js")"
    if em++ "${cxx[@]}" -I"$SRC/onnxruntime" -I"$SRC/include/onnxruntime" "/repo/sets/$t" \
      "$2/Release/libonnxruntime_mlas.a" -o "$js" -sERROR_ON_UNDEFINED_SYMBOLS=0 -sINITIAL_MEMORY=1536MB \
      -sSTACK_SIZE=1MB -sEXIT_RUNTIME=1 >"$js.log" 2>&1; then
      if node "$js"; then echo "PASS $name"; else echo "FAIL $name"; failed=1; fi
    else
      grep -v 'warning: undefined symbol' "$js.log" | head -40
      echo "FAIL $name: does not compile"
      failed=1
    fi
  done
}

prefix=""
[ "$kind" = engine ] || prefix="$kind/"
for v in "$@"; do
  extra=() files=files
  [ "$v" = relaxed ] && extra=("$(field "t.flavours['$flavour'].relaxedFlag")") files=relaxedFiles
  [ "$kind" = probe ] && extra+=(--cmake_extra_defines CMAKE_CXX_FLAGS=-DKERNEL_PROBE=1)
  dir="/ort/build/$kind/$flavour-$v"
  mkdir -p "$dir"
  echo "=== $kind $flavour-$v start $(date +%T)"
  (cd "$SRC" && python3 tools/ci_build/build.py "${flags[@]}" "${extra[@]}" \
    --parallel --allow_running_as_root --build_dir "$dir") >"$dir.log" 2>&1 || {
    tail -40 "$dir.log"
    echo "=== $kind $flavour-$v failed; the log is $dir.log in the volume"
    exit 1
  }
  echo "=== $kind $flavour-$v done $(date +%T)"
  out="/out/$prefix$flavour-$v"
  rm -rf "$out"
  mkdir -p "$out"
  cp "$dir/Release/$(field "t.flavours['$flavour'].$files.mjs")" "$dir/Release/$(field "t.flavours['$flavour'].$files.wasm")" "$out/"
  [ -z "${TESTS:-}" ] || run_tests "$v" "$dir"
done
[ "$failed" = 0 ] || { echo "=== a set's C++ test failed"; exit 1; }
