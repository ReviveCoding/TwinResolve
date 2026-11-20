#!/bin/bash
set -eu
# Provide the vendored llama.cpp source from llama-cpp-python 0.3.37.
root=$(cd "$(dirname "$0")/.." && pwd)
vendor=${LLAMA_CPP_SRC:?Point LLAMA_CPP_SRC to the pinned vendor/llama.cpp directory}
build="$root/cache/llama_build"
vbuild="$root/cache/vl_build"
flags=(-DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release)
cmake -S "$vendor" -B "$build" "${flags[@]}" -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$build" --target llama -j 2
cmake -S "$vendor" -B "$vbuild" "${flags[@]}" -DLLAMA_BUILD_TOOLS=ON
cmake --build "$vbuild" --target mtmd -j 2
for prog in qwen_probe qwen_cached qwen_generate qwen_multichoice serving; do
  g++ -O2 -std=c++17 -I"$vendor/include" -I"$vendor/ggml/include" "$root/src/$prog.cpp" -L"$build/bin" -Wl,-rpath,"$build/bin" -lllama -lggml -o "$root/cache/$prog"
done
g++ -O3 -std=c++17 "$root/src/native_logits.cpp" -L"$build/bin" -Wl,-rpath,"$build/bin" -lggml-cpu -o "$root/cache/native_logits"
g++ -O2 -std=c++17 -I"$vendor/include" -I"$vendor/ggml/include" -I"$vendor/tools/mtmd" "$root/src/vision.cpp" -L"$vbuild/bin" -Wl,-rpath,"$vbuild/bin" -lmtmd -lllama -lggml -o "$root/cache/vision_resume"
