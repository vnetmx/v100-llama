ARG CUDA_VER=12.8.1
ARG UBUNTU=24.04
FROM nvidia/cuda:${CUDA_VER}-devel-ubuntu${UBUNTU} AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake ninja-build ccache git ca-certificates libcurl4-openssl-dev python3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
ARG BUILD_JOBS=4
# optional compile-time tuning header for sweeps (only files that include it rebuild)
ARG V100_TUNE=""
# extra nvcc flags, e.g. -lineinfo for Nsight source counters
ARG V100_CUDA_FLAGS=""
# multi-GPU: ON links NCCL (lib copied to the runtime stage). Default OFF, single V100.
ARG V100_NCCL=OFF
RUN printf "%b\n" "$V100_TUNE" > ggml/src/ggml-cuda/v100-tune.h
ENV CCACHE_DIR=/ccache CCACHE_MAXSIZE=5G
RUN --mount=type=cache,target=/ccache \
    cmake -S . -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DGGML_NATIVE=OFF -DGGML_CUDA_NCCL=$V100_NCCL -DCMAKE_CUDA_FLAGS="$V100_CUDA_FLAGS" \
      -DLLAMA_CURL=ON -DLLAMA_BUILD_TESTS=ON \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build -j${BUILD_JOBS} \
         --target llama-server llama-bench llama-perplexity llama-cli llama-batched-bench test-backend-ops \
    && mkdir -p /out/bin /out/lib \
    && cp build/bin/llama-* build/bin/test-backend-ops /out/bin/ \
    && (cp build/bin/*.so* /out/lib/ 2>/dev/null || true) \
    && if [ "$V100_NCCL" = ON ]; then cp -L /usr/lib/x86_64-linux-gnu/libnccl.so.2 /out/lib/; fi

FROM nvidia/cuda:${CUDA_VER}-runtime-ubuntu${UBUNTU}
RUN apt-get update && apt-get install -y --no-install-recommends libcurl4 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/bin/ /usr/local/bin/
COPY --from=build /out/lib/ /usr/local/lib/
RUN ldconfig
ENV LD_LIBRARY_PATH=/usr/local/lib
