# v100-llama

A llama.cpp fork tuned for one GPU: the NVIDIA Tesla V100 (Volta, sm_70).

Upstream llama.cpp treats Volta as a legacy target. Several fast paths are Ampere-only, some kernels have no Volta
code at all, and the defaults are tuned for newer cards. This fork keeps llama.cpp's API, CLI and GGUF support
unchanged and replaces the hot paths with kernels and dispatch rules measured on a real V100 32 GB.

Every change was gated the same way before it was kept:

1. Correctness first: bit-identical output where possible, otherwise KL divergence against the unmodified path at
   FP32-rounding level (same top token above 99.8%), plus greedy output and `test-backend-ops` checks.
2. Then speed, in A/B order (A B B A) at a locked GPU clock, with throttled runs discarded.
3. Anything that lost, even by 1%, was dropped.

Base: upstream llama.cpp `4c7344447` (2026-11-27), MIT license (see `LICENSE`). Upstream's own README is kept as
`README-llama.cpp.md`.

## Results: stock llama.cpp vs this fork

Single Tesla V100 PCIe 32 GB, CUDA 12.8, clocks locked at 1020 MHz, 180 W power limit. Both builds come from the
same Dockerfile and compiler flags; only the source differs. `llama-bench`, flash attention on, q8_0 K/V cache, full
GPU offload. Prefill is 2 reps, decode is 3 reps, arms run in S0 S1 F F S1 S0 order.

- **Stock default:** upstream llama.cpp, upstream default ubatch (512).
- **Stock tuned:** upstream llama.cpp with the same flags this fork runs in production (larger ubatch).
- **This fork:** this fork, same flags, plus its runtime switches (see below).

The middle row separates "better flags" from "better code".

### Qwen3.8-27B, Q6_K (dense, hybrid Gated DeltaNet + attention, head dim 256)

| Build | Prefill 8K (tok/s) | Prefill 16K (tok/s) | Decode, empty context | Decode at 8K context |
|---|---|---|---|---|
| Stock default (ub 512) | 624.3 | 593.8 | 24.55 | 23.49 |
| Stock tuned (ub 2048) | 830.7 (+33.1%) | 783.2 (+31.9%) | 24.53 (-0.1%) | 23.45 (-0.2%) |
| **This fork (ub 2048)** | **890.5 (+42.7%)** | **851.3 (+43.4%)** | **26.03 (+6.0%)** | **24.73 (+5.3%)** |

### Muse Glimmer 1.5 30B, Q6_K (dense, sliding-window + global attention, head dim 128)

| Build | Prefill 8K (tok/s) | Prefill 16K (tok/s) | Decode, empty context | Decode at 8K context |
|---|---|---|---|---|
| Stock default (ub 512) | 673.0 | 656.8 | 23.95 | 23.30 |
| Stock tuned (ub 1024) | 836.4 (+24.3%) | 811.5 (+23.6%) | 23.94 (-0.1%) | 23.29 (0.0%) |
| **This fork (ub 1024)** | **922.7 (+37.1%)** | **890.2 (+35.5%)** | **25.02 (+4.5%)** | **23.25 (-0.2%)** |

Percentages are against stock default.

What the numbers say:

- **Code alone** (stock tuned vs fork, same flags): Qwen prefill +7 to 9%, Glimmer prefill +10%, decode +4 to 6%
  at short context.
- **Flags alone** (stock default vs stock tuned): a larger ubatch is worth +24 to 33% prefill on a V100 by itself.
  If you only take one thing from this repo, take the ubatch setting.
- Glimmer decode at 8K context is flat: at that depth decode is bound by memory bandwidth in kernels both builds share.
- The fork arms ran slightly warmer (up to 79 C, a few thermal-slowdown samples), so the fork numbers are, if
  anything, a little low.
- These are `llama-bench` numbers without speculative decoding. In production Qwen also runs its built-in MTP draft
  head, which raises real decode speed further.
- At the V100's normal 1110 MHz lock, absolute numbers are about 8% higher for every build.

## What is different from upstream llama.cpp

All V100-specific code paths check for compute capability 7.0 at runtime and leave other GPUs on upstream behavior.
Most have an environment switch so you can turn them off and compare.

### Prefill attention

- **Volta prefill flash attention for head dim 256.** A dedicated kernel built on Volta's native `mma.m8n8k4`
  tensor-core instruction, with Q held in registers and K/V streamed through double-buffered shared memory. Upstream
  runs Volta through its generic tile path, which reads every fragment from shared memory twice. Used for long K/V
  ranges (default 8K keys and up). `GGML_V100_FA_PF=0` disables it.
- **Masked-tile skipping.** Each 32-token query block first finds the last key tile that has any unmasked key and
  stops there, so the causal tail and other sequences' cells in a unified multi-slot cache cost nothing. Bit-identical
  output. `GGML_V100_FA_PF_TRIM=0` disables it.
- **32-column flash-attention tiles for head dim 256.** Halves the Q tile in shared memory so two blocks fit per SM.
  `GGML_V100_FA_MAXCOLS=64` restores upstream's choice.
- **Small-batch flash-attention fix.** Upstream can select a 16-column tensor-core kernel that has no Volta code
  compiled in, which crashes with an `unspecified launch failure` (Xid 43). The fork routes Volta to the 32-column
  kernel instead. With this, all 4,458 `test-backend-ops` flash-attention cases pass on a V100.

### Decode attention

- **q8_0 K/V read natively in the decode and MTP-verify attention kernels**, instead of converting the whole cache to
  FP16 first. `GGML_V100_FA_Q8=0` disables it.

### Matrix multiplication

- **Volta-tuned MMQ vs cuBLAS crossover.** Quantized matmuls with fewer than 208 rows use the integer (dp4a) kernel,
  larger ones dequantize and use tensor-core cuBLAS. The crossover was measured on Q6_K and Q8_0.
  `GGML_V100_MMQ_MAX_BATCH` changes it, `GGML_V100_MMQ=0/1` forces one side.
- **FP16 tensor-core GEMM with FP32 accumulation** for weights that upstream would run as FP32 SGEMM on CUDA cores.
  Opt-in: `GGML_V100_MM_F16_F32ACC=1` (recommended, used in all results above).
- **Faster Q6_K to FP16 dequantization.** Each block of 8 Q6_K super-blocks (1,680 bytes) is staged into shared
  memory with coalesced 16-byte loads, then expanded. Output is byte-identical to the previous kernel, about 10%
  faster. `GGML_V100_DEQ_Q6K_S8=0` disables it.

### Gated DeltaNet (Qwen3.x linear-attention layers)

- **Chunked prefill recurrence for Volta.** Upstream's chunked DeltaNet kernel needs Ampere BF16 tensor cores, so
  Volta ran the recurrence one token at a time. The fork adds a Volta version: 32-token chunks in WY/UT form, one
  fully parallel kernel for everything inside a chunk and one register-tiled FP32 kernel for the chain between
  chunks. About 1.5x the token-by-token kernel, FP32 throughout. `GGML_V100_GDN_CHUNK=0` disables it.
- **Fused DeltaNet prologue for decode and MTP verify**, capped at short batches so it never slows prefill.
  `GGML_V100_GDN_PROLOGUE_MAXT` sets the cap (default 32 tokens).

### Other

- Upstream backports selected for Volta (RMS norm writing quantized rows directly, a get_rows stride fix, a GELU
  cancellation fix, Muse Glimmer 1.5 vision and parser updates, and others), each re-gated on the V100.
- Optional NCCL build for multi-GPU setups: `--build-arg V100_NCCL=ON`.

### Tried and rejected

Kept here so nobody repeats them on Volta:

- A dedicated head-dim-128 prefill attention kernel: upstream's generic kernel is already as fast for Glimmer.
- A fused Q6_K dequant + tensor-core GEMM: correct, but 0.41x the dequant-then-cuBLAS path. cuBLAS's Volta kernels
  run at 59 to 67 TFLOPS on these shapes and are hard to beat.
- FP16 tensor cores for the DeltaNet chain: 10% faster kernel, but error rose from 4e-7 to 3e-4 in the recurrent
  state. Not worth it.
- Shared-memory carveout hints for decode matmuls: 4 to 7% slower than the driver default.

## Models

### Files used in the benchmarks

These are the exact GGUF files measured above (byte-identical to the files on the test machine):

| Model | Q6_K file | Other quants |
|---|---|---|
| Qwen3.8-27B cyber | [Qwen3.8-27B-Q6_K.gguf](https://huggingface.co/axmechone/Qwen3.8-27B-cyber-GGUF/blob/main/Qwen3.8-27B-Q6_K.gguf) from [axmechone/Qwen3.8-27B-cyber-GGUF](https://huggingface.co/axmechone/Qwen3.8-27B-cyber-GGUF) | Q4_K_M |
| Muse Glimmer 1.5 30B cyber | [Muse-Glimmer-1.5-30B-cyber-Q6_K.gguf](https://huggingface.co/axmechone/Muse-Glimmer-1.5-30B-cyber-GGUF/blob/main/Muse-Glimmer-1.5-30B-cyber-Q6_K.gguf) from [axmechone/Muse-Glimmer-1.5-30B-cyber-GGUF](https://huggingface.co/axmechone/Muse-Glimmer-1.5-30B-cyber-GGUF) | Q4_K_M, Q8_0 |
| Glimmer vision projector (Q8_0) | [mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf) | BF16 |

See each model card for its license.

### Base models

The cyber fine-tunes keep the base architecture, tensor shapes and quant type, so the base models' Q6_K files run
at the same speed:

| Model | Original weights | GGUF files | License |
|---|---|---|---|
| Qwen3.8-27B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | Apache 2.0 |
| Muse Glimmer 1.5 30B | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | Apache 2.0 |

Unsloth's `UD-Q6_K` files mix in a few higher-precision tensors, so expect them to be slightly larger and a little
slower than plain Q6_K. If you use a different file, change the `-m` path in the commands below.

## Build

CUDA 13 dropped Volta. Use CUDA 12.x (12.8 tested).

```sh
docker build -f docker/v100.Dockerfile -t v100-llama .
```

Or directly:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_NATIVE=OFF -DLLAMA_CURL=ON
cmake --build build --target llama-server llama-bench llama-cli
```

## Recommended settings (V100 32 GB)

Set these for every run:

```sh
export GGML_V100_MM_F16_F32ACC=1   # FP16 tensor-core GEMM with FP32 accumulation
export GGML_V100_BF16_TO_F16=0
```

### Qwen3.8-27B Q6_K: 176K context, 3 slots, MTP speculative decoding

```sh
llama-server -m Qwen3.8-27B-Q6_K.gguf \
  --jinja --reasoning off \
  -ngl 99 --flash-attn on \
  --ctx-size 180224 --parallel 3 --kv-unified --no-context-shift \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --batch-size 4096 --ubatch-size 2048 \
  --spec-type draft-mtp \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port 8080
```

- `--ubatch-size 2048` is worth about 5% prefill over 1024. It costs context: at 2048 the largest context that fits
  cleanly in 32 GB is 180,224; at 1024 it is 212,992.
- `--spec-type draft-mtp` uses Qwen's built-in multi-token-prediction head. Models without MTP layers fail to load
  with this flag, so set it per model.
- `--reasoning off` makes direct answers the default. Thinking can still be turned on per request with
  `"chat_template_kwargs": {"enable_thinking": true}`; the sampling values above are the official thinking-mode set.

### Muse Glimmer 1.5 30B Q6_K: 768K context, 3 slots, vision

```sh
llama-server -m Muse-Glimmer-1.5-30B-cyber-Q6_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --jinja --reasoning-effort low \
  -ngl 99 --flash-attn on \
  --ctx-size 786432 --parallel 3 --kv-unified --no-context-shift \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --batch-size 4096 --ubatch-size 1024 \
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
  --host 0.0.0.0 --port 8080
```

- 786,432 is the largest context that loads and passes a 110K-token text-plus-image request with no memory-fit
  warnings. 819K and 852K answer but run with no margin; 885K and up fail on the first request.
- Keep `--ubatch-size 1024` here: 2048 does not fit at 768K and is only worth about 3% on this model.
- The Q8_0 vision projector encodes about as fast as BF16 and saves about 1.7 GB of VRAM.
- `--reasoning-effort low` matters: the chat template defaults to `xhigh`, which makes the model deliberate for
  thousands of tokens. `low` cut a short image request from 19 s to 13.5 s with the same answer.

### Both models behind one server (router presets)

```sh
llama-server --models-dir /models --no-models-autoload --models-preset models.ini \
  --jinja --reasoning off -ngl 99 --flash-attn on --kv-unified --no-context-shift \
  --batch-size 4096 --parallel 3 --cache-type-k q8_0 --cache-type-v q8_0 \
  --host 0.0.0.0 --port 8080
```

`models.ini`:

```ini
version = 1

[Qwen3.8-27B-Q6_K]
spec-type = draft-mtp
c = 180224
ubatch-size = 2048
parallel = 3
temp = 1.0
top-p = 0.95
top-k = 20
min-p = 0.0

[Muse-Glimmer-1.5-30B-cyber-Q6_K]
mmproj = /models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
reasoning-effort = low
c = 786432
ubatch-size = 1024
parallel = 3
temp = 1.0
top-p = 0.95
top-k = 64
min-p = 0.0
```

Command-line flags override the INI, so keep per-model flags (`--ctx-size`, `--ubatch-size`, `--spec-type`) out of
the command line when using presets.

## Hardware notes

- **Cooling decides long-prompt speed.** The V100 PCIe is a passive card. On our first setup it reached 84 C about 80
  seconds into a long prefill, thermal slowdown cut the clock to about 670 MHz, and a 32K prompt ran at half speed on
  its second pass. With a fan curve that tracks the GPU temperature, the same test holds about 800 tok/s from start to
  finish (+34% on the second pass). Point real airflow through the fins.
- **Lock the clock and keep 180 W.** We run `nvidia-smi -lgc 1110,1110` and `-pl 180`. With good cooling, 180 W was
  19% faster than 150 W on long prefill; 210 W only traded the power cap for thermal throttling.
- **For benchmarks**, lock at 1020 MHz so long runs stay under the 180 W cap, and cool the card between runs.
- **Keep models on fast storage or in page cache.** A cold 23 GB load from a slow SSD took over 6 minutes.
- **Second GPU:** on a consumer board where the second slot is PCIe Gen3 x4 without peer-to-peer, a second V100 adds
  capacity (layer split), not speed.

## License

MIT, same as llama.cpp. See `LICENSE`.
