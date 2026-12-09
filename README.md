# Serving Qwen3.8-27B on AMD MI300X with vLLM: Benchmarks & Unit Economics

Notes and unit-economics takeaways from serving **Qwen3.8-27B on an AMD Instinct MI300X via vLLM**.

Full narrative write-up: **[Personal Notes from Serving Qwen3.8-27B on AMD MI300X via vLLM](https://www.linkedin.com/pulse/personal-notes-from-serving-qwen38-27b-amd-mi300x-via-davin-patton-kzsae/)**

---

## Summary

Given the MI300X's memory speed (5.3 TB/s) and the ~65 GB read per pass at 100K context (~70% efficiency), we should see ~57 tokens/sec at BF16 with a single stream, before any speedup features. Observed speed dropped below 6 tokens/sec even with speculative decoding turned on, with no errors or warnings in the logs.

The cause was vLLM's default attention backend selection on ROCm: `VLLM_ROCM_USE_AITER=1` enabled AITER for the vision encoder, but the language-model decoder silently selected `ROCM_ATTN` instead of `ROCM_AITER_FA`. Explicitly passing `--attention-backend ROCM_AITER_FA` resolved the slowdown:

| Metric (100K context, BF16, concurrency=1) | Default (`ROCM_ATTN`) | Fixed (`ROCM_AITER_FA`) | Impact |
|---|---|---|---|
| Decode throughput | 6.6 tok/s | 41.6 tok/s | **~6.3x faster** (~84% lower decode cost/tok) |
| Time to first token (TTFT) | 47 s | 18 s | **~2.6x faster** |

AMD's day-zero guidance for Qwen3.8 didn't cover the 27B variant or flag this CLI requirement.

---

## Why it matters: unit economics & deployment tradeoffs

On rented or owned GPUs you pay for GPU-hours, so serving cost per token is governed directly by effective throughput:

```text
cost per output token = GPU cost per hour / (output tokens per second × 3,600)
```

Three practical financial takeaways from this testing:

1. **Software configuration is direct COGS leverage.** At any hourly GPU rate, one missing vLLM flag inflated 100K-context decode cost by **~6.3x**. Silent misconfigurations like this distort build-vs.-buy decisions (self-hosted vs. API) and push teams to over-provision or upgrade hardware unnecessarily.
2. **Batching drives unit cost down... until utilization saturates.** Because single-stream decode is memory-bandwidth-bound, sharing weight reads across concurrent users slashes cost per token while trading off per-user speed (see concurrency table below). Past 96 streams on this setup, total throughput actually declined—meaning both unit cost and user latency worsened simultaneously.
3. **Quantization (FP8) bought capacity, not single-stream speed.** Counterintuitively, FP8 did not deliver a free speedup on this stack:
   - **Prefill penalty:** Untuned FP8 matrix-math (GEMM) configs made TTFT **42–66% slower** than BF16.
   - **Marginal decode gain:** FP8 captured only **~1/5 of its expected decode speedup** (~1 ms/token faster), requiring **~1,300+ output tokens** just to break even on a 16K-token prompt.
   - **Where FP8 actually wins:** Quantizing both weights and KV cache more than doubled GPU context capacity—from **1.7M to 4M+ tokens** (**17 → 40** concurrent 100K-token conversations)—at a **~20% decode latency tax** at 100K context. Financially, FP8 here is a **multi-tenant density/capacity lever**, not a single-user latency lever.

---

## Throughput & unit cost under concurrent load (BF16, fixed backend)

Measured at short context:

| Concurrent streams | Total throughput | Per-stream speed | Relative cost / output token |
|---:|---:|---:|---:|
| 1 | ~90 tok/s | ~90 tok/s | 1.00x (baseline) |
| 8 | 429 tok/s | ~53 tok/s | ~0.21x (~4.8x cheaper) |
| 32 | ~10x baseline | ~29 tok/s | ~0.10x (~10x cheaper) |
| 96 | 1,164 tok/s | ~12 tok/s | ~0.08x (~13x cheaper) |
| 128 | Declines vs. 96 | <12 tok/s | Increases (past saturation) |

At **32 concurrent streams**, the GPU delivers ~10x the economic output of a single stream while still holding ~29 tok/s per user—a realistic SLA/margin operating point.

---

## Reproduce

### Fixed configuration (recommended for BF16)

```bash
docker run -d --name vllm-qwen \
  --restart unless-stopped \
  --device /dev/kfd --device /dev/dri --group-add=video \
  --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --log-opt max-size=100m --log-opt max-file=3 \
  -e VLLM_ROCM_USE_AITER=1 \
  -e SAFETENSORS_FAST_GPU=1 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -p 127.0.0.1:8000:8000 \
  rocm/vllm:rocm7.14.0_cdna_ubuntu24.04_py3.14_pytorch_2.11.0_vllm_0.23.0 \
  vllm serve Qwen/Qwen3.8-27B \
    --host 0.0.0.0 --port 8000 \
    --attention-backend ROCM_AITER_FA \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 256 \
    --enable-chunked-prefill \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
```

*(The default baseline is the identical command with `--attention-backend ROCM_AITER_FA` omitted, which selects ROCM_ATTN by default for the decoder despite `VLLM_ROCM_USE_AITER=1`.)*

### Context-length sweep (`vllm bench serve`)

```bash
for LEN in 1000 4000 16000 32000 64000 100000; do
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --model Qwen/Qwen3.8-27B --host localhost --port 8000 \
    --dataset-name random --random-input-len $LEN --random-output-len 128 \
    --num-prompts 2 --max-concurrency 1 --ignore-eos \
    --percentile-metrics ttft,tpot,itl
done
```

---

## Method & controls

1. **Ground-up sanity check:** Modeled expected decode throughput from HBM3 bandwidth vs. active weights + hybrid KV cache (~6.5 GB at 100K tokens because only 16 of 64 layers use full attention).
2. **Elimination:** Verified no server errors, OOM/memory pressure, or sequence preemptions, and ruled out red herrings (such as the model's forced `block_size=800`).
3. **Isolation & re-measurement:** Identified decoder backend selection (`ROCM_ATTN` vs. `ROCM_AITER_FA`) in startup logs, applied the CLI flag, and re-swept BF16, FP8 weights-only, and FP8 weights + KV cache under matched settings.
4. **Independent cross-validation:** Re-tested the fixed BF16 setup with `llama-benchy` (using natural prose over HTTP rather than synthetic random tokens inside the container). Prefill agreed within a few percent and the decode scaling curve matched.

**Benchmark notes:** All runs include MTP speculative decoding (`num_speculative_tokens: 2`, required for startup in this configuration) and were executed with prefix caching disabled (representing a worst-case prefill baseline; normal serving leaves it enabled).

---

## Environment & disclosure

- **Hardware:** 1× AMD Instinct MI300X (192 GB HBM3, full unpartitioned GPU: SPX/NPS1), accessed via a paid DigitalOcean account.
- **Software:** `rocm/vllm:rocm7.14.0_cdna_ubuntu24.04_py3.14_pytorch_2.11.0_vllm_0.23.0` (ROCm 7.14.0, PyTorch 2.11.0, vLLM 0.23.1).
- **Disclosure:** Independent personal research. No affiliation, sponsorship, or financial stake in AMD, vLLM, DigitalOcean, or any other referenced entity. Results are specific to this model, hardware, and software build.
