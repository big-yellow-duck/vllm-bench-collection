# RDNA 4 NVFP4 MoE simple agent comparison

[vLLM PR #78656](https://github.com/vllm-project/vllm/pull/78656) · Stock `30d694bd` vs FlyDSL `998a1207`

Two AMD Radeon AI PRO R9700 GPUs (gfx1201, 32 GiB each) serving Qwen3-30B-A3B-NVFP4. Both layouts shard the 128 experts evenly across the two GPUs. DP2 + EP2 uses vLLM's all-gather and reduce-scatter path. TP2 + EP2 uses the TP reduction. All four runs use BF16 activations at the expert interface, FP8 E4M3 KV cache, prefix caching, and `NCCL_PROTO=Simple`. The 48 routed layers use `Nvfp4QuantizationEmulationTritonExperts` on stock and `Rdna4FlydslNvFp4Experts` on the PR.

One [simple agent sweep](https://github.com/big-yellow-duck/vllm-bench-collection/blob/09388b1e0cb25031d2b05e1a52f349d591770a4c/benchmarks-configs/simple-agent-multiturn-prefix-cache.json) per layout and backend, run sequentially. Each stream has eight turns with a 2,048-token synthetic prompt setting, growing conversation history, and 512 output tokens per response. Seed 20260715. All 480 turns completed.

Each row averages the successful per-turn records used by the collection's plotter, including warmup records. The rate is the mean of individual requests' output tokens per second, including time to first token. The ratio compares those means. Latencies show stock → FlyDSL. GuideLLM's separate steady-state summaries can exclude some records. The earlier `vllm bench serve` results use aggregate throughput and a different workload.

| Layout | Streams | Stock tok/s | FlyDSL tok/s | Ratio | TTFT (ms) | End-to-end (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DP2 + EP2 | 1 | 55.57 | 67.82 | 1.22× | 1325 → 957 | 9.24 → 7.57 |
| DP2 + EP2 | 2 | 56.27 | 69.02 | 1.23× | 1211 → 842 | 9.15 → 7.48 |
| DP2 + EP2 | 4 | 43.06 | 55.42 | 1.29× | 1856 → 1241 | 12.63 → 9.61 |
| DP2 + EP2 | 8 | 32.50 | 46.97 | 1.45× | 2487 → 1408 | 16.74 → 11.56 |
| TP2 + EP2 | 1 | 67.64 | 88.91 | 1.31× | 672 → 525 | 7.58 → 5.78 |
| TP2 + EP2 | 2 | 54.98 | 92.24 | 1.68× | 765 → 295 | 9.34 → 5.57 |
| TP2 + EP2 | 4 | 52.43 | 68.88 | 1.31× | 943 → 528 | 10.09 → 7.73 |
| TP2 + EP2 | 8 | 36.38 | 54.78 | 1.51× | 1529 → 808 | 15.20 → 9.99 |

The compact JSON reports contain only the numeric records needed to reproduce these results. Run `python summarize.py` and `bash plot.sh` from this directory with the collection environment activated.

#### DP2 + EP2

![DP2 + EP2 — Mean per-request output rate](dp/compare_comparison_tps_by_turn.png)

![DP2 + EP2 — Mean time to first token](dp/compare_comparison_ttft_by_turn.png)

![DP2 + EP2 — Mean end-to-end latency](dp/compare_comparison_e2e_by_turn.png)

#### TP2 + EP2

![TP2 + EP2 — Mean per-request output rate](tp/compare_tp2_tps_by_turn.png)

![TP2 + EP2 — Mean time to first token](tp/compare_tp2_ttft_by_turn.png)

![TP2 + EP2 — Mean end-to-end latency](tp/compare_tp2_e2e_by_turn.png)

## Reproduction

Run one server at a time on two R9700s. Use stock vLLM `30d694bd` with `auto` and the PR checkout `998a1207` with `flydsl`. The checkpoint is [nvidia/Qwen3-30B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4/tree/2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3) mounted at `/model`. Both source checkouts ran at `/src` using the compiled extensions from `vllm/vllm-openai-rocm:nightly-rocm101-22b45754ab824e0c46dd482731087a3fb8adef4f`.

```bash
cd /src
export PYTHONPATH=/src ROCR_VISIBLE_DEVICES=0,1 NCCL_PROTO=Simple OMP_NUM_THREADS=4
serve_pair() {
  python -m vllm.entrypoints.cli.main serve /model --served-model-name qwen3 \
    --host 127.0.0.1 --port 18117 --dtype bfloat16 --seed 42 \
    --max-model-len 24576 --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 16 \
    "$1" 2 --enable-expert-parallel --moe-backend "$2"
}
# Choose one command per server process on the indicated checkout.
serve_pair --data-parallel-size auto       # stock
serve_pair --data-parallel-size flydsl     # PR
serve_pair --tensor-parallel-size auto     # stock
serve_pair --tensor-parallel-size flydsl   # PR
```

Run the client from the [vllm-bench-collection checkout](https://github.com/big-yellow-duck/vllm-bench-collection/tree/09388b1e0cb25031d2b05e1a52f349d591770a4c) with GuideLLM 0.7.3. Set `MODEL` to the local checkpoint and use a different output directory for each run.

```bash
MODEL=/model
OUT="$PWD/dpbase"
mkdir -p "$OUT"
report="$OUT/agent-multiturn-benchmarks.json"
jq --arg path "$report" \
  '.spec.backend.target="http://127.0.0.1:18117" | .spec.outputs[0].path=$path' \
  benchmarks-configs/simple-agent-multiturn-prefix-cache.json > "$OUT/config.json"
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false guidellm run \
  --config "$OUT/config.json" \
  --tokenizer "$(jq -cn --arg model "$MODEL" '{kind:"huggingface_auto",model:$model}')" \
  --output "kind=json,path=$report" --disable-console-interactive
```
