#!/usr/bin/env bash
set -eu
exec vllm serve RedHatAI/Qwen3.5-4B-quantized.w4a16 \
  --revision f3f027c49860378a1ca851dbe71ca604122efa64 \
  --served-model-name qwen3.5-4b \
  --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.84 \
  --max-model-len 4096 --max-num-seqs 64 \
  --enable-prefix-caching --language-model-only --no-enable-extensible-kv-cache
