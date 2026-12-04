#!/bin/bash
# Run 24 step 2 (2026-12-03): GRPO on the 79 difficulty-filtered tasks from four libraries, fresh adapter, 100 steps;
# then stock vs step 100 on all 99 held-out commits, same conditions as run 23. GLM restored on any exit.
set -u
B=~/workspaces/build; CD=$B/codedemo; R=$B/repos; OUT=$R/run24
IMG=ghcr.io/local-inference-lab/vllm:release-10152026
PY=$B/sft/train-venv/bin/python
BASE=$B/sft/models/qwen3.8-27b-hf
log() { echo "$(date -u +%FT%TZ) $*"; }
cleanup() { docker rm -f g24 e0 e1 >/dev/null 2>&1; docker start glm53-fp4 >/dev/null 2>&1 && log "GLM starting"; }
mkdir -p $CD/run24-out $CD/run24-smoke
docker stop glm53-fp4 >/dev/null 2>&1; log "GLM stopped"; trap cleanup EXIT
ready() { K=$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key}); for i in $(seq 1 180); do curl -s -m 5 -H "Authorization: Bearer $K" localhost:$1/v1/models | grep -q "\"id\"" && { unset K; return 0; }; sleep 10; done; unset K; return 1; }
docker run -d --name g24 --init --device nvidia.com/gpu=1 --network host --ipc host -e VLLM_API_KEY="$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key})" \
  -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True -v $BASE:/models/m:ro -v $CD/run24-out:/adapters/run:ro -v $CD/run24-smoke:/adapters/smoke:ro \
  --entrypoint /opt/venv/bin/vllm $IMG serve /models/m --served-model-name stock --host 127.0.0.1 --port 18191 \
  --kv-cache-dtype fp8 --enable-prefix-caching --reasoning-parser qwen3 --gpu-memory-utilization 0.9 --max-model-len 16384 \
  --max-num-seqs 32 --enable-lora --max-lora-rank 16 --max-loras 1 > /dev/null
ready 18191 || { log "sampler FAILED"; exit 1; }
log "sampler up"
cd $CD
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_CACHE_AUTOTUNING=0
$PY grpo24.py --base $BASE --qualifying $OUT/qualifying.json --repos $R --out run24-smoke --adapter-prefix /adapters/smoke \
  --steps 1 --batch 2 --group 2 > run24-smoke.log 2>&1
grep -q '"step": 1' run24-smoke.log || { log "smoke FAILED: $(grep -m1 -oE '[A-Za-z]+Error.*' run24-smoke.log | cut -c1-200)"; exit 1; }
log "smoke ok: $(grep '"step": 1' run24-smoke.log)"
$PY grpo24.py --base $BASE --qualifying $OUT/qualifying.json --repos $R --out run24-out --adapter-prefix /adapters/run \
  --steps 100 --hours 13 > run24-train.log 2>&1
LAST=$(ls -d run24-out/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
log "GRPO ended at step ${LAST:-none}: $(grep '^{"step' run24-train.log | tail -1)"
[ "${LAST:-0}" = "100" ] || { log "did not reach step 100; FAILED"; exit 1; }
unset CUDA_VISIBLE_DEVICES
docker rm -f g24 >/dev/null 2>&1
serve() { docker run -d --name $1 --init --device nvidia.com/gpu=$2 --network host --ipc host -e VLLM_API_KEY="$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key})" \
  -v $BASE:/models/m:ro -v $CD/run24-out:/a:ro --entrypoint /opt/venv/bin/vllm $IMG serve /models/m --served-model-name stock \
  --host 127.0.0.1 --port $3 --kv-cache-dtype fp8 --enable-prefix-caching --reasoning-parser qwen3 --gpu-memory-utilization 0.9 \
  --max-model-len 32768 --max-num-seqs 48 --enable-lora --max-lora-rank 16 --max-loras 2 --lora-modules g24=/a/step-100 > /dev/null; }
serve e0 0 18241; serve e1 1 18242
ready 18241 && ready 18242 || { log "eval servers FAILED"; exit 1; }
log "eval servers up"
export DM_API_KEY=$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key})
cd $B/dmenv
run() { python3 -m dm env run --repo $R/$2 --tasks $R/$2-tasks.jsonl --split test --url http://127.0.0.1:$1 --model $3 --samples $4 \
  --temperature $5 --budget 2048 --answer-tokens 4096 --workers 6 --out $OUT/$6.jsonl > $OUT/$6.log 2>&1; log "$6: $(tail -1 $OUT/$6.log)"; }
for spec in more-itertools:mi markdown:md cachetools:ct tomli:tl; do
  repo=${spec%%:*}; t=${spec##*:}
  ( for p in 1 2; do run 18241 $repo stock 1 0 $t-stock-greedy-p$p & run 18241 $repo g24 1 0 $t-g24-greedy-p$p & wait; done ) &
  ( run 18242 $repo stock 4 0.6 $t-stock-t06 & run 18242 $repo g24 4 0.6 $t-g24-t06 & wait ) &
  wait
done
log "all done"
