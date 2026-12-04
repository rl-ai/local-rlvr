#!/bin/bash
# Run 25 (2026-12-04; restarted 10:58 UTC with vLLM disk_offload: two RAM-offloaded servers exhausted host RAM): GRPO on Qwen4-35B-A3B on codebase tasks. Waits for the Qwen4 serving test; GLM stopped for the
# whole run and restored on any exit.
#   1. difficulty filter: stock Qwen4 answers every training task 8 times at T=1.0; keep 1-7 of 8 (stop if < 40)
#   2. smoke step, then GRPO (200 steps, 30 h cap); trainer GPU0, BF16 vLLM sampler with hot-loaded LoRA on GPU1
#   3. stock vs step 100 and step 200 on the 99 held-out commits, the qualifying training tasks and HumanEval
set -u
B=~/workspaces/build; CD=$B/codedemo; R=$B/repos; O=$B/run25; BASE=$B/sft/models/qwen4-35b-a3b-hf
IMG=vllm/vllm-openai:qwen4-x86_64-cu132; PY=$B/sft/q4-venv/bin/python
log() { echo "$(date -u +%FT%TZ) $*"; }
until grep -qE "^[0-9T:-]+Z (all done$|.*FAILED)" $B/qwen4/ple.log 2>/dev/null; do sleep 60; done
log "serving test finished: $(tail -1 $B/qwen4/ple.log)"; sleep 60
mkdir -p $O/adapters $O/smoke
cleanup() { docker rm -f r25a r25b >/dev/null 2>&1; docker start glm53-fp4 >/dev/null 2>&1 && log "GLM starting"; }
docker stop glm53-fp4 >/dev/null 2>&1; log "GLM stopped"; trap cleanup EXIT
ready() { K=$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key}); for i in $(seq 1 180); do curl -s -m 5 -H "Authorization: Bearer $K" localhost:$1/v1/models | grep -q '"id"' && { unset K; return 0; }; sleep 10; done; unset K; return 1; }
serve() { # name gpu port extra-lora-modules
  docker run -d --name $1 --init --device nvidia.com/gpu=$2 --network host --ipc host -e VLLM_API_KEY="$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key})" \
    -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True -v $BASE:/models/m:ro -v $O/adapters:/adapters/run:ro -v $O/smoke:/adapters/smoke:ro \
    $IMG /models/m --served-model-name stock --host 127.0.0.1 --port $3 --trust-remote-code --reasoning-parser qwen3 \
    --max-model-len 16384 --gpu-memory-utilization 0.92 --max-num-seqs 48 --enable-lora --max-lora-rank 16 --max-loras 2 \
    --engram-config '{"disk_offload": true}' ${4:-} > /dev/null; }
export DM_FORCE_MODE=tokens
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1   # no Hub kernel downloads (expired token broke smoke 2026-12-04)
export DM_API_KEY=$(cat ${RLVR_KEY_FILE:-$HOME/.config/rlvr/key})
# ---- 1. difficulty filter (both GPUs); skipped when a finished filter is on disk ----
if [ -s $O/qualifying25.json ]; then
  serve r25b 1 18452; ready 18452 || { log "sampler server FAILED"; exit 1; }
  log "filter already done: $(cat $O/qualify.log)"
else
serve r25a 0 18451; serve r25b 1 18452
ready 18451 && ready 18452 || { log "filter servers FAILED: $(docker logs r25a 2>&1 | grep -m1 -iE 'error' | cut -c1-240)"; exit 1; }
log "filter servers up"
cd $B/dmenv
filt() { python3 -m dm env run --repo $R/$2 --tasks $R/$2-tasks.jsonl --split train --url http://127.0.0.1:$1 --model stock --samples 8 \
  --temperature 1.0 --budget 4096 --answer-tokens 2048 --workers 8 --out $O/$3-stock-train8.jsonl > $O/$3-stock-train8.log 2>&1; log "filter $3: $(tail -1 $O/$3-stock-train8.log)"; }
( filt 18451 more-itertools mi ) & ( filt 18452 markdown md; filt 18452 cachetools ct; filt 18452 tomli tl ) & wait
python3 $CD/qualify25.py $O > $O/qualify.log 2>&1; log "filter: $(cat $O/qualify.log)"
NQ=$(python3 -c "import json;print(len(json.load(open('$O/qualifying25.json'))))")
[ "$NQ" -ge 40 ] || { log "only $NQ qualifying tasks (< 40): run 25 stops after step 1 as pre-registered; FAILED"; exit 1; }
docker rm -f r25a >/dev/null 2>&1
fi
# ---- 2. GRPO: sampler on GPU1 (r25b stays up), trainer on GPU0 ----
cd $CD
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY grpo25.py --base $BASE --qualifying $O/qualifying25.json --repos $R --out $O/smoke --adapter-prefix /adapters/smoke \
  --vllm http://127.0.0.1:18452 --steps 1 --batch 2 --group 2 > $O/smoke.log 2>&1
grep -q '"step": 1' $O/smoke.log || { log "smoke FAILED: $(grep -m1 -aoE '[A-Za-z]+Error.*' $O/smoke.log | cut -c1-240)"; exit 1; }
log "smoke ok: $(grep -a '"step": 1' $O/smoke.log); $(grep -a trainable_params $O/smoke.log)"
$PY grpo25.py --base $BASE --qualifying $O/qualifying25.json --repos $R --out $O/adapters --adapter-prefix /adapters/run \
  --vllm http://127.0.0.1:18452 --steps 200 --hours 30 > $O/train.log 2>&1
LAST=$(ls -d $O/adapters/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
log "GRPO ended at step ${LAST:-none}: $(grep -a '^{"step' $O/train.log | tail -1)"
[ "${LAST:-0}" = "200" ] || { log "did not reach step 200; FAILED"; exit 1; }
unset CUDA_VISIBLE_DEVICES
docker rm -f r25b >/dev/null 2>&1
# ---- 3. same-conditions eval: stock, step 100, step 200 on one server per GPU ----
LM="--lora-modules g100=/adapters/run/step-100 g200=/adapters/run/step-200"
serve r25a 0 18451 "$LM"; serve r25b 1 18452 "$LM"
ready 18451 && ready 18452 || { log "eval servers FAILED"; exit 1; }
log "eval servers up"
cd $B/dmenv
ev() { python3 -m dm env run --repo $R/$2 --tasks $R/$2-tasks.jsonl --split test --url http://127.0.0.1:$1 --model $3 --samples $4 \
  --temperature $5 --budget 4096 --answer-tokens 2048 --workers 6 --out $O/eval/$6.jsonl > $O/eval/$6.log 2>&1; log "$6: $(tail -1 $O/eval/$6.log)"; }
trn() { python3 -m dm env run --repo $R/$2 --tasks $O/q-$2-tasks.jsonl --split train --url http://127.0.0.1:$1 --model $3 --samples 8 \
  --temperature 1.0 --budget 4096 --answer-tokens 2048 --workers 6 --out $O/eval/$4.jsonl > $O/eval/$4.log 2>&1; log "$4: $(tail -1 $O/eval/$4.log)"; }
mkdir -p $O/eval
python3 - <<EOF
import json
q = {(x["repo"], x["sha"]) for x in json.load(open("$O/qualifying25.json"))}
for repo in ["more-itertools", "markdown", "cachetools", "tomli"]:
    with open(f"$O/q-{repo}-tasks.jsonl", "w") as f:
        for l in open(f"$R/{repo}-tasks.jsonl"):
            t = json.loads(l)
            if t.get("split") == "train" and (repo, t["sha"]) in q: f.write(l)
EOF
for m in stock g100 g200; do
  ( for spec in more-itertools:mi markdown:md cachetools:ct tomli:tl; do repo=${spec%%:*}; t=${spec##*:}
      ev 18451 $repo $m 1 0 $t-$m-greedy-p1; ev 18451 $repo $m 1 0 $t-$m-greedy-p2; done ) &
  ( for spec in more-itertools:mi markdown:md cachetools:ct tomli:tl; do repo=${spec%%:*}; t=${spec##*:}
      ev 18452 $repo $m 4 1.0 $t-$m-t10; trn 18452 $repo $m $t-$m-train8; done ) &
done
wait
for m in stock g100 g200; do $PY $CD/diag_general25.py http://127.0.0.1:18451 $m $O/eval/general-$m 4096 > $O/eval/general-$m.log 2>&1 & done; wait
log "general done"
unset DM_API_KEY
log "all done"
