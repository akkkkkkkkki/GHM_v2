#!/usr/bin/env bash
set -euo pipefail

# Submit full_big_text_bugfix_lowlr30k (380k -> 410k, 1e-5, 8x GPU) to the 3 priority-4 pools
# (robot-body H100, robot-dna H100, 具身大模型 H200) with shared race_owner.lockdir mutex.
# Requires a live qzcli login session (run `qzcli login` first if expired).

source /inspire/hdd/global_user/ky26130/.config/qzcli/env.sh 2>/dev/null || true
QZCLI="/inspire/hdd/global_user/ky26130/.local/bin/qzcli"
CMD="bash /inspire/hdd/global_user/ky26130/gen_hand_v2/train_sh/train_full_big_text_bugfix_lowlr30k.sh"
IMAGE="docker.sii.shaipower.online/inspire-studio/qy-ngc-pytorch:0813"
PRIORITY="${PRIORITY:-4}"
TAG="${TAG:-1222}"
DRY_FLAG=()
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  DRY_FLAG=(--dry-run)
fi

echo "=== [1/3] robot-body / 8xH100 (priority=${PRIORITY}) ==="
"$QZCLI" create \
  --name "ghm-v2-bugfix-lowlr30k-body-${TAG}" \
  --command "$CMD" \
  --workspace "ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6" \
  --project "project-c22088bf-0f78-43ba-9a21-891d33db9979" \
  --compute-group "lcg-4480b58c-3018-4e3c-8790-e27eda56f200" \
  --spec "7166bd2e-6cbe-4bd9-be38-762d11003e7f" \
  --instances 1 --shm 128 --priority "$PRIORITY" \
  --image "$IMAGE" --image-type SOURCE_PRIVATE --json "${DRY_FLAG[@]}"

echo "=== [2/3] robot-dna / 8xH100 (priority=${PRIORITY}) ==="
"$QZCLI" create \
  --name "ghm-v2-bugfix-lowlr30k-dna-${TAG}" \
  --command "$CMD" \
  --workspace "ws-9dcc0e1f-80a4-4af2-bc2f-0e352e7b17e6" \
  --project "project-6ee538a7-4c8b-410c-9653-77111474b204" \
  --compute-group "lcg-4480b58c-3018-4e3c-8790-e27eda56f200" \
  --spec "7166bd2e-6cbe-4bd9-be38-762d11003e7f" \
  --instances 1 --shm 128 --priority "$PRIORITY" \
  --image "$IMAGE" --image-type SOURCE_PRIVATE --json "${DRY_FLAG[@]}"

echo "=== [3/3] 具身大模型 / 8xH200 (priority=${PRIORITY}) ==="
"$QZCLI" create \
  --name "ghm-v2-bugfix-lowlr30k-emb-h200-${TAG}" \
  --command "$CMD" \
  --workspace "ws-a2836af9-fddd-40cc-b5b2-3d6df79d651a" \
  --project "project-4aeee1e2-1960-487e-a492-9c70c96fdf77" \
  --compute-group "lcg-875f1ead-413f-4756-a8f6-45d319402490" \
  --spec "cfd2a9eb-cd2e-4f69-94a1-5af7fa92d4c9" \
  --instances 1 --shm 128 --priority "$PRIORITY" \
  --image "$IMAGE" --image-type SOURCE_PRIVATE --json "${DRY_FLAG[@]}"
