#!/usr/bin/env bash

set -euo pipefail

# 设置环境变量
export DATA_ROOT=/data3/vla-reasoning/dataset/bdv2_tfrecord
export SAVE_DIR=/data3/vla-reasoning/exp/bdv2_runs

# 检查路径是否存在
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "[ERROR] DATA_ROOT 路径不存在：$DATA_ROOT" >&2
  exit 1
fi

mkdir -p "$SAVE_DIR"

# 算法与任务列表
ALGOS=(
  # "bc"
  # "gc_bc"
  "gc_ddpm_bc"
)

TASKS=(
  # "open_microwave"
  "put_in_pot_lid"
  # "remove_pot_lid"
)

# 可按需追加通用额外参数（留空则不追加）
EXTRA_ARGS=${EXTRA_ARGS:-}

echo "[INFO] DATA_ROOT=$DATA_ROOT"
echo "[INFO] SAVE_DIR=$SAVE_DIR"

for algo in "${ALGOS[@]}"; do
  for task in "${TASKS[@]}"; do
    run_name="${algo}_${task}_bdv2"
    echo "[RUN ] algo=${algo} task=${task} name=${run_name}"

    DECAY_FLAG=""
    case "$algo" in
      bc|gc_bc)
        DECAY_FLAG="--config.agent_kwargs.decay_steps=200000"
        ;;
      gc_ddpm_bc)
        DECAY_FLAG="--config.agent_kwargs.actor_decay_steps=200000"
        ;;
      *)
        DECAY_FLAG=""
        ;;
    esac

    python experiments/train.py \
      --name "${run_name}" \
      --config "experiments/configs/train_config.py:${algo}" \
      --bridgedata_config "experiments/configs/data_config.py:${task}" \
      --config.data_path "$DATA_ROOT" \
      --config.save_dir "$SAVE_DIR" \
      --config.batch_size 128 \
      --config.num_steps=100000 \
      --config.save_interval=10000 \
      ${DECAY_FLAG} \
      ${EXTRA_ARGS}

    echo "[DONE] ${run_name} 完成"
  done
done

echo "[ALL DONE] 实验全部完成"


