#!/usr/bin/env bash

set -euo pipefail

mode=${1:-}
if [[ $# -ne 2 || ( $mode != --smoke-check && $mode != --smoke-train && $mode != --smoke-cmve && $mode != --smoke-cfpo ) ||
    ${2:-} != /* || ! -d ${2:-} ]]; then
    echo "Usage: bash run_thinking_smoke.sh {--smoke-check|--smoke-train|--smoke-cmve|--smoke-cfpo} /absolute/personal/runs" >&2
    exit 2
fi

case "$mode" in
    --smoke-cmve) run_name=thinking-cmve-smoke ;;
    --smoke-cfpo) run_name=thinking-cfpo-smoke ;;
    *) run_name=thinking-grpo-smoke ;;
esac
run_dir=$(mktemp -d -- "$2/$run_name.XXXXXXXX")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
launcher="$script_dir/qwen3_vl_2b_GRPO-math.sh"
echo "Smoke run directory: $run_dir"

export SWANLAB_LOG_DIR="$run_dir/swanlab"
overrides=(
    data.train_max_samples=32
    data.val_max_samples=8
    data.train_batch_size=4
    data.val_batch_size=8
    actor_rollout_ref.actor.ppo_mini_batch_size=4
    trainer.total_training_steps=2
    trainer.val_before_train=True
    trainer.test_freq=2
    trainer.save_freq=2
    trainer.resume_mode=disable
    "hydra.run.dir='$run_dir/hydra'"
    "trainer.experiment_name=${run_dir##*/}"
    "trainer.default_local_dir='$run_dir/checkpoints'"
    "trainer.rollout_data_dir='$run_dir/rollouts'"
    "trainer.validation_data_dir='$run_dir/validation'"
)
if [[ $mode == --smoke-cmve || $mode == --smoke-cfpo ]]; then
    overrides+=(+algorithm.cmve_log_prob_layer=12)
fi
if [[ $mode == --smoke-cfpo ]]; then
    overrides+=(+actor_rollout_ref.actor.cmve_kl_coef=0.02)
fi

printf '%s\n' "${overrides[@]}" > "$run_dir/requested-overrides.txt"
source_files=(
    "$launcher" "${BASH_SOURCE[0]}" "$script_dir/format_prompt/math.jinja"
    "$script_dir/reward_function/math.py" "$script_dir/datasets_math_train.json"
    "$script_dir/datasets_math_val.json"
)
if [[ $mode == --smoke-cmve || $mode == --smoke-cfpo ]]; then
    repo=$(cd -- "$script_dir/../.." && pwd)
    source_files+=(
        "$repo/verl/models/transformers/qwen3_vl.py"
        "$repo/verl/models/transformers/qwen3_vl_cmve.py"
        "$repo/verl/trainer/config/algorithm.py"
        "$repo/verl/trainer/main_ppo.py"
        "$repo/verl/trainer/ppo/v1/trainer_base.py"
        "$repo/verl/workers/config/actor.py"
        "$repo/verl/workers/engine/fsdp/transformer_impl.py"
        "$repo/verl/workers/engine_workers.py"
        "$repo/verl/workers/utils/losses.py"
    )
fi
sha256sum "${source_files[@]}" > "$run_dir/source-sha256.txt"
bash "$launcher" "${overrides[@]}" --cfg job --resolve > "$run_dir/resolved-config.yaml"

if [[ $mode != --smoke-check ]]; then
    bash "$launcher" "${overrides[@]}" 2>&1 | tee "$run_dir/training.log"
fi
