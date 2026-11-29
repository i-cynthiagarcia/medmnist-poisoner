#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if (($# != 1)); then
  echo "Usage: $0 <organ-dataset>" >&2
  exit 2
fi

dataset="$1"
case "$dataset" in
  organamnist|organcmnist|organsmnist) ;;
  *)
    echo "Unsupported dataset: $dataset" >&2
    echo "Choose organamnist, organcmnist, or organsmnist." >&2
    exit 2
    ;;
esac
if ! command -v python >/dev/null 2>&1; then
  echo "Python is not available in PATH." >&2
  exit 127
fi
if ! command -v flwr >/dev/null 2>&1; then
  echo "Flower CLI 'flwr' is not available in PATH; activate the project environment first." >&2
  exit 127
fi

num_clients="${NUM_CLIENTS:-20}"
num_rounds="${NUM_SERVER_ROUNDS:-5}"
local_epochs="${LOCAL_EPOCHS:-1}"
learning_rate="${LEARNING_RATE:-0.1}"
batch_size="${BATCH_SIZE:-32}"
read -r -a seeds <<< "${SEEDS:-42 43 44 45 46}"
read -r -a poisoned_client_counts <<< "${POISONED_CLIENT_COUNTS:-4}"
read -r -a patch_sizes <<< "${PATCH_SIZES:-6}"
read -r -a intensities <<< "${INTENSITIES:-1.0}"

if [[ ! "$num_clients" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_CLIENTS must be a positive integer." >&2
  exit 2
fi
if [[ ! "$num_rounds" =~ ^[1-9][0-9]*$ || ! "$local_epochs" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_SERVER_ROUNDS and LOCAL_EPOCHS must be positive integers." >&2
  exit 2
fi
for count in "${poisoned_client_counts[@]}"; do
  if [[ ! "$count" =~ ^[1-9][0-9]*$ ]] || ((count > num_clients)); then
    echo "Each POISONED_CLIENT_COUNTS value must be in 1..NUM_CLIENTS." >&2
    exit 2
  fi
done
for seed in "${seeds[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "SEEDS values must be non-negative integers." >&2
    exit 2
  fi
done
for patch_size in "${patch_sizes[@]}"; do
  if [[ ! "$patch_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "PATCH_SIZES values must be positive integers." >&2
    exit 2
  fi
done
python - "${intensities[@]}" <<'PY'
import math
import sys

for value in sys.argv[1:]:
    try:
        intensity = float(value)
    except ValueError as error:
        raise SystemExit(f"Invalid overlay intensity: {value}") from error
    if not math.isfinite(intensity) or not -1.0 <= intensity <= 1.0:
        raise SystemExit("INTENSITIES values must be between -1.0 and 1.0.")
PY

results_root="${RESULTS_DIR:-results/poisoning/overlay}"
models_root="${MODELS_DIR:-models/poisoning/overlay}"
generation_id="${GENERATION_ID:-generation-v3}"
protocol_id="${PROTOCOL_ID:-protocol-v1}"
if [[ ! "$generation_id" =~ ^generation-v[0-9]+$ ]]; then
  echo "GENERATION_ID must use the form generation-vN." >&2
  exit 2
fi
if [[ ! "$protocol_id" =~ ^protocol-v[0-9]+$ ]]; then
  echo "PROTOCOL_ID must use the form protocol-vN." >&2
  exit 2
fi
execution_id="${EXECUTION_ID:-}"
if [[ -z "$execution_id" ]]; then
  highest_run=0
  for run_path in \
    "$results_root/$generation_id/$protocol_id"/run-* \
    "$models_root/$generation_id/$protocol_id"/run-*; do
    [[ -e "$run_path" ]] || continue
    run_name="${run_path##*/}"
    if [[ "$run_name" =~ ^run-([0-9]+)$ ]]; then
      run_number=$((10#${BASH_REMATCH[1]}))
      if ((run_number > highest_run)); then
        highest_run="$run_number"
      fi
    fi
  done
  execution_id="run-$((highest_run + 1))"
elif [[ ! "$execution_id" =~ ^run-[0-9]+$ ]]; then
  echo "EXECUTION_ID must use the form run-N." >&2
  exit 2
fi
results_dir="$results_root/$generation_id/$protocol_id/$execution_id"
models_dir="$models_root/$generation_id/$protocol_id/$execution_id"
if [[ -e "$results_dir" || -e "$models_dir" ]]; then
  echo "Protocol execution output path already exists: $protocol_id/$execution_id" >&2
  echo "Choose a new EXECUTION_ID or different output roots." >&2
  exit 1
fi

mkdir -p "$results_dir" "$models_dir"
experiment_count=$((${#seeds[@]} * (1 + ${#poisoned_client_counts[@]} * ${#patch_sizes[@]} * ${#intensities[@]})))
echo "Starting $experiment_count overlay-poisoning runs under $generation_id/$protocol_id/$execution_id"

run_experiment() {
  local seed="$1"
  local poisoned_clients="$2"
  local patch_size="$3"
  local intensity="$4"
  flwr run . \
    --federation-config "num-supernodes=$num_clients" \
    --run-config "experiment-type=\"overlay\" dataset=\"$dataset\" seed=$seed num-clients=$num_clients num-server-rounds=$num_rounds local-epochs=$local_epochs learning-rate=$learning_rate batch-size=$batch_size poison-num-clients=$poisoned_clients overlay-patch-size=$patch_size overlay-intensity=$intensity evaluate-test=false generation-id=\"$generation_id\" protocol-id=\"$protocol_id\" execution-id=\"$execution_id\" results-dir=\"$results_root\" models-dir=\"$models_root\"" \
    --stream
}

for seed in "${seeds[@]}"; do
  run_experiment "$seed" 0 "${patch_sizes[0]}" "${intensities[0]}"
  for poisoned_clients in "${poisoned_client_counts[@]}"; do
    for patch_size in "${patch_sizes[@]}"; do
      for intensity in "${intensities[@]}"; do
        run_experiment "$seed" "$poisoned_clients" "$patch_size" "$intensity"
      done
    done
  done
done
