#!/usr/bin/env bash
# Launch one full-budget T4 (2.30e20 FLOPs) Looped R4 cell. The caller owns node assignments and reservations.
set -euo pipefail
cd "$(dirname "$0")/../.."
cell=${1:?expected l20, l20-shell, l24-shell, l28, l32, l36, or l36-shell}
case "$cell" in
  l20|l20-shell) default_batch=8 ;;
  l24-shell|l28|l32|l36|l36-shell) default_batch=4 ;;
  *) echo "unknown T4 Looped R4 cell: $cell" >&2; exit 2 ;;
esac
config="configs/scaling/looped_r4_t4/$cell.json"
py=${R4_PYTHON:-python}
export PYTHONPATH="$PWD${R4_MEGATRON:+:$R4_MEGATRON}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
mb=${R4_MICRO_BATCH:-$default_batch}
if [[ "${2:-}" == --plan && $# == 2 ]]; then
    exec "$py" -m nexttransformer.scaling.train_moe --dry-run --config "$config" --ep 8 --world-size 8 --micro-batch "$mb"
fi
[[ $# == 1 ]] || { echo "only --plan is accepted as a second argument" >&2; exit 2; }
: "${R4_OUTPUT_ROOT:?set a persistent output root dedicated to this group}" "${R4_RESOURCES:?set the pinned 2K resources}" "${R4_RUNTIME:?set the runtime directory}"
out="$R4_OUTPUT_ROOT/formal/$cell"
mkdir -p "$R4_OUTPUT_ROOT/logs" "$R4_OUTPUT_ROOT/exports"
exec 9>"$R4_OUTPUT_ROOT/.node-queue.lock"
flock -n 9 || { echo "a Looped R4 T4 cell already owns the node queue" >&2; exit 75; }
id="looped-r4-t4-$cell"
phase=$("$py" - "$out" <<'INNER_PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "run_status.json"
print(json.loads(p.read_text())["phase"] if p.exists() else "new")
INNER_PY
)
if [[ "$phase" != training_complete ]]; then
  resume=never
  [[ ! -f "$out/provenance.json" ]] || resume=auto
  knobs=(--cache-expert-weights)
  [[ "${R4_CACHE_EXPERTS:-1}" != 0 ]] || knobs=()
  "$py" -m torch.distributed.run --standalone --nproc_per_node=8 -m nexttransformer.scaling.train_moe \
    --config "$config" --output "$out" --resources "$R4_RESOURCES" --runtime-dir "$R4_RUNTIME" \
    --run-name "$id" --ep 8 --micro-batch "$mb" --eval-micro-batch "${R4_EVAL_MICRO_BATCH:-4}" \
    --recompute-policy "${R4_RECOMPUTE:-attention}" --recompute-layers -1 "${knobs[@]}" \
    --resume "$resume" --wandb-mode online --wandb-metrics full --wandb-project nextt-scaling \
    --wandb-group looped-r4-t4 --log-every 10 --keep-local 3 \
    2>&1 | tee "$R4_OUTPUT_ROOT/logs/$cell-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
fi
"$py" - "$out" <<'INNER_PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]) / "run_status.json"
phase = json.loads(p.read_text())["phase"] if p.exists() else "missing status"
if phase != "training_complete":
    print(f"cell not finished: {phase}", file=sys.stderr)
    sys.exit(75)
INNER_PY
tracking_url=$("$py" - "$out" <<'INNER_PY'
import json, pathlib, sys
from urllib.parse import quote
run = json.loads((pathlib.Path(sys.argv[1]) / "tracking.json").read_text())
parts = [quote(run[k], safe="") for k in ("entity", "project", "id")]
print(f"https://wandb.ai/{parts[0]}/{parts[1]}/runs/{parts[2]}")
INNER_PY
)
"$py" -m nexttransformer.scaling.export "$out" --config "$config" --id "$id" \
  --name "T4 Looped R4 $cell" --family looped --wandb "$tracking_url"
cp "results/scaling/runs/$id.json" "$R4_OUTPUT_ROOT/exports/$id.json"
