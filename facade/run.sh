#!/usr/bin/env bash
# DECOR-GAN on facades: every step, run from anywhere (it cds to the repository root).
#
#   bash facade/run.sh setup            .venv with the packages + build the original cutils helper (once)
#   bash facade/run.sh data             facade cases -> data/facade/ + splits/ (original layout)
#   bash facade/run.sh show B006_mixAB  3D window of a case / building / facade/examples/my_building.json
#   bash facade/run.sh check            2-epoch training on 2 buildings x 4 styles (is everything wired?)
#   bash facade/run.sh train            the original training command (EPOCHS=20)
#   bash facade/run.sh test             the original --prepvox on the 2 held-out buildings
#   bash facade/run.sh ui               the original --ui window (as in the GUI demo video): hover the style map, rotate the output
#   bash facade/run.sh evaluate         measure the outputs, 3D viewers, validation report
#   bash facade/run.sh preview <step>   re-show a step's summary page
#   bash facade/run.sh notebooks        rewrite facade/notebooks/: every .py as a notebook to read cell by cell
#
# Every step prints the exact original command it runs, writes facade/preview/<step>.html and opens it
# (PREVIEW_OPEN=0 to only print). Logs: facade/logs/<step>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
EPOCHS=${EPOCHS:-20}
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1   # print progress as it happens (output piped to tee is otherwise held back)
# CPU by default: MPS caches 2-4 GB per input shape and runs out of memory on the many facade shapes.
# DEVICE=mps uses the Apple GPU (fine for the small check, not for train).
export FACADE_DEVICE=${DEVICE:-cpu}
mkdir -p facade/logs

need_venv() { [ -x "$PY" ] || { echo "no .venv yet: run  bash facade/run.sh setup"; exit 1; }; }
need_data() { [ -f data/facade/export.json ] || { echo "no data yet: run  bash facade/run.sh data"; exit 1; }; }
preview() {
  local open=""; [ "${PREVIEW_OPEN:-1}" = "1" ] && open="--open"
  python3 facade/facade.py preview "$1" $open || true
}
run() { echo "+ $*"; "$@"; }

STYLE=style_facade_20
step=${1:-help}
case "$step" in
  setup)
    [ -x "$PY" ] || run python3 -m venv .venv
    run "$PY" -m pip install --upgrade pip
    run "$PY" -m pip install -r facade/requirements.txt
    run "$PY" setup.py build_ext --inplace            # the original build of cutils.pyx
    preview setup ;;
  data)
    need_venv
    run "$PY" facade/facade.py data "${@:2}" 2>&1 | tee facade/logs/data.log
    preview data ;;
  show)
    [ -n "${2:-}" ] || { echo "usage: bash facade/run.sh show B006_mixAB | B006 | facade/examples/my_building.json"; exit 1; }
    python3 facade/facade.py show "${@:2}" ;;
  check)
    need_venv; need_data
    run "$PY" main.py --data_style style_facade_check --data_content content_facade_check --data_dir ./data/facade/ \
      --alpha 0.5 --beta 10.0 --input_size 32 --output_size 128 --asymmetry --train --epoch 2 \
      --sample_dir samples/check 2>&1 | tee facade/logs/check.log
    preview check ;;
  train)
    need_venv; need_data
    run "$PY" main.py --data_style $STYLE --data_content content_facade_train --data_dir ./data/facade/ \
      --alpha 0.5 --beta 10.0 --input_size 32 --output_size 128 --asymmetry --train --epoch "$EPOCHS" \
      --sample_dir samples/train 2>&1 | tee facade/logs/train.log
    preview train ;;
  test)
    need_venv; need_data
    rm -rf output_for_eval
    run "$PY" main.py --data_style $STYLE --data_content content_facade_test --data_dir ./data/facade/ \
      --input_size 32 --output_size 128 --asymmetry --prepvox 2>&1 | tee facade/logs/test.log
    preview test ;;
  ui)
    need_venv; need_data
    [ -f splits/content_facade_ui.txt ] || cat splits/content_facade_{test,dev,train}.txt > splits/content_facade_ui.txt
    mkdir -p samples/ui
    echo "Left: output (drag to rotate). Right: style map: hover to preview (on a style picture = that style, between = a blend of the 3 nearest). Bottom: buildings (click one). Space quits."
    echo "The first start computes a t-SNE map and renders the 20 styles: allow a minute or two. Each new blend takes ~1 s, a visited one is instant."
    # the GUI uses the Apple GPU by default: one input shape only, so the MPS memory problem of training does not arise
    FACADE_DEVICE=${DEVICE:-mps} run "$PY" main.py --data_style $STYLE --data_content content_facade_ui --data_dir ./data/facade/ \
      --input_size 32 --output_size 128 --asymmetry --ui --sample_dir samples/ui 2>&1 | tee facade/logs/ui.log ;;
  evaluate)
    need_venv
    run "$PY" facade/facade.py evaluate --data_style $STYLE --data_content content_facade_test 2>&1 | tee facade/logs/evaluate.log || true
    preview evaluate ;;
  notebooks)
    run python3 facade/toolkit/make_notebooks.py ;;
  preview)
    PREVIEW_OPEN=${PREVIEW_OPEN:-1} preview "${2:?usage: bash facade/run.sh preview setup|data|check|train|test|evaluate}" ;;
  *)
    sed -n '2,16p' facade/run.sh | sed 's/^# \{0,1\}//' ;;
esac
