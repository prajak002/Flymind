#!/usr/bin/env bash
# After the 300M backbones finish: clinical fine-tuning (FlyFormer + transformer control), inference cost,
# QIRA-Fly fit/eval, the Excel workbook, then the Streamlit app on port 8501.
set -uo pipefail
cd /workspace/Flymind
source /venv/main/bin/activate
export HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
LOG=status_pipeline.log
step () { echo "[$(date)] $*" >> $LOG; }
until grep -q "ALL DONE" status_300m.log 2>/dev/null; do sleep 60; done
step "backbones done"
for m in flyformer:s-flyformer-1 transformer:s-transformer-5L; do
  name=${m%%:*}; run=${m##*:}
  python src/flytasks.py train --ckpt runs_300m/$run/pretrain/final.pt --out tasks/$name > tasks/$name.train.log 2>&1 &
done
wait
step "tasks trained: $(ls tasks/*/tasks.pt | tr '\n' ' ')"
python src/flytasks.py bench --out tasks/flyformer > tasks/flyformer.bench.log 2>&1
python src/flytasks.py bench --out tasks/transformer > tasks/transformer.bench.log 2>&1
step "bench done"
for h in 3 4 6; do python src/flyqira.py fit --tasks tasks/flyformer --hop $h > tasks/qira_fit_hop$h.log 2>&1; done
python src/flyqira.py eval --tasks tasks/flyformer --hop 4 > tasks/qira_eval_hop4.log 2>&1
python src/flyqira.py eval --tasks tasks/flyformer --hop 6 --budgets 0.8,0.9 > tasks/qira_eval_hop6.log 2>&1
step "qira done"
python src/make_workbook.py --out reports/FlyMind_FlyFormer_Results.xlsx > reports/workbook.log 2>&1
python /workspace/xlsx_scripts/recalc.py reports/FlyMind_FlyFormer_Results.xlsx 180 >> reports/workbook.log 2>&1
step "workbook done"
nohup streamlit run app/flymind_app.py --server.port 8501 --server.headless true > app.log 2>&1 &
step "app on 8501"
