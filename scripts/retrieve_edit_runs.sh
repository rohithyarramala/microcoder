#!/usr/bin/env bash
# Retrieve-then-edit experiment exactly as reported (fixed recipe, 3 seeds, evaluated once on the test splits).
set -euo pipefail
python scripts/baseline_retrieval.py            # retrieval results needed by the editor evaluation
python scripts/build_retedit.py                 # data/train_retedit.jsonl (leave-one-out retrieval on training data)
for sd in 0 1 2; do
  python -m microcoder.train --name s_re_s$sd --d 96 --layers 3 --heads 4 --tok data/tok2048_final.json \
    --mix gen+repair+ret --steps 1500 --lr 1e-3 --dropout 0.1 --seed $sd --init ckpt/s_s$sd.pt > logs_s_re_s$sd.txt 2>&1
  for sp in test_id test_ood; do
    python scripts/probe_retrieve_edit.py ckpt/s_re_s$sd.pt --split $sp --msg "retrieved example" --save results/s_re_s$sd/$sp.jsonl
  done
done
