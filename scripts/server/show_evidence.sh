#!/bin/bash
# One-screen record of what ran on the GPU server under this account (for screenshots / Q&A).
# Run on the server:   bash /scratch/$(whoami)/evidti/code/scripts/server/show_evidence.sh
# Sections: 1 who/where, 2 job history, 3 GPU used, 4 finished runs, 5 one training log, 6 results.
W=/scratch/$(whoami)/evidti
RUNS=$W/EviDTI/runs_v2
line() { printf '\n===== %s =====\n' "$1"; }

line "1. account, host, time"
echo "user: $(whoami)   host: $(hostname)   now: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "project: your_project_code   workspace: $W"

line "2. PBS job history (qstat -x)"
qstat -x -u "$(whoami)" 2>/dev/null | grep -E "Job ID|evidti"

line "3. GPU reported inside a training job"
grep -h -m1 -A1 "name, memory.total" $W/pbs_logs/* 2>/dev/null | head -2

line "4. finished runs (metrics.json timestamps)"
ls -l --time-style='+%Y-%m-%d %H:%M' $RUNS/*/metrics.json 2>/dev/null \
  | awk '{print $6, $7, $8}' | sed "s#$RUNS/##; s#/metrics.json##" | sort | column -t | head -40
echo "total finished: $(ls $RUNS/*/metrics.json 2>/dev/null | wc -l)"

line "5. end of one training log (prottrans, clustered cold-target, fold 0)"
grep "\[Epoch" $RUNS/logs/prottrans_cold_target_f0_s1.log | tail -3
tail -9 $RUNS/logs/prottrans_cold_target_f0_s1.log | grep -E '"(auroc|aupr|f1|mcc)"'

line "6. test AUROC per run (seed 1)"
for f in $RUNS/*_s1/metrics.json; do
  t=${f%/metrics.json}; t=${t##*/}
  [[ $t == paper_* ]] && continue
  printf "%-36s %s\n" "$t" "$(grep -o '"auroc": [0-9.]*' "$f" | cut -c10-15)"
done
