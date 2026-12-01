#!/usr/bin/env bash
# Minimal end-to-end walkthrough of the training API.
# Requires: curl, python3 (only for pretty-printing JSON).
set -euo pipefail

API="${PUMP_API:-http://localhost:8000}"
pp() { python3 -m json.tool; }

echo "# 0. Reset to a fresh model"
curl -s -X POST "$API/admin/reset" | pp

echo "# 1. Give batch-000 a 400 ms compute delay (simulates a slow worker)"
curl -s -X POST "$API/batches/batch-000/delay" \
     -H 'content-type: application/json' -d '{"delay_ms": 400}' | pp

echo "# 2. Worker A claims batch-000 (slow) and gets a job id"
JOB_A=$(curl -s -X POST "$API/claim" -H 'content-type: application/json' \
  -d '{"worker_id":"worker-A","batch_id":"batch-000"}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
echo "job A = $JOB_A"

echo "# 3. Worker B races ahead with two quick batches (versions 1 and 2)"
for B in batch-001 batch-002; do
  J=$(curl -s -X POST "$API/claim" -H 'content-type: application/json' \
      -d "{\"worker_id\":\"worker-B\",\"batch_id\":\"$B\"}" \
      | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
  curl -s -X POST "$API/submit" -H 'content-type: application/json' \
       -d "{\"worker_id\":\"worker-B\",\"job_id\":\"$J\"}" | pp
done

echo "# 4. Worker A submits a gradient computed 2 steps ago -> recompute required"
curl -s -X POST "$API/submit" -H 'content-type: application/json' \
     -d "{\"worker_id\":\"worker-A\",\"job_id\":\"$JOB_A\"}" | pp

echo "# 5. Recompute batch-000 at the latest weights and apply it"
JOB_R=$(curl -s -X POST "$API/claim" -H 'content-type: application/json' \
  -d '{"worker_id":"worker-A","batch_id":"batch-000","phase":"recompute"}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
curl -s -X POST "$API/submit" -H 'content-type: application/json' \
     -d "{\"worker_id\":\"worker-A\",\"job_id\":\"$JOB_R\"}" | pp

echo "# 6. Resubmitting the same job is idempotent (same update_step)"
curl -s -X POST "$API/submit" -H 'content-type: application/json' \
     -d "{\"worker_id\":\"worker-A\",\"job_id\":\"$JOB_R\"}" | pp

echo "# 7. Inspect model weights and per-batch versions"
curl -s "$API/model" | pp
curl -s "$API/batches/batch-000" | pp

echo "# 8. Predict the next amplitude from the last window"
curl -s -X POST "$API/predict" -H 'content-type: application/json' -d '{}' | pp

echo "# 9. /model returns the full-dataset MSE for its own version"
curl -s "$API/model" | pp

echo "# 10. Inject one scoring failure, then apply a batch: the update still"
echo "#     takes effect and the response carries update_step + score_error."
curl -s -X POST "$API/admin/score-fault" -H 'content-type: application/json' \
     -d '{"fail_next":1,"message":"demo outage"}' | pp
JOB_F=$(curl -s -X POST "$API/claim" -H 'content-type: application/json' \
  -d '{"worker_id":"worker-A","batch_id":"batch-005"}' \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
curl -s -X POST "$API/submit" -H 'content-type: application/json' \
     -d "{\"worker_id\":\"worker-A\",\"job_id\":\"$JOB_F\"}" | pp
echo "# 11. Resubmit the same job: recovers that step's MSE, batch still applied once"
curl -s -X POST "$API/submit" -H 'content-type: application/json' \
     -d "{\"worker_id\":\"worker-A\",\"job_id\":\"$JOB_F\"}" | pp

echo "# 12. Concurrent readers of the same step share one scoring"
curl -s "$API/model" | python3 -c \
  'import sys,json; d=json.load(sys.stdin); print({k:d["stats"][k] for k in d["stats"] if k.startswith("score")})'
