#!/usr/bin/env bash
# What is the GPU VM doing? Run from your laptop:  scripts/vm_status.sh [vm-name] [zone]
# Shows VM state, GPU use, running AdaptAI jobs, the newest log, and any finished-job markers (XXX_EXIT=<code>,
# 0 = success). LINES=40 scripts/vm_status.sh shows more log lines.
NAME=${1:-adaptai-a100}; ZONE=${2:-us-central1-a}; PROJECT=${PROJECT:-adaptai-coms4995}
gcloud compute instances list --project "$PROJECT" --filter="name=$NAME" \
  --format="table(name,zone.basename(),status,scheduling.provisioningModel)"
gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet --command "
  echo '--- GPU (utilization, memory used / total)'
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
  echo '--- running jobs'
  ps -eo etime,args | grep -E 'python -m adaptai\.|scripts/[a-z_]+\.sh' | grep -vE 'grep|bash -c' | cut -c1-140 || true
  LOG=\$(ls -t ~/*.log ~/adaptai/logs/*.log 2>/dev/null | head -1)
  echo \"--- newest log: \$LOG\"
  grep -vE 'it/s\]|^\s*$' \"\$LOG\" | tail -${LINES:-15}
  echo '--- finished jobs (exit code 0 = success)'
  grep -H '_EXIT=' ~/*.log 2>/dev/null || echo '(none yet)'
" 2>/dev/null
