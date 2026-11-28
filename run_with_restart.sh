#!/bin/bash
# Run compute_scores.py and restart it if its log stops growing for 240 s
# (reads from the public bucket occasionally hang). Results are resumable.
cd "$(dirname "$0")"
touch compute.log
while true; do
  python compute_scores.py >> compute.log 2>&1 & PID=$!
  last=$(stat -c %s compute.log); idle=0
  while kill -0 $PID 2>/dev/null; do
    sleep 20; now=$(stat -c %s compute.log)
    if [ "$now" == "$last" ]; then idle=$((idle+20)); else idle=0; last=$now; fi
    if [ $idle -ge 240 ]; then echo "restart after hang $(date)" >> compute.log; kill $PID; sleep 2; break; fi
  done
  grep -q "ALL DONE" compute.log && break
done
