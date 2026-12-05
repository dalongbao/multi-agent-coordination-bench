#!/usr/bin/env bash
# One-screen status of the sweep: driver, trials, model server, disk.
cd ~/mac-run
echo "== driver"; cat sweep-status.json 2>/dev/null; tail -3 sweep.log
echo "== finished trials with a reward: $(ls jobs/*/*/verifier/reward.* 2>/dev/null | wc -l)"
for f in jobs/*/*/verifier/reward.txt; do [ -f "$f" ] && echo "  $(echo $f | cut -d/ -f2) $(cat $f)"; done
echo "== agent exits in running trials"
for f in trial-logs/*.log; do n=$(grep -c "exited" $f); [ "$n" -gt 0 ] && echo "  $(basename $f .log): $n exits, last: $(grep exited $f | tail -1)"; done
echo "== vLLM"
grep -oE '"POST /v1/messages[^"]*" [0-9]{3}' vllm.log | awk '{print $NF}' | sort | uniq -c
grep -E "Chat template rejected|VLLMValidationError" vllm.log | sed 's/.*\] //' | sort | uniq -c | tail -5
grep -oE "Running: [0-9]+ reqs.*" vllm.log | tail -1 | cut -c1-200
echo "== disk"; df -h ~ /var/lib/docker | tail -2 | awk '{print "  " $6 " " $4 " free"}'
echo "== containers: $(docker ps -q | wc -l)"
