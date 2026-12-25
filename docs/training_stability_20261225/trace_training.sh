#!/usr/bin/env bash
# Run from the repository root. Forward the original train.py arguments unchanged.
set -euo pipefail
if (( $# == 0 )) || [[ $1 == --help ]]; then
    echo "Usage: bash $0 --check | <train.py arguments>"
    exit 0
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p logs/diagnostics
out=$(mktemp -d "logs/diagnostics/training_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "GPU diagnostics: $out"
start=$(date +%s)
fields=timestamp,pci.bus_id,driver_version,temperature.gpu,temperature.memory,power.draw,power.draw.instant,power.limit,memory.used,utilization.gpu,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current
fields+=,clocks_event_reasons_counters.sw_power_cap,clocks_event_reasons_counters.sw_thermal_slowdown,clocks_event_reasons_counters.hw_thermal_slowdown,clocks_event_reasons_counters.hw_power_brake_slowdown

gpu_snapshot() {
    date -Is
    uname -r
    timeout 8s nvidia-smi -q | grep -E 'Driver Version|Product Name|Bus Id|GPU Recovery Action|Replays Since Reset|Replay Number Rollovers|Slowdown +:|Power Capping +:|Power Limit +:'
    grep -H TOTAL /sys/bus/pci/devices/*/aer_dev_* 2>/dev/null || true
}

gpu_snapshot > "$out/before.txt"
nvidia-smi --query-gpu="$fields" --format=csv > "$out/gpu.csv"
finish_trace() {
    local status=$?
    trap - EXIT
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    printf '%s\n' "$status" > "$out/exit_status.txt"
    journalctl -k -b 0 --no-pager -o short-iso-precise --since "@$start" \
        --grep='NVRM:|PCIe Bus Error|AER:|oom-kill|Out of memory|MCE:|Hardware Error' > "$out/kernel.log" || true
    gpu_snapshot > "$out/after.txt" || true
    exit "$status"
}
stdbuf -oL nvidia-smi --query-gpu="$fields" --format=csv,noheader -l 2 >> "$out/gpu.csv" 2> "$out/monitor.log" &
monitor=$!
trap finish_trace EXIT
if [[ $1 == --check ]]; then
    sleep 3
    kill -0 "$monitor"
    test "$(wc -l < "$out/gpu.csv")" -ge 3
    exit 0
fi

train=(./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py "$@")
printf '%q ' "${train[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
"${train[@]}" 2> >(tee "$out/stderr.log" >&2)
