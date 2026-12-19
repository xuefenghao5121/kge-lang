#!/usr/bin/env bash
# 一次跑完全部实验：基线校准 → M1 自检 → E1 / E1b / E2 / E3 / E5。
# 用法（任意目录）：
#   bash proto/experiments/run_all.sh [--perf] [--skip-baseline] [--skip-selfcheck] [--freq-probe] [实验名 ...]
#     --perf           先用 sudo 把 CPU governor 切到 performance，结束时无论成败都恢复原设置
#     --skip-baseline  不重做基线校准（复用 data/baseline.json 里已有的）
#     --skip-selfcheck 跳过 M1 自检
#     --freq-probe     最后测一次全核/单核任务耗时之比，写进 env_report.md
#     实验名           缺省是 e1 e1b e2 e3 e5；只写 none 表示不跑实验
# 中断后用同一个命令续跑，已完成的运行会跳过。
set -euo pipefail
cd "$(dirname "$0")/../.."

GOVERNOR_RESTORE=""
restore_governor() {
  if [ -n "$GOVERNOR_RESTORE" ]; then
    if sudo -n cpupower frequency-set -g "$GOVERNOR_RESTORE" >/dev/null 2>&1; then
      echo "[run_all] governor 已恢复为 $GOVERNOR_RESTORE"
    else
      echo "[run_all] 恢复 governor 失败，请手动执行：sudo cpupower frequency-set -g $GOVERNOR_RESTORE"
    fi
  fi
}
trap restore_governor EXIT

PERF=0 SKIP_BASELINE=0 SKIP_SELFCHECK=0 FREQ_PROBE=0
EXPERIMENTS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --perf) PERF=1 ;;
    --skip-baseline) SKIP_BASELINE=1 ;;
    --skip-selfcheck) SKIP_SELFCHECK=1 ;;
    --freq-probe) FREQ_PROBE=1 ;;
    -*) echo "未知参数: $1" >&2; exit 2 ;;
    *) EXPERIMENTS+=("$1") ;;
  esac
  shift
done
[ ${#EXPERIMENTS[@]} -gt 0 ] || EXPERIMENTS=(e1 e1b e2 e3 e5)

if [ "$PERF" = 1 ]; then
  GOVERNOR_RESTORE=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
  sudo -n cpupower frequency-set -g performance >/dev/null
  export KGE_GOVERNOR_RESTORED_FROM="$GOVERNOR_RESTORE"   # baseline_timing 据此在 env_report.md 里说明 governor 的来历
  echo "[run_all] governor: $GOVERNOR_RESTORE -> $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)，EPP $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)"
fi

[ "$SKIP_BASELINE" = 1 ] || python3 -m proto.experiments.baseline_timing
[ "$SKIP_SELFCHECK" = 1 ] || python3 -m proto.experiments.run_matrix --selfcheck

# 单个实验失败不让后面的停；自检失败则整体停止
for e in "${EXPERIMENTS[@]}"; do
  [ "$e" = none ] && continue
  python3 -m proto.experiments.run_matrix --config "proto/experiments/configs/$e.yaml" || echo "[run_all] $e 的退出码非零"
done

if [ "$FREQ_PROBE" = 1 ]; then
  python3 -m proto.experiments.baseline_timing --freq-probe
fi
