#!/usr/bin/env bash
# 工控机实战守护脚本：自动检查/编译 standard_mpc，异常退出或串口闪断后 1s 自动拉起
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

BIN="$SCRIPT_DIR/build/linux/x86_64/release/standard_mpc"
CFG="${1:-configs/infantry_mpc.yaml}"

if [ ! -x "$BIN" ]; then
  echo "[watchdog] $BIN not found, building standard_mpc..."
  xmake build -j 2 standard_mpc
fi

# 尝试切性能模式（无免密 sudo 时自动跳过）
if command -v cpupower >/dev/null 2>&1; then
  sudo -n cpupower frequency-set -g performance >/dev/null 2>&1 || true
fi

STOP=0
CHILD_PID=""
cleanup() {
  STOP=1
  if [ -n "$CHILD_PID" ]; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  exit 0
}
trap cleanup INT TERM

while [ "$STOP" -eq 0 ]; do
  echo "[watchdog $(date '+%F %T')] Launching: $BIN $CFG"
  "$BIN" "$CFG" &
  CHILD_PID=$!
  wait "$CHILD_PID"
  CODE=$?
  CHILD_PID=""
  if [ "$STOP" -ne 0 ]; then
    break
  fi
  echo "[watchdog $(date '+%F %T')] standard_mpc exited with code $CODE, restarting in 1s..."
  sleep 1
done
