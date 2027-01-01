#!/usr/bin/env bash
# 工控机无屏幕自启动入口（适配任意安装目录，自动后台守护重启）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p logs

sleep 3

# 避免重复拉起同名 screen 会话
if screen -list | grep -q "\.sp26_mpc"; then
  echo "[autostart] sp26_mpc screen session already running."
  exit 0
fi

screen \
  -S sp26_mpc \
  -L -Logfile "logs/$(date '+%Y-%m-%d_%H-%M-%S').screenlog" \
  -d -m \
  bash -c "./scripts/watchdog_mpc.sh"
