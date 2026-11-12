#!/usr/bin/bash

set -e

SERVICE_NAME="streamswitch"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

CURRENT_USER="$(whoami)"
USER_HOME="$HOME"
WORKING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY_PATH="${WORKING_DIR}/real_time_switch.dist/real_time_switch.bin"
if [ ! -f "$BINARY_PATH" ]; then
	echo "[Error] Binary file not found at : $BINARY_PATH"
	echo "	Please build the Nuitka binary first."
	exit 1
fi

echo "[+] Generating systemd unit for user '$CURRENT_USER'..."
echo "	Working Directory: $WORKING_DIR"
echo "	Binary Executable: $BINARY_PATH"

cat <<EOF > "/tmp/${SERVICE_NAME}.service"
[Unit]
Description=Acceleerated Real-Time Ad Detector Engine
After=multi-user.target sound.target local-fs.target
Wants=sound.target

StartLimitIntervalSec=60
StartLimitBurst=5

[Service]
Type=simple
User=${CURRENT_USER}
Group=${CURRENT_USER}

# Environment="LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2"
Environment=PYTHONUNBUFFERED=1
# Expanded absolute paths
WorkingDirectory=${WORKING_DIR}/real_time_switch.dist
ExecStart=${BINARY_PATH}

Restart=always
RestartSec=3s

[Install]
WantedBy=multi-user.target
EOF

sudo mv "/tmp/${SERVICE_NAME}.service" "$SERVICE_FILE"
sudo chmod 644 "$SERVICE_FILE"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}.service"
sudo systemctl restart "${SERVICE_NAME}.service"

echo "[✔] Service successfully installed and started!"
