#!/usr/bin/bash

SERVICE_NAME="ble"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

CURRENT_USER="sentinel"
USER_HOME="$HOME"
WORKING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY_PATH="${WORKING_DIR}/device_registration.dist/device_registration.bin"
if [! -f "$BINARY_PATH" ]; then
	echo "[Error Binary file not found at : $BINARY_PATH"
	echo " Please build the Nuitka binary first."
	exit 1
fi

echo "[+] Generating systemd unit for user '$CURRENT_USER'..."
echo "	Working Directory: $WORKING_DIR"
echo "	Binary Executable: $BINARY_PATH"

cat <<EOF > "/tmp/${SERVICE_NAME}.service"
[Unit]
Description=Kronoscast Edge BLE Provisioning GATT Service
After=bluetooth.service network.target

[Service]
Type=simple
User=${CURRENT_USER}
WorkingDirectory=${WORKING_DIR}/device_registration.dist
Environment="LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2"
ExecStart=${BINARY_PATH}

Restart=on-failure
RestartSec=15s

[Install]
WantedBy=multi-user.target
EOF

sudo mv "/tmp/${SERVICE_NAME}.service" "$SERVICE_FILE"
sudo chmod 644 "$SERVICE_FILE"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}.service"
# sudo systemctl restart "${SERVICE_NAME}.service"

echo "[✔] Service successfully installed!"
