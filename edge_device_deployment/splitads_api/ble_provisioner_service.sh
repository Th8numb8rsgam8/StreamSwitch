#!/usr/bin/bash

SERVICE_NAME="ble_provisioner"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

CURRENT_USER="$(whoami)"
USER_HOME="$HOME"
WORKING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY_PATH="${WORKING_DIR}/device_registration.bin"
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
Description=BLE Provisioning GATT Service
After=bluetooth.service network.target
Wants=bluetooth.service

[Service]
Type=simple
User=${CURRENT_USER}
Group=${CURRENT_USER}

# Expanded absolute paths
WorkingDirectory=${WORKING_DIR}
ExecStart=${BINARY_PATH}

Environment=PYTHONUNBUFFERED=1

Restart=on-failure
RestartSec=5s

[Install]
WantedBy=multi-user.target
EOF

sudo mv "/tmp/${SERVICE_NAME}.service" "$SERVICE_FILE"
sudo chmod 644 "$SERVICE_FILE"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}.service"
sudo systemctl restart "${SERVICE_NAME}.service"

echo "[✔] Service successfully installed and started!"
