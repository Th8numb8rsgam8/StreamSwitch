#!/usr/bin/bash

SERVICE_NAME="geolocation"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
TIMER_FILE="/etc/systemd/system/${SERVICE_NAME}.timer"

CURRENT_USER="sentinel"
USER_HOME="$HOME"
WORKING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY_PATH="${WORKING_DIR}/geolocation_service.dist/geolocation_service.bin"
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
Description=Kronos Edge Device Weekly Geolocation Reporter
After=network-online.target NetworkManager.service
Wants=network-jonline.target

[Service]
Type=oneshot
User=${CURRENT_USER}
Group=${CURRENT_USER}
WorkingDirectory=${WORKING_DIR}/geolocation_service.dist
ExecStart=${BINARY_PATH}

# Least-Privilege Hardening
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=read-only
PrivateTmp=yes

# Retry once afater 60s if network/backend is briefly unreachable during scheduled trigger
Restart=on-failure
RestartSec=60s
StartLimitBurst=3
EOF

sudo mv "/tmp/${SERVICE_NAME}.service" "$SERVICE_FILE"
sudo chmod 644 "$SERVICE_FILE"

################################################################################
cat <<EOF > "/tmp/${SERVICE_NAME}.timer"
[Unit]
Description=Weekly Timer for Kronos Edge Geolocation Reporter

[Timer]
OnBootSec=2min
OnCalendar=weekly

# Spread requests randomly across a 15-minute window so entire fleet
# doesn't hit NodeJS server and Google API at the exact same second
RandomizedDelaySec=900

# Catch up immediately on next boot if the device was offline during the scheduled run
Persistent=true

[Install]
WantedBy=timers.target
EOF

sudo mv "/tmp/${SERVICE_NAME}.timer" "$TIMER_FILE"
sudo chmod 644 "$TIMER_FILE"

sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}.timer"
sudo systemctl list-timers "${SERVICE_NAME}.timer"
sudo systemctl start "${SERVICE_NAME}.timer"
sudo journalctl -u geolocation.service -n 20
