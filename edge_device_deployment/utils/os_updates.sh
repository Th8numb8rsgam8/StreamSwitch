# /etc/sudoers.d/020_appliance_updater
# Allow pi to run the system wrapper AND restart/reload the specific service
sentinel ALL=(ALL) NOPASSWD: /usr/local/bin/system-updater.sh, /bin/systemctl restart ad-detector.service, /bin/systemctl daemon-reload

# Sudoers files MUST have 0440 permissions to be valid
sudo chmod 0440 /etc/sudoers.d/020_appliance_update
################################################################################

# /usr/local/bin/system-updater.sh
#!/usr/bin/env bash
set -e

# Prevent interactive prompts
export DEBIAN_FRONTEND=noninteractive

PATCH_URL="https://your-server.com/updates/system_patch.sh"
HASH_URL="https://your-server.com/updates/system_patch.sh.sha256"
TEMP_PATCH="/tmp/system_patch.sh"
TEMP_HASH="/tmp/system_patch.sh.sha256"

echo "[Wrapper] Downloading remote system patch..."
curl -sSL -o "$TEMP_PATCH" "$PATCH_URL"
curl -sSL -o "$TEMP_HASH" "$HASH_URL"

echo "[Wrapper] Verifying patch integrity..."
# Verify SHA-256 hash matches expected remote hash
EXPECTED_HASH=$(cat "$TEMP_HASH" | awk '{print $1}')
ACTUAL_HASH=$(sha256sum "$TEMP_PATCH" | awk '{print $1}')

if [ "$EXPECTED_HASH" != "$ACTUAL_HASH" ]; then
    echo "[Wrapper] ERROR: Hash mismatch! Aborting patch execution."
    rm -f "$TEMP_PATCH" "$TEMP_HASH"
    exit 1
fi

echo "[Wrapper] Patch verified. Executing system patch..."
chmod +x "$TEMP_PATCH"

# Execute the downloaded patch as root
"$TEMP_PATCH"

# Clean up
rm -f "$TEMP_PATCH" "$TEMP_HASH"
echo "[Wrapper] System patch successfully applied."

################################################################################

# system_patch.sh (Ex)
#!/usr/bin/env bash
# Example system_patch.sh hosted on your HTTPS server
set -e

apt-get update -y
apt-get install -y --no-install-recommends libasound2-dev ffmpeg

################################################################################

# Update sudoers command persmissions
#!/usr/bin/env bash
# Inside system_patch.sh (Executed as ROOT)
set -e

NEW_SUDO_FILE="/etc/sudoers.d/030_mqtt_additions"
TEMP_SUDO_FILE="/tmp/030_mqtt_additions.tmp"

# 1. Write proposed rule to a temporary location
cat <<EOF > "$TEMP_SUDO_FILE"
pi ALL=(ALL) NOPASSWD: /sbin/shutdown
EOF

# 2. STRICT SYNTAX CHECK: Use visudo to verify the syntax
if visudo -cf "$TEMP_SUDO_FILE"; then
    echo "[Patch] Syntax check passed. Installing new sudoers rule..."
    mv "$TEMP_SUDO_FILE" "$NEW_SUDO_FILE"
    chmod 0440 "$NEW_SUDO_FILE"
else
    echo "[Patch] ERROR: Invalid sudoers syntax! Aborting rule install."
    rm -f "$TEMP_SUDO_FILE"
    exit 1
fi