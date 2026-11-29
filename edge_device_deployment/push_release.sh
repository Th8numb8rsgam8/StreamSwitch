#!/usr/bin/env bash
set -euo pipefail

RELEASE_DIR="dist-packages"
ARCH="linux-arm64"

declare -A SERVICE_VERSIONS=(
  # ["mqtt_service"]="v0.1.0"
  # ["mpv_service"]="v0.1.0"
  # ["ble_service"]="v0.1.0"
  ["streamswitch_service"]="v0.1.0"
  # ["geolocation_service"]="v0.1.0"
)

for svc in "${!SERVICE_VERSIONS[@]}"; do
  ver="${SERVICE_VERSIONS[$svc]}"
  tag="${svc//_/-}-${ver}"
  archive="${RELEASE_DIR}/${svc}-${ARCH}.tar.gz"
  checksum="${archive}.sha256"

  sha256sum "$archive" > "$checksum"

  gh release create "$tag" \
    --title "$tag" \
    --notes "KronosCast ${svc} Nuitka ${ARCH} build ${ver}" \
    --latest=false \
    "$archive" \
    "$checksum"
done
