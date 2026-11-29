#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$SCRIPT_DIR/dist-packages"
ARCH="linux-arm64"

declare -A SERVICE_VERSIONS=(
  ["mqtt_service"]="v0.1.0"
  ["mpv_service"]="v0.1.0"
  ["ble_service"]="v0.1.0"
  ["streamswitch_service"]="v0.1.0"
  ["geolocation_service"]="v0.1.0"
)

for svc in "${!SERVICE_VERSIONS[@]}"; do
  ver="${SERVICE_VERSIONS[$svc]}"
  tag="${svc//_/-}-${ver}"
  archive_name="${svc}-${ARCH}.tar.gz"
  checksum_name="${archive_name}.sha256"
  archive_path="${RELEASE_DIR}/${archive_name}"
  checksum_path="${RELEASE_DIR}/${checksum_name}"

  if [[ ! -f "$archive_path" ]]; then
    echo "Skipping ${svc}: missing ${archive_path}" >&2
    continue
  fi

  (
    cd "$RELEASE_DIR"
    sha256sum "$archive_name" > "$checksum_name"
  )

  if gh release view "$tag" >/dev/null 2>&1; then
    gh release upload "$tag" "$archive_path" "$checksum_path" --clobber
  else
    if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
      git push origin "refs/tags/$tag"
      gh release create "$tag" --verify-tag --title "$tag" --notes "KronosCast ${svc} Nuitka ${ARCH} build ${ver}" --latest=false
    else
      gh release create "$tag" --title "$tag" --notes "KronosCast ${svc} Nuitka ${ARCH} build ${ver}" --latest=false
    fi
    gh release upload "$tag" "$archive_path" "$checksum_path" --clobber
  fi
done
