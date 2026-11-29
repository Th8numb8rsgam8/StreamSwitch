#!/usr/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$SCRIPT_DIR/dist-packages"
ARCH="linux-arm64"

COMMON_NOFOLLOW="unittest,pydoc,doctest,http.server"

declare -A NOFOLLOW_MAP=(
	["mqtt_service.py"]="${COMMON_NOFOLLOW},xml"
	["ble_service.py"]="${COMMON_NOFOLLOW}"
	["mpv_service.py"]="${COMMON_NOFOLLOW},xml"
	["geolocation_service.py"]="${COMMON_NOFOLLOW}"
)

mkdir -p "$RELEASE_DIR"

write_basename_sha256() {
	local archive_name="$1"
	(
		cd "$RELEASE_DIR"
		sha256sum "$archive_name" > "${archive_name}.sha256"
	)
}

build_and_pack() {

	local script_name="$1"
	local sub_dir="${2:-}"
	local work_dir="$SCRIPT_DIR/$sub_dir"

	local base_name="${script_name%.py}"
	local dist_dir="${base_name}.dist"
	local archive_name="${base_name}-${ARCH}.tar.gz"
	local nofollow="${NOFOLLOW_MAP[$script_name]:-$COMMON_NOFOLLOW}"

	echo "=== Building $sub_dir/$script_name ==="
	(
		cd "$work_dir"
		uv run nuitka \
			--standalone \
			--remove-output \
			--noinclude-default-mode=allow \
			--nofollow-import-to="$nofollow" \
			--no-prefer-source-code \
			"$script_name"

	)

	echo "=== Archiving $dist_dir -> $RELEASE_DIR/$archive_name ==="
	tar -C "$work_dir" -czf "$RELEASE_DIR/$archive_name" "$dist_dir"
	write_basename_sha256 "$archive_name"
}

build_streamswitch() {

	local base_name="streamswitch_service"
	local dist_dir="real_time_switch.dist"
	local archive_name="${base_name}-${ARCH}.tar.gz"

	echo "=== Building StreamSwitch ==="
	(
		uv run nuitka \
			--standalone \
			--remove-output \
			--follow-imports \
			--no-prefer-source-code \
			real_time_switch.py
	)

	echo "=== Archiving $dist_dir -> $RELEASE_DIR/$archive_name ==="
	tar -czf "$RELEASE_DIR/$archive_name" "$dist_dir"
	write_basename_sha256 "$archive_name"
}

# build_streamswitch
# build_and_pack "mqtt_service.py" "kronoscast_api"
# build_and_pack "ble_service.py" "kronoscast_api"
build_and_pack "mpv_service.py" "kronoscast_api"
build_and_pack "geolocation_service.py" "kronoscast_api"

echo "Packaged artifacts in $RELEASE_DIR:"
ls -lh "$RELEASE_DIR"
