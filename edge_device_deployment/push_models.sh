#!/usr/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$SCRIPT_DIR/dist-packages"
TAG="${1:-ad-detector-models-v0.1.0}"
ARCHIVE_NAME="ad_detector_tflite.tar.gz"

mkdir -p "$RELEASE_DIR"

echo "=== Packaging ad_detector_tflite -> $RELEASE_DIR/$ARCHIVE_NAME ==="
# Ensure world-readable permissions inside the tarball so 'kronos' user can read models
tar -C "$SCRIPT_DIR" --mode='u=rwX,go=rX' -czf "$RELEASE_DIR/$ARCHIVE_NAME" "ad_detector_tflite"

(
    cd "$RELEASE_DIR"
    sha256sum "$ARCHIVE_NAME" > "${ARCHIVE_NAME}.sha256"
)

echo "=== Publishing $TAG to GitHub Releases ==="
gh release view "$TAG" >/dev/null 2>&1 || \
    gh release create "$TAG" --title "$TAG" --notes "Versioned TFLite ad detector models"

gh release upload "$TAG" \
    "$RELEASE_DIR/$ARCHIVE_NAME" \
    "$RELEASE_DIR/${ARCHIVE_NAME}.sha256" \
    --clobber
