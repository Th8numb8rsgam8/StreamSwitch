#!/usr/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_DIR="$SCRIPT_DIR/dist-packages"
TAG="${1:-ad-detector-models-v0.1.0}"
ARCHIVE_NAME="ad_detector_tflite.tar.gz"
CHECKSUM_NAME="${ARCHIVE_NAME}.sha256"

mkdir -p "$RELEASE_DIR"

echo "=== Packaging ad_detector_tflite -> $RELEASE_DIR/$ARCHIVE_NAME ==="
tar -C "$SCRIPT_DIR" --mode='u=rwX,go=rX' -czf "$RELEASE_DIR/$ARCHIVE_NAME" "ad_detector_tflite"

(
  cd "$RELEASE_DIR"
  sha256sum "$ARCHIVE_NAME" > "$CHECKSUM_NAME"
)

echo "=== Publishing $TAG to GitHub Releases ==="
if ! gh release view "$TAG" >/dev/null 2>&1; then
  if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
    git push origin "refs/tags/$TAG"
    gh release create "$TAG" --verify-tag --title "$TAG" --notes "Versioned TFLite ad detector models" --latest=false
  else
    gh release create "$TAG" --title "$TAG" --notes "Versioned TFLite ad detector models" --latest=false
  fi
fi

gh release upload "$TAG" "$RELEASE_DIR/$ARCHIVE_NAME" "$RELEASE_DIR/$CHECKSUM_NAME" --clobber
