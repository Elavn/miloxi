#!/usr/bin/env bash
# Build self-contained LoxiEdit Universal macOS .app + Apple .pkg installer
# Requires macOS with Xcode Command Line Tools, Rust (aarch64 + x86_64 targets), and Node.js
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$DESKTOP_DIR/dist-pkg"
mkdir -p "$OUT_DIR"

cd "$DESKTOP_DIR"

echo "=== 1. Installing Tauri CLI ==="
npm install

echo "=== 2. Ensuring Universal Rust targets ==="
rustup target add aarch64-apple-darwin x86_64-apple-darwin

echo "=== 3. Building Universal macOS .app bundle ==="
npx tauri build --target universal-apple-darwin --bundles app,dmg

APP_PATH="$DESKTOP_DIR/src-tauri/target/universal-apple-darwin/release/bundle/macos/LoxiEdit.app"
if [ ! -d "$APP_PATH" ]; then
  echo "ERROR: Expected app bundle not found at $APP_PATH"
  exit 1
fi

echo "=== 4. Packaging Apple .pkg installer via pkgbuild + productbuild ==="
COMPONENT_PKG="$OUT_DIR/LoxiEdit-component.pkg"
FINAL_PKG="$OUT_DIR/LoxiEdit-Universal.pkg"
rm -f "$COMPONENT_PKG" "$FINAL_PKG"

pkgbuild \
  --component "$APP_PATH" \
  --install-location "/Applications" \
  --identifier "com.loxiedit.studio" \
  --version "0.1.0" \
  "$COMPONENT_PKG"

if [ -n "${APPLE_INSTALLER_SIGN_IDENTITY:-}" ]; then
  echo "Signing .pkg with identity: $APPLE_INSTALLER_SIGN_IDENTITY"
  productbuild \
    --package "$COMPONENT_PKG" \
    --sign "$APPLE_INSTALLER_SIGN_IDENTITY" \
    "$FINAL_PKG"
else
  productbuild \
    --package "$COMPONENT_PKG" \
    "$FINAL_PKG"
fi

rm -f "$COMPONENT_PKG"

echo ""
echo "Built macOS Apple .pkg installer:"
ls -lh "$FINAL_PKG"
