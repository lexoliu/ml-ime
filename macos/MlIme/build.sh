#!/usr/bin/env bash
# Build the Rust C-ABI static library, assemble MlIme.app, and optionally install it.
set -euo pipefail

cd "$(dirname "$0")"

APP_NAME="MlIme"
BUNDLE_ID="cool.lexo.inputmethod.MlIme"
BUNDLE="build/${APP_NAME}.app"
INSTALL_DIR="${HOME}/Library/Input Methods"
REPO_ROOT="$(cd ../.. && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"

INSTALL=0
SKIP_RUST=0
for arg in "$@"; do
    case "${arg}" in
        --install) INSTALL=1 ;;
        --skip-rust) SKIP_RUST=1 ;;
        *)
            echo "usage: $0 [--install] [--skip-rust]" >&2
            exit 2
            ;;
    esac
done

if [[ "${SKIP_RUST}" -eq 0 ]]; then
    (cd "${REPO_ROOT}" && MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release -p ime-ffi)
fi

LIB_DIR="${TARGET_DIR}/release"
if [[ ! -f "${LIB_DIR}/libime_ffi.a" ]]; then
    echo "missing ${LIB_DIR}/libime_ffi.a; run cargo build --release -p ime-ffi first" >&2
    exit 1
fi

swift build -c release \
    -Xlinker "-L${LIB_DIR}" \
    -Xlinker -lime_ffi

rm -rf "${BUNDLE}"
mkdir -p "${BUNDLE}/Contents/MacOS" "${BUNDLE}/Contents/Resources"
cp ".build/release/${APP_NAME}" "${BUNDLE}/Contents/MacOS/${APP_NAME}"
cp "Resources/Info.plist" "${BUNDLE}/Contents/Info.plist"
cp -R "Resources/en.lproj" "Resources/zh-Hans.lproj" "${BUNDLE}/Contents/Resources/"
swift Tools/make-icon.swift "${BUNDLE}/Contents/Resources/mlime.pdf"

codesign --force --sign - --timestamp=none --deep "${BUNDLE}"
codesign --verify --deep --strict "${BUNDLE}"

if [[ "${INSTALL}" -eq 1 ]]; then
    # Stop any running MlIme server so the Mach connection name is free.
    if pids="$(pgrep -f "${INSTALL_DIR}/${APP_NAME}.app/Contents/MacOS/${APP_NAME}" || true)"; then
        for pid in ${pids}; do
            kill "${pid}" 2>/dev/null || true
        done
    fi
    mkdir -p "${INSTALL_DIR}"
    rm -rf "${INSTALL_DIR}/${APP_NAME}.app"
    cp -R "${BUNDLE}" "${INSTALL_DIR}/${APP_NAME}.app"

    # Write both Input Mode and parent Keyboard Input Method entries (#83, #367).
    INPUT_MODE="${BUNDLE_ID}.pinyin"
    if ! defaults read com.apple.inputsources AppleEnabledThirdPartyInputSources 2>/dev/null \
        | grep -q "${BUNDLE_ID}"; then
        defaults write com.apple.inputsources AppleEnabledThirdPartyInputSources -array-add \
            "{\"Bundle ID\"=\"${BUNDLE_ID}\"; \"Input Mode\"=\"${INPUT_MODE}\"; \"InputSourceKind\"=\"Input Mode\";}" \
            "{\"Bundle ID\"=\"${BUNDLE_ID}\"; \"InputSourceKind\"=\"Keyboard Input Method\";}"
    fi

    open "${INSTALL_DIR}/${APP_NAME}.app"
    echo "installed to ${INSTALL_DIR}/${APP_NAME}.app"
else
    echo "built ${BUNDLE} (pass --install to install and register it)"
fi
