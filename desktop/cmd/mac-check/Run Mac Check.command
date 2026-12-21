#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ "$(/usr/bin/uname -s)" != Darwin ]; then
    echo "This kit requires macOS 13.3 or newer."
    exit 1
fi
arch=$(/usr/bin/uname -m)
if [ "$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
    arch=arm64
fi
case "$arch" in
    arm64) exec ./arm64/check ;;
    x86_64) exec ./amd64/check ;;
    *) echo "No matching Mac build." >&2; exit 1 ;;
esac
