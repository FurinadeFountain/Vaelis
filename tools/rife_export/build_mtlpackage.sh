#!/bin/sh
# Use DEVELOPER_DIR to select a full Xcode without changing the system selection.
set -eu
case "${1:-both}" in
    0.25) set -- rife_v426_scale025 ;;
    0.5)  set -- rife_v426_scale05 ;;
    both) set -- rife_v426_scale025 rife_v426_scale05 ;;
    rife_*) case "$1" in *[!a-z0-9_]*) exit 2 ;; esac; set -- "$1" ;;
    *) echo "Usage: $0 [0.25|0.5|both]" >&2; exit 2 ;;
esac

if ! xcrun --find metal-package-builder >/dev/null 2>&1; then
    cat >&2 <<'MESSAGE'
metal-package-builder is unavailable in the selected developer toolchain.
Install full Xcode 26 or later (not just Command Line Tools), complete first
launch, and install its matching Metal Toolchain component. For a versioned
Xcode, set DEVELOPER_DIR=/Applications/<Xcode>.app/Contents/Developer.
Verify with: xcrun --find metal-package-builder
MESSAGE
    exit 1
fi

dir=$(cd "$(dirname "$0")" && pwd)
weights=$(cd "$dir/../.." && pwd)/models/weights
scratch=$(mktemp -d "$weights/.metal-builder.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

for name in "$@"; do
    model="$weights/$name.mlpackage"
    result="$scratch/$name.mtlpackage"
    if [ ! -d "$model" ]; then
        echo "Core ML package not found: $model; run export.py first." >&2
        exit 1
    fi
    if ! xcrun metal-package-builder -ml "$model" -o "$result" 2>"$scratch/builder.log"; then
        cat "$scratch/builder.log" >&2
        # Xcode 27B47 searches next to the mounted Metal.xctoolchain for
        # XcodeDefault, although Xcode hosts coremlcompiler in its app.
        # Only this exact lookup failure warrants a layout-only retry.
        if ! grep -q '^error: could not find coremlcompiler at ' "$scratch/builder.log"; then
            exit 1
        fi
        builder=$(xcrun --find metal-package-builder)
        compiler=$(xcrun --find coremlcompiler)
        metal_chain=$(dirname "$(dirname "$(dirname "$builder")")")
        xcode_chain=$(dirname "$(dirname "$(dirname "$compiler")")")
        local_chain="$scratch/Metal.xctoolchain"
        if [ ! -d "$local_chain" ]; then
            mkdir -p "$local_chain/usr/bin"
            cp "$builder" "$local_chain/usr/bin/metal-package-builder"
            ln -s "$metal_chain/usr/lib" "$local_chain/usr/lib"
            ln -s "$metal_chain/System" "$local_chain/System"
            ln -s "$xcode_chain" "$scratch/XcodeDefault.xctoolchain"
        fi
        echo "Retrying with the same signed builder and Xcode compiler in a temporary sibling layout." >&2
        "$local_chain/usr/bin/metal-package-builder" -ml "$model" -o "$result"
    else
        cat "$scratch/builder.log" >&2
    fi
    destination=$weights
    case "$name" in
        *_gridsample) destination="$weights/diagnostics"; mkdir -p "$destination" ;;
    esac
    python3 "$dir/publish_package.py" "$result" "$destination/$name.mtlpackage"
    echo "$destination/$name.mtlpackage"
done
