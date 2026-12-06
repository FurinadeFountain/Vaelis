#!/bin/bash
# Assemble a self-contained, locally signed Finder application.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
usage() { echo 'Usage: tools/package_app.sh [--coreml-only] [VaelisMVP-binary]' >&2; exit 2; }
coreml_only=false
binary=""
for arg in "$@"; do
    case "$arg" in
        --coreml-only) coreml_only=true ;;
        -*) usage ;;
        *) [[ -z "$binary" ]] || usage; binary="$arg" ;;
    esac
done
if [[ -z "$binary" ]]; then
    cd "$root"
    swift build -c release --arch arm64
    binary="$(swift build -c release --arch arm64 --show-bin-path)/VaelisMVP"
else
    binary="$(cd "$(dirname "$binary")" && pwd)/$(basename "$binary")"
    cd "$root"
fi
[[ -x "$binary" && "$(lipo -archs "$binary")" == arm64 ]] || { echo 'Expected a native arm64 VaelisMVP executable.' >&2; exit 1; }

mkdir -p .build
stage=$(mktemp -d "$root/.build/vaelis-package.XXXXXX")
app="$stage/Vaelis.app"
destination="$root/Vaelis.app"
cleanup() {
    if [[ -d "$stage/previous.app" && ! -e "$destination" ]]; then mv "$stage/previous.app" "$destination"; fi
    rm -rf "$stage"
}
trap cleanup EXIT
resources="$app/Contents/Resources"
iconset="$stage/Vaelis.iconset"
mkdir -p "$app/Contents/MacOS" "$resources/models/weights" "$iconset"
cp "$binary" "$app/Contents/MacOS/VaelisMVP"
for size in 16 32 128 256 512; do
    for factor in 1 2; do
        suffix=""
        if [[ $factor == 2 ]]; then suffix=@2x; fi
        pixels=$((size * factor))
        sips -z "$pixels" "$pixels" assets/icon/Vaelis-1024.png --out "$iconset/icon_${size}x${size}${suffix}.png" >/dev/null
    done
done
iconutil -c icns "$iconset" -o "$resources/Vaelis.icns"
file "$resources/Vaelis.icns" | grep -i 'Mac OS X icon'
models=(
    rife_v426_scale033_ane_split
    rife_v426_scale0375_ane_split
    rife_v426_scale05_ane_split
    rife_v426_scale025_compact_batch.mlpackage
    rife_v426_scale033_compact_batch.mlpackage
    rife_v426_scale05_compact_batch.mlpackage
    rife_v426_1440p_scale025_compact_batch.mlpackage
)
if [[ "$coreml_only" == false ]]; then
    models+=(
        rife_v426_scale025_compact_packed.mtlpackage
        rife_v426_1440p_scale025_compact_packed.mtlpackage
    )
fi
for model in "${models[@]}"; do
    if [[ -d "models/weights/$model" ]]; then
        ditto "models/weights/$model" "$resources/models/weights/$model"
    else
        echo "Warning: production model missing; not bundled: $model" >&2
    fi
done
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleName</key><string>Vaelis</string>
<key>CFBundleDisplayName</key><string>Vaelis</string>
<key>CFBundleExecutable</key><string>VaelisMVP</string>
<key>CFBundleIdentifier</key><string>io.vaelis.app</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundleShortVersionString</key><string>0.2.0</string>
<key>CFBundleVersion</key><string>2</string>
<key>CFBundleIconFile</key><string>Vaelis.icns</string>
<key>LSMinimumSystemVersion</key><string>27.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSCameraUsageDescription</key><string>Vaelis receives HDMI video from the USB capture device you select.</string>
<key>NSMicrophoneUsageDescription</key><string>Vaelis plays the HDMI audio from your selected capture input.</string>
</dict></plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
if [[ -e "$destination" ]]; then
    [[ "$(plutil -extract CFBundleIdentifier raw "$destination/Contents/Info.plist")" == io.vaelis.app ]] || { echo 'Destination is not a Vaelis bundle.' >&2; exit 1; }
    mv "$destination" "$stage/previous.app"
fi
mv "$app" "$destination"
echo "Packaged: $destination"
