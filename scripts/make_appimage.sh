#!/usr/bin/env bash
# AppImage из PyInstaller-бандла (NF-08): scripts/make_appimage.sh
#
#   python build_desktop.py            # сначала собрать dist/AnomalyDetector
#   bash scripts/make_appimage.sh      # → dist/AnomalyDetector-x86_64.AppImage
#
# appimagetool скачивается автоматически; без FUSE используется
# --appimage-extract-and-run. Размер контролируется тем же лимитом 300 МБ.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST="$ROOT/dist/AnomalyDetector"
APPDIR="$ROOT/build/AppDir"
TOOL="$ROOT/build/appimagetool-x86_64.AppImage"

[ -x "$DIST/AnomalyDetector" ] || { echo "Сначала: python build_desktop.py"; exit 1; }

if [ ! -f "$TOOL" ]; then
    mkdir -p "$ROOT/build"
    python3 - "$TOOL" <<'EOF'
import sys, urllib.request
url = ("https://github.com/AppImage/AppImageKit/releases/download/"
       "continuous/appimagetool-x86_64.AppImage")
urllib.request.urlretrieve(url, sys.argv[1])
EOF
    chmod +x "$TOOL"
fi

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin"
cp -a "$DIST/." "$APPDIR/usr/bin/"

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/AnomalyDetector" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/anomaly-detector.desktop" <<'EOF'
[Desktop Entry]
Name=Anomaly Detector
Comment=Обнаружение аномалий в телеметрии (ONNX, без PyTorch)
Exec=AnomalyDetector
Icon=anomaly-detector
Type=Application
Categories=Utility;Science;
Terminal=false
EOF

# иконка: PNG из assets (если нет — рисуем минимальную заглушку)
if [ -f "$ROOT/assets/app.png" ]; then
    cp "$ROOT/assets/app.png" "$APPDIR/anomaly-detector.png"
else
    python3 - "$APPDIR/anomaly-detector.png" <<'EOF'
import struct, sys, zlib
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
w = h = 64
raw = b"".join(b"\x00" + bytes([15, 118, 110, 255] * w) for _ in range(h))
png = (b"\x89PNG\r\n\x1a\n"
       + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
open(sys.argv[1], "wb").write(png)
EOF
fi
cp "$APPDIR/anomaly-detector.png" "$APPDIR/.DirIcon"

ARCH=x86_64 "$TOOL" --appimage-extract-and-run "$APPDIR" \
    "$ROOT/dist/AnomalyDetector-x86_64.AppImage"

python3 - "$ROOT/dist/AnomalyDetector-x86_64.AppImage" "$ROOT/reports/appimage_size.json" <<'EOF'
import json, sys
from datetime import datetime
from pathlib import Path
path = Path(sys.argv[1])
size = round(path.stat().st_size / (1024 * 1024), 1)
report = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "artifact": str(path),
    "size_mb": size,
    "limit_mb": 300.0,
    "size_ok": size <= 300,
}
Path(sys.argv[2]).parent.mkdir(exist_ok=True)
Path(sys.argv[2]).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"AppImage: {size:.1f} МБ (лимит 300 МБ) — {'OK' if size <= 300 else 'ПРЕВЫШЕН'}")
sys.exit(0 if size <= 300 else 1)
EOF
