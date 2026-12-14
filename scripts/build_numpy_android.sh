#!/usr/bin/env bash
# Build Android cp314 numpy wheels (without OpenBLAS) using Termux's package-builder
# at the exact termux-packages commit used by deniscerri/ytdlnis-packages.
#
# Usage (on an x86_64 Linux host / GitHub Actions ubuntu-latest with Docker):
#   ./scripts/build_numpy_android.sh [arch ...]
#   Default arches: aarch64 arm x86_64
#   Work dir:       WORK_DIR=/tmp/musicless-numpy (default)
#   Output wheels:  ${OUT_WHEELS}/numpy-2.5.5-cp314-cp314-android_24_<abi>.whl

set -euo pipefail

TERMUX_PACKAGES_REF="8782a533d25ee3030d500a39305eb57b9d0e460b"
TERMUX_BUILDER_IMAGE="${TERMUX_BUILDER_IMAGE:-ghcr.io/termux/package-builder@sha256:670ab362bcc1d35872370544e2df3d413fb227c9ac15bbb28caa88eb65938dd8}"
ANDROID_NDK_VERSION="29"
ANDROID_NDK_URL="https://dl.google.com/android/repository/android-ndk-r${ANDROID_NDK_VERSION}-linux.zip"
ANDROID_NDK_SHA256="4abbbcdc842f3d4879206e9695d52709603e52dd68d3c1fff04b3b5e7a308ecf"
NUMPY_VERSION="2.5.5"
NUMPY_SHA256="5cddc243c75114ba845f01b1f87aca1572dbf7b6c2d88636ed3e1d2bccd7f1bf"
API_LEVEL="24"
PY_TAG="cp314"

if [ "$#" -gt 0 ]; then
    ARCHES=("$@")
else
    ARCHES=("aarch64" "arm" "x86_64")
fi

WORK_DIR="${WORK_DIR:-/tmp/musicless-numpy}"
TERMUX_DIR="${WORK_DIR}/termux-packages"
NDK_DIR="${NDK_DIR:-${WORK_DIR}/ndk/android-ndk-r${ANDROID_NDK_VERSION}}"
OUT_WHEELS="${OUT_WHEELS:-${WORK_DIR}/wheels}"
CONTAINER_NAME="${CONTAINER_NAME:-musicless-numpy-${ARCHES[0]}-$$}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log() { printf '\n==> %s\n' "$*"; }

arch_to_abi() {
    case "$1" in
        aarch64) echo "arm64_v8a" ;;
        arm)     echo "armeabi_v7a" ;;
        x86_64)  echo "x86_64" ;;
        *)       echo "Unknown arch: $1" >&2; exit 1 ;;
    esac
}

cleanup() {
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

mkdir -p "$WORK_DIR" "$OUT_WHEELS"

if [ ! -d "$TERMUX_DIR/.git" ]; then
    log "Cloning termux-packages at ${TERMUX_PACKAGES_REF}"
    mkdir -p "$TERMUX_DIR"
    git -C "$TERMUX_DIR" init -q
    git -C "$TERMUX_DIR" remote add origin https://github.com/termux/termux-packages.git
fi

if [ "$(git -C "$TERMUX_DIR" rev-parse HEAD 2>/dev/null || true)" != "$TERMUX_PACKAGES_REF" ]; then
    log "Fetching termux-packages ${TERMUX_PACKAGES_REF}"
    git -C "$TERMUX_DIR" fetch --depth 1 origin "$TERMUX_PACKAGES_REF"
    git -C "$TERMUX_DIR" checkout -qf FETCH_HEAD
fi

log "Patching packages/python-numpy/build.sh (numpy ${NUMPY_VERSION}, noblas, 16 KiB align)"
git -C "$TERMUX_DIR" checkout -- packages/python-numpy/build.sh

python3 - "$TERMUX_DIR/packages/python-numpy/build.sh" "$NUMPY_VERSION" "$NUMPY_SHA256" <<'PY'
import pathlib, re, sys

path = pathlib.Path(sys.argv[1])
ver, sha = sys.argv[2], sys.argv[3]
src = path.read_text()

src = re.sub(r'^TERMUX_PKG_VERSION="[^"]+"', f'TERMUX_PKG_VERSION="{ver}"', src, flags=re.M)
src = re.sub(r'^TERMUX_PKG_SHA256=\S+', f'TERMUX_PKG_SHA256={sha}', src, flags=re.M)
src = re.sub(r'^TERMUX_PKG_DEPENDS="[^"]+"', 'TERMUX_PKG_DEPENDS="libc++, python"', src, flags=re.M)
src = src.replace(
    '--cross-file $TERMUX_MESON_WHEEL_CROSSFILE',
    '--cross-file $TERMUX_MESON_WHEEL_CROSSFILE\n-Dblas=none\n-Dlapack=none\n-Dallow-noblas=true',
)
src = src.replace(
    'LDFLAGS+=" -lm"',
    'LDFLAGS+=" -lm"\n\tif [ "$TERMUX_ARCH_BITS" = 64 ]; then\n\t\tLDFLAGS+=" -Wl,-z,max-page-size=16384"\n\tfi',
)

# meson-python runs `meson setup --reconfigure` via crossenv's python (which spoofs
# platform.machine()), breaking meson 1.12.1's host compiler checks; route MESON to build-python.
old_make = """termux_step_make() {
\tpushd "$TERMUX_PKG_SRCDIR"
\tpython -m build -w -n -x --config-setting builddir="$TERMUX_PKG_BUILDDIR" .
\tpopd
}"""
new_make = """termux_step_make() {
\tlocal _meson_wrap="$TERMUX_PKG_TMPDIR/meson-wrap.sh"
\tcat > "$_meson_wrap" <<-EOF
\t#!/bin/sh
\texec env CC=gcc CXX=g++ CFLAGS= CXXFLAGS= CPPFLAGS= LDFLAGS= build-python "$TERMUX_PKG_SRCDIR/vendored-meson/meson/meson.py" "\\$@"
\tEOF
\tchmod +x "$_meson_wrap"
\tpushd "$TERMUX_PKG_SRCDIR"
\tMESON="$_meson_wrap" python -m build -w -n -x --config-setting builddir="$TERMUX_PKG_BUILDDIR" .
\tpopd
}"""
assert old_make in src, "termux_step_make pattern not found in python-numpy/build.sh"
src = src.replace(old_make, new_make)

src += """
termux_step_post_make_install() {
	local raw_dir="$TERMUX_SCRIPTDIR/output/raw-wheels/$TERMUX_ARCH"
	rm -rf "$raw_dir"
	mkdir -p "$raw_dir"
	cp "$TERMUX_PKG_SRCDIR"/dist/numpy-*.whl "$raw_dir/"
	if [ -e "$TERMUX_PREFIX/lib/libc++_shared.so" ]; then
		cp -L "$TERMUX_PREFIX/lib/libc++_shared.so" "$raw_dir/libc++_shared.so"
	fi
}
"""
path.write_text(src)
PY

# Repair helper run inside the builder container where patchelf and llvm-strip live.
mkdir -p "$TERMUX_DIR/output"
chmod 777 "$TERMUX_DIR/output"

cat > "$TERMUX_DIR/output/_repair_wheel.py" <<'PY'
#!/usr/bin/env python3
"""Retag, strip termux RPATHs, vendor libc++_shared, align 64-bit ELFs, rewrite RECORD."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import posixpath
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ARCH_TO_ABI = {"aarch64": ("arm64_v8a", True), "arm": ("armeabi_v7a", False), "x86_64": ("x86_64", True)}
SYSTEM_AND_PYTHON = frozenset({
    "libc.so", "libm.so", "libdl.so", "liblog.so", "libandroid.so", "libz.so", "libpython3.14.so",
})
ZIP_EPOCH = (2026, 1, 1, 0, 0, 0)


def is_elf(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.read_bytes()[:4] == b"\x7fELF"


def main() -> int:
    arch, raw_dir_str, out_dir_str, api_level, py_tag, ndk_root = sys.argv[1:7]
    abi, is_64 = ARCH_TO_ABI[arch]
    raw_dir, out_dir = Path(raw_dir_str), Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_wheels = sorted(raw_dir.glob("numpy-*.whl"))
    if len(raw_wheels) != 1:
        raise SystemExit(f"Expected 1 raw wheel in {raw_dir}, found {raw_wheels}")
    llvm_strip = next(
        (str(p) for p in Path(ndk_root).glob("toolchains/llvm/prebuilt/*/bin/llvm-strip") if os.access(p, os.X_OK)),
        shutil.which("llvm-strip"),
    )
    page_args = ["--page-size", "16384"] if is_64 else []

    with tempfile.TemporaryDirectory(prefix=f"repair-{arch}-") as tmp:
        stage = Path(tmp) / "wheel"
        with zipfile.ZipFile(raw_wheels[0]) as zf:
            zf.extractall(stage)

        all_elfs = sorted(p for p in stage.rglob("*") if is_elf(p))
        if llvm_strip:
            for elf in all_elfs:
                subprocess.run([llvm_strip, "--strip-unneeded", str(elf)], check=True)

        need_libcpp: list[Path] = []
        for elf in all_elfs:
            out = subprocess.run(["patchelf", "--print-needed", str(elf)], check=True, capture_output=True, text=True).stdout
            needed = [n.strip() for n in out.splitlines() if n.strip()]
            if "libc++_shared.so" in needed:
                need_libcpp.append(elf)
            extra = [n for n in needed if n not in SYSTEM_AND_PYTHON and n != "libc++_shared.so"]
            if extra:
                raise SystemExit(f"Unexpected DT_NEEDED in {elf.relative_to(stage)}: {extra}")

        vendored_name: str | None = None
        if need_libcpp:
            libcpp_src = raw_dir / "libc++_shared.so"
            if not libcpp_src.is_file():
                raise SystemExit(f"libc++_shared.so required by {len(need_libcpp)} extensions but missing")
            tmp_cpp = Path(tmp) / "libc++_shared.so"
            shutil.copy2(libcpp_src, tmp_cpp)
            if llvm_strip:
                subprocess.run([llvm_strip, "--strip-unneeded", str(tmp_cpp)], check=True)
            vendored_name = f"libc++_shared-{hashlib.sha256(tmp_cpp.read_bytes()).hexdigest()[:8]}.so"
            dst_cpp = stage / "numpy.libs" / vendored_name
            dst_cpp.parent.mkdir(exist_ok=True)
            shutil.move(str(tmp_cpp), str(dst_cpp))
            subprocess.run(["patchelf", *page_args, "--remove-rpath", "--set-soname", vendored_name, str(dst_cpp)], check=True)

        for elf in all_elfs:
            if elf in need_libcpp and vendored_name is not None:
                rel_libs = posixpath.relpath("numpy.libs", posixpath.dirname(elf.relative_to(stage).as_posix()))
                subprocess.run(
                    ["patchelf", *page_args, "--replace-needed", "libc++_shared.so", vendored_name, "--set-rpath", f"$ORIGIN/{rel_libs}", str(elf)],
                    check=True,
                )
            else:
                subprocess.run(["patchelf", *page_args, "--remove-rpath", str(elf)], check=True)

        dist_info = next(stage.glob("numpy-*.dist-info"))
        version = dist_info.name.removeprefix("numpy-").removesuffix(".dist-info")
        new_tag = f"{py_tag}-{py_tag}-android_{api_level}_{abi}"
        wheel_meta = dist_info / "WHEEL"
        lines = [ln for ln in wheel_meta.read_text().splitlines() if not ln.startswith("Tag:")]
        wheel_meta.write_text("\n".join([*lines, f"Tag: {new_tag}"]) + "\n")

        record_path = dist_info / "RECORD"
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        for f in sorted(p for p in stage.rglob("*") if p.is_file() and p != record_path):
            raw = f.read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
            writer.writerow([f.relative_to(stage).as_posix(), f"sha256={digest}", str(len(raw))])
        writer.writerow([record_path.relative_to(stage).as_posix(), "", ""])
        record_path.write_text(buf.getvalue())

        out_whl = out_dir / f"numpy-{version}-{new_tag}.whl"
        with zipfile.ZipFile(out_whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(p for p in stage.rglob("*") if p.is_file()):
                arcname = f.relative_to(stage).as_posix()
                zi = zipfile.ZipInfo(arcname, date_time=ZIP_EPOCH)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = (0o755 if is_elf(f) else 0o644) << 16
                zf.writestr(zi, f.read_bytes())
        print(f"Wrote {out_whl} ({out_whl.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY
chmod +x "$TERMUX_DIR/output/_repair_wheel.py"

CONTAINER_NDK="/home/builder/lib/android-ndk-r${ANDROID_NDK_VERSION}"
BUILT_WHEELS=()

for ARCH in "${ARCHES[@]}"; do
    log "Building python-numpy ${NUMPY_VERSION} for ${ARCH} inside ${CONTAINER_NAME}"
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    docker run --detach --init --tty \
        --name "$CONTAINER_NAME" \
        --cap-add CAP_SYS_ADMIN \
        --device /dev/fuse \
        --security-opt apparmor=unconfined \
        --volume "${TERMUX_DIR}:/home/builder/termux-packages" \
        "$TERMUX_BUILDER_IMAGE" >/dev/null
    if ! docker exec "$CONTAINER_NAME" test -d "$CONTAINER_NDK"; then
        if [ ! -d "$NDK_DIR" ]; then
            log "Downloading Android NDK r${ANDROID_NDK_VERSION} (not present in builder image)"
            ndk_parent="$(dirname "$NDK_DIR")"
            mkdir -p "$ndk_parent"
            ndk_zip="${ndk_parent}/android-ndk-r${ANDROID_NDK_VERSION}-linux.zip"
            curl -fsSL "$ANDROID_NDK_URL" -o "$ndk_zip"
            echo "${ANDROID_NDK_SHA256}  ${ndk_zip}" | sha256sum -c --quiet -
            unzip -q "$ndk_zip" -d "$ndk_parent"
            rm -f "$ndk_zip"
        fi
        # Copy NDK into builder-owned storage so fuse-overlayfs copy-up matches builder UID.
        docker cp "$NDK_DIR" "${CONTAINER_NAME}:${CONTAINER_NDK}"
        docker exec "$CONTAINER_NAME" sudo chown -R builder:builder "$CONTAINER_NDK"
    fi

    docker exec -w /home/builder/termux-packages "$CONTAINER_NAME" \
        ./build-package.sh -I -f -a "$ARCH" python-numpy
    docker exec -w /home/builder/termux-packages "$CONTAINER_NAME" \
        python3 output/_repair_wheel.py "$ARCH" "output/raw-wheels/$ARCH" "output/repaired-wheels" "$API_LEVEL" "$PY_TAG" "$CONTAINER_NDK"

    abi="$(arch_to_abi "$ARCH")"
    whl_name="numpy-${NUMPY_VERSION}-${PY_TAG}-${PY_TAG}-android_${API_LEVEL}_${abi}.whl"
    cp "$TERMUX_DIR/output/repaired-wheels/$whl_name" "$OUT_WHEELS/$whl_name"
    BUILT_WHEELS+=("$OUT_WHEELS/$whl_name")
    docker exec -w /home/builder/termux-packages "$CONTAINER_NAME" rm -rf "output/raw-wheels" "output/repaired-wheels"
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
done

if [ -f "${SCRIPT_DIR}/check_android_wheel.py" ]; then
    log "Checking built wheels"
    python3 "${SCRIPT_DIR}/check_android_wheel.py" "${BUILT_WHEELS[@]}"
fi

log "Generating SHA256SUMS"
(cd "$OUT_WHEELS" && sha256sum "${BUILT_WHEELS[@]##*/}" > SHA256SUMS && cat SHA256SUMS)
