#!/usr/bin/env python3
"""Verify Android Python wheel ELF headers, dependencies, alignment, and RECORD integrity.

Pure Python (no pyelftools/readelf dependency) so it runs on macOS, Linux, and CI.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import posixpath
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

PT_LOAD, PT_DYNAMIC = 1, 2
DT_NULL, DT_NEEDED, DT_STRTAB, DT_SONAME, DT_RPATH, DT_RUNPATH = 0, 1, 5, 14, 15, 29

# (ELF class: 1=ELF32/2=ELF64, e_machine, require 16 KiB PT_LOAD alignment)
ABI_SPEC: dict[str, tuple[int, int, bool]] = {
    "arm64_v8a": (2, 183, True),  # ELF64, EM_AARCH64
    "armeabi_v7a": (1, 40, False),  # ELF32, EM_ARM
    "x86_64": (2, 62, True),  # ELF64, EM_X86_64
}
SYSTEM_LIBS = frozenset({"libc.so", "libm.so", "libdl.so", "liblog.so", "libandroid.so", "libz.so"})
ALLOWED_HOST_LIBS = frozenset({"libpython3.14.so"})
MIN_64BIT_ALIGN = 16384


@dataclass
class ElfInfo:
    ei_class: int
    e_machine: int
    loads: list[tuple[int, int, int, int]]  # (vaddr, offset, filesz, align)
    needed: list[str]
    soname: str | None
    rpath: list[str]
    runpath: list[str]


def parse_elf(data: bytes) -> ElfInfo:
    if len(data) < 52 or data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    ei_class, ei_data = data[4], data[5]
    if ei_data != 1 or ei_class not in (1, 2):
        raise ValueError(f"unsupported ELF class={ei_class} data={ei_data}")

    e_machine = struct.unpack_from("<H", data, 18)[0]
    if ei_class == 2:
        e_phoff = struct.unpack_from("<Q", data, 32)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
        ph_fmt, dyn_fmt, dyn_size = "<IIQQQQQQ", "<qQ", 16
    else:
        e_phoff = struct.unpack_from("<I", data, 28)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", data, 42)
        ph_fmt, dyn_fmt, dyn_size = "<IIIIIIII", "<iI", 8

    loads: list[tuple[int, int, int, int]] = []
    dyn_off: int | None = None
    dyn_sz = 0
    for i in range(e_phnum):
        fields = struct.unpack_from(ph_fmt, data, e_phoff + i * e_phentsize)
        if ei_class == 2:
            p_type, _, p_offset, p_vaddr, _, p_filesz, _, p_align = fields
        else:
            p_type, p_offset, p_vaddr, _, p_filesz, _, _, p_align = fields
        if p_type == PT_LOAD:
            loads.append((p_vaddr, p_offset, p_filesz, p_align))
        elif p_type == PT_DYNAMIC:
            dyn_off, dyn_sz = p_offset, p_filesz

    needed_idx: list[int] = []
    rpath_idx: list[int] = []
    runpath_idx: list[int] = []
    soname_idx: int | None = None
    strtab_vaddr: int | None = None
    if dyn_off is not None:
        for pos in range(dyn_off, dyn_off + dyn_sz - dyn_size + 1, dyn_size):
            d_tag, d_val = struct.unpack_from(dyn_fmt, data, pos)
            if d_tag == DT_NULL:
                break
            if d_tag == DT_NEEDED:
                needed_idx.append(d_val)
            elif d_tag == DT_STRTAB:
                strtab_vaddr = d_val
            elif d_tag == DT_SONAME:
                soname_idx = d_val
            elif d_tag == DT_RPATH:
                rpath_idx.append(d_val)
            elif d_tag == DT_RUNPATH:
                runpath_idx.append(d_val)

    strtab_off = None
    if strtab_vaddr is not None:
        for seg_vaddr, seg_off, seg_filesz, _ in loads:
            if seg_vaddr <= strtab_vaddr < seg_vaddr + seg_filesz:
                strtab_off = seg_off + (strtab_vaddr - seg_vaddr)
                break

    def cstr(idx: int) -> str:
        assert strtab_off is not None
        start = strtab_off + idx
        return data[start : data.index(b"\x00", start)].decode("utf-8", errors="replace")

    needed = [cstr(i) for i in needed_idx] if strtab_off is not None else []
    soname = cstr(soname_idx) if (strtab_off is not None and soname_idx is not None) else None
    rpath = [p for i in rpath_idx for p in cstr(i).split(":") if p] if strtab_off is not None else []
    runpath = [p for i in runpath_idx for p in cstr(i).split(":") if p] if strtab_off is not None else []
    return ElfInfo(ei_class, e_machine, loads, needed, soname, rpath, runpath)


def _resolve_origin(so_member: str, entry: str) -> str | None:
    so_dir = posixpath.dirname(so_member)
    if entry == "$ORIGIN":
        return so_dir
    if entry.startswith("$ORIGIN/"):
        return posixpath.normpath(posixpath.join(so_dir, entry[len("$ORIGIN/"):]))
    return None


def _check_record(zf: zipfile.ZipFile, members: set[str], errors: list[str]) -> None:
    record_files = [m for m in members if m.endswith(".dist-info/RECORD")]
    if len(record_files) != 1:
        errors.append(f"Expected 1 RECORD file, found {len(record_files)}")
        return
    record_name = record_files[0]
    recorded: set[str] = set()
    for row in csv.reader(io.StringIO(zf.read(record_name).decode("utf-8"))):
        if not row:
            continue
        if len(row) != 3:
            errors.append(f"RECORD malformed row: {row!r}")
            continue
        fname, hash_spec, size_str = row
        recorded.add(fname)
        if fname == record_name:
            continue
        if fname not in members:
            errors.append(f"RECORD lists missing member: {fname}")
            continue
        raw = zf.read(fname)
        if not size_str or not size_str.isdigit() or int(size_str) != len(raw):
            errors.append(f"RECORD invalid/mismatched size for {fname}: {size_str!r} != {len(raw)}")
        alg, _, digest = hash_spec.partition("=")
        if alg != "sha256" or not digest:
            errors.append(f"RECORD missing/unsupported sha256 digest for {fname}: {hash_spec!r}")
        else:
            actual = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
            if actual != digest:
                errors.append(f"RECORD sha256 mismatch for {fname}")
    missing = sorted(m for m in members if not m.endswith("/") and m not in recorded)
    if missing:
        errors.append(f"Members missing from RECORD: {missing[:5]}")


def check_wheel(wheel_path: Path, *, max_api_level: int = 24) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    lines: list[str] = []

    with zipfile.ZipFile(wheel_path) as zf:
        members = set(zf.namelist())
        wheel_files = [m for m in members if m.endswith(".dist-info/WHEEL")]
        if len(wheel_files) != 1:
            return [f"Expected 1 WHEEL metadata file, found {len(wheel_files)}"], lines

        tags = [
            line.split(":", 1)[1].strip()
            for line in zf.read(wheel_files[0]).decode("utf-8").splitlines()
            if line.startswith("Tag:")
        ]
        if not tags:
            return ["Missing Tag: in WHEEL metadata"], lines

        tag = tags[0]
        if not wheel_path.stem.endswith(f"-{tag}"):
            errors.append(f"Wheel filename {wheel_path.name!r} does not match WHEEL Tag {tag!r}")

        plat = tag.rsplit("-", 1)[-1] if "-" in tag else ""
        api_str, _, abi = plat[len("android_"):].partition("_") if plat.startswith("android_") else ("", "", "")
        if not api_str.isdigit() or abi not in ABI_SPEC:
            errors.append(f"Unsupported or unrecognized Android wheel tag: {tag}")
            return errors, lines
        if int(api_str) > max_api_level:
            errors.append(f"Wheel API level {api_str} exceeds max allowed {max_api_level} ({tag})")

        expected_class, expected_machine, need_16k = ABI_SPEC[abi]
        _check_record(zf, members, errors)

        so_members = sorted(m for m in members if m.endswith(".so") or ".so." in posixpath.basename(m))
        elf_count = 0
        elf_lines: list[str] = []

        for member in so_members:
            raw = zf.read(member)
            if raw[:4] != b"\x7fELF":
                continue
            elf_count += 1
            info = parse_elf(raw)
            m_errors: list[str] = []

            if info.ei_class != expected_class:
                m_errors.append(f"{member}: ELF class {info.ei_class} != expected {expected_class}")
            if info.e_machine != expected_machine:
                m_errors.append(f"{member}: e_machine {info.e_machine} != expected {expected_machine}")

            min_align = min((a for _, _, _, a in info.loads), default=0)
            if need_16k:
                if min_align < MIN_64BIT_ALIGN:
                    m_errors.append(f"{member}: PT_LOAD min alignment {min_align} < {MIN_64BIT_ALIGN}")
                for vaddr, offset, _, _ in info.loads:
                    if (vaddr - offset) % MIN_64BIT_ALIGN != 0:
                        m_errors.append(f"{member}: PT_LOAD vaddr={hex(vaddr)} offset={hex(offset)} not 16 KiB congruent")

            if posixpath.dirname(member).endswith(".libs"):
                expected_soname = posixpath.basename(member)
                if info.soname != expected_soname:
                    m_errors.append(f"{member}: vendored DT_SONAME {info.soname!r} != {expected_soname!r}")

            for rp in info.rpath:
                m_errors.append(f"{member}: unsupported DT_RPATH on Android {rp!r}")

            resolved_dirs: list[str] = []
            for rp in info.runpath:
                if "com.termux" in rp or rp.startswith("/"):
                    m_errors.append(f"{member}: forbidden DT_RUNPATH {rp!r}")
                elif (resolved := _resolve_origin(member, rp)) is None:
                    m_errors.append(f"{member}: unresolvable DT_RUNPATH {rp!r}")
                else:
                    resolved_dirs.append(resolved)

            for lib in info.needed:
                if "openblas" in lib.lower():
                    m_errors.append(f"{member}: forbidden OpenBLAS dependency {lib!r}")
                elif lib in SYSTEM_LIBS or lib in ALLOWED_HOST_LIBS:
                    continue
                elif not any(posixpath.normpath(posixpath.join(d, lib)) in members for d in resolved_dirs):
                    m_errors.append(f"{member}: unresolved DT_NEEDED {lib!r} (runpath={info.runpath})")

            errors.extend(m_errors)
            elf_lines.append(
                f"  {'FAIL' if m_errors else 'OK'} {member} | align={min_align} | needed={info.needed} | runpath={info.runpath}"
            )

        lines.append(f"{wheel_path.name}: tag={tag}, elf_count={elf_count}")
        lines.extend(elf_lines)
        if elf_count == 0:
            errors.append("Wheel contains no ELF .so files")

    return errors, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Android wheel ELFs and RECORD.")
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--max-api", type=int, default=24)
    args = parser.parse_args(argv)

    failed = False
    for whl in args.wheels:
        errors, lines = check_wheel(whl, max_api_level=args.max_api)
        for line in lines:
            print(line)
        if errors:
            failed = True
            for err in errors:
                print(f"  FAIL: {err}", file=sys.stderr)
        else:
            print(f"  PASS: {whl.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
