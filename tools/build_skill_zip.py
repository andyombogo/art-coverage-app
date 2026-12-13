"""Build dist/hiv-indicator-analyst.zip for Agensi.

Rules enforced (from Agensi's creator checklist): exactly one top-level folder,
SKILL.md at that folder's root, text files only, no OS junk or symlinks.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skill" / "hiv-indicator-analyst"
OUT = ROOT / "dist" / f"{SKILL.name}.zip"
JUNK = {".DS_Store", "Thumbs.db"}
MAX_BYTES = 50 * 1024 * 1024


def is_text(path: Path) -> bool:
    try:
        path.read_bytes().decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def main() -> int:
    files = sorted(p for p in SKILL.rglob("*") if p.is_file())
    problems = []
    if not (SKILL / "SKILL.md").is_file():
        problems.append("SKILL.md missing")
    for p in files:
        if p.is_symlink():
            problems.append(f"symlink: {p}")
        if p.name in JUNK or "__pycache__" in p.parts or p.suffix == ".pyc":
            problems.append(f"junk file: {p}")
        elif not is_text(p):
            problems.append(f"not text: {p}")
    if problems:
        print("\n".join(problems))
        return 1
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, f"{SKILL.name}/{p.relative_to(SKILL).as_posix()}")
    size = OUT.stat().st_size
    print(f"Built {OUT} ({size:,} bytes, {len(files)} files)")
    return 0 if size < MAX_BYTES else 1


if __name__ == "__main__":
    sys.exit(main())
