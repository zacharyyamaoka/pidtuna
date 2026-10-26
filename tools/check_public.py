"""Scan every tracked text file for words that do not belong in a public repo; exit non-zero on any hit.

Run from the repository root: ``python3 tools/check_public.py``. Files are what ``git ls-files`` lists (tracked and staged);
binary files are skipped. A hit prints as ``file:line: pattern: text``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "bus id": re.compile(r"\bcan ?\d+\b", re.IGNORECASE),
    "home path": re.compile(r"/home/"),
    "archive path": re.compile(r"/archive/"),
    "worktree": re.compile(r"worktree", re.IGNORECASE),
    "branch": re.compile(r"claude/", re.IGNORECASE),
    "rack": re.compile(r"\brack\b", re.IGNORECASE),
    "person": re.compile(r"zach", re.IGNORECASE),
    "codex": re.compile(r"codex", re.IGNORECASE),
    "judge": re.compile(r"judge", re.IGNORECASE),
    "private package": re.compile(r"bam_", re.IGNORECASE),
    "company": re.compile(r"\bBAM\b"),
    "vault": re.compile(r"vault", re.IGNORECASE),
    "serial": re.compile(r"serial", re.IGNORECASE),
}

# (file, exact line) pairs allowed to match: the package author.
ALLOWED = {
    ("pyproject.toml", 'authors = [{ name = "Zach Yamaoka" }]'),
}
# The public repository's own URL is not a leak; it is removed from a line before the patterns run.
PUBLIC_URL = "github.com/zacharyyamaoka/pidtuna"

SELF = "tools/check_public.py"


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True).stdout
    return [name for name in out.decode().split("\0") if name]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    hits = 0
    for name in tracked_files(root):
        if name == SELF:  # the patterns themselves
            continue
        path = root / name
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if (name, line.strip()) in ALLOWED:
                continue
            scanned = line.replace(PUBLIC_URL, "")
            for label, pattern in PATTERNS.items():
                if pattern.search(scanned):
                    print(f"{name}:{number}: {label}: {line.strip()}")
                    hits += 1
    print(f"{hits} hit(s)" if hits else "clean")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
