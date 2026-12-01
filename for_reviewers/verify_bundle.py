"""Verify the reviewer package checksums without accessing the network."""

import hashlib
from pathlib import Path


def main():
    folder = Path(__file__).resolve().parent
    seen = set()
    errors = []
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        member = folder / rel
        if rel in seen or not member.resolve().is_relative_to(folder):
            raise SystemExit(f"Unexpected checksum path: {rel}")
        seen.add(rel)
        if member.is_symlink() or not member.is_file():
            errors.append(f"Missing or invalid file: {rel}")
            continue
        with member.open("rb") as content:
            actual = hashlib.file_digest(content, "sha256").hexdigest()
        if actual != expected:
            errors.append(f"SHA-256 mismatch: {rel}")
    if errors:
        raise SystemExit("\n".join(errors))
    if not seen:
        raise SystemExit("The checksum inventory is empty")
    print(f"Verified {len(seen)} files against SHA256SUMS")


if __name__ == "__main__":
    main()
