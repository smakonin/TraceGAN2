"""Replay the archived Table I study with paths supplied by the reviewer."""

import argparse
from difflib import unified_diff
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "archive"
SHARED_BANK = HERE.parent / "inputs/banks/revised-7.npz"
REUSE_BANK = HERE / "inputs/empirical-r1hz-reuse.npz"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise RuntimeError(f"SHA-256 mismatch: {path}")


def receipt_hashes():
    return {
        path: sha for sha, path in (
            line.split("  ", 1)
            for line in (ARCHIVE / "output-sha256.txt").read_text().splitlines()
        )
    }


def stage_driver(name, replacements, destination):
    original = (ARCHIVE / name).read_text()
    relocated = original
    for before, after in replacements:
        if relocated.count(before) != 1:
            raise RuntimeError(f"Unexpected relocation target for {name}: {before!r}")
        relocated = relocated.replace(before, after, 1)
    (destination / name).write_text(relocated)
    return "".join(unified_diff(
        original.splitlines(keepends=True), relocated.splitlines(keepends=True),
        fromfile=f"archive/{name}", tofile=f"run/{name}",
    ))


def stage(output, receipts):
    relocations = json.loads((ARCHIVE / "path-aliases.json").read_text())
    for relative, expected in receipts.items():
        if relative in relocations:
            record = relocations[relative]
            if record["archived_sha256"] != expected:
                raise RuntimeError(f"Historic relocation receipt mismatch: {relative}")
            expected = record["portable_sha256"]
        if (ARCHIVE / relative).is_file():
            verify(ARCHIVE / relative, expected)
    shutil.copytree(ARCHIVE / "freeze", output / "freeze")
    bank_receipts = json.loads((ARCHIVE / "freeze/banks.json").read_text())
    empirical = bank_receipts["empirical_reuse"]
    verify(ARCHIVE / "provenance/window-starts.json", empirical["donor_manifest_sha256"])
    verify(ARCHIVE / "provenance/marker-audit.json", empirical["marker_audit_sha256"])
    substitutions = {
        "generate.py": [
            ("import csv, hashlib, json, subprocess, sys, shlex",
             "import csv, hashlib, json, os, subprocess, sys, shlex"),
            ("root=Path(protocol['generator_worktree'])",
             "root=Path(os.environ['HLST_TABLE_I_GENERATOR'])"),
            ("Path(protocol['source_root'])",
             "Path(os.environ['HLST_TABLE_I_SMARTNIALMETER'])"),
            ("    verify(Path(bank['path']),bank['sha256'])",
             "    bank['path'] = os.environ['HLST_TABLE_I_BANK_' + key.upper()]\n"
             "    verify(Path(bank['path']),bank['sha256'])"),
        ],
        "score.py": [
            ("import json, sys, itertools", "import json, os, sys, itertools"),
            ("Path(p['source_root'])", "Path(os.environ['HLST_TABLE_I_SMARTNIALMETER'])"),
        ],
    }
    patches = [stage_driver(name, replacements, output)
               for name, replacements in substitutions.items()]
    (output / "path-relocation.diff").write_text("".join(patches))


def verify_outputs(output, receipts):
    output_classes = {
        "scheduled_csv": [p for p in receipts if p.endswith("/trace.csv")],
        "event_csv": [p for p in receipts if p.endswith("/trace.events.csv")],
        "flat_csv": [p for p in receipts if p.endswith("/flat-guide.csv")],
        "scores_csv": [p for p in receipts if "/" not in p and p.endswith(".csv")],
    }
    expected_counts = {"scheduled_csv": 18, "event_csv": 18, "flat_csv": 3, "scores_csv": 14}
    counts = {name: len(paths) for name, paths in output_classes.items()}
    if counts != expected_counts:
        raise RuntimeError(f"Unexpected archive coverage: {counts}")
    matches = {}
    for paths in output_classes.values():
        for relative in paths:
            verify(output / relative, receipts[relative])
            matches[relative] = receipts[relative]
    keys = ("recipe_sha256", "input_sha256", "csv_sha256")
    manifest_paths = [p for p in receipts if p.endswith("/trace.manifest.json")]
    if len(manifest_paths) != counts["scheduled_csv"]:
        raise RuntimeError("Manifest coverage does not match scheduled runs.")
    for name in manifest_paths:
        before = json.loads((ARCHIVE / name).read_text())
        after = json.loads((output / name).read_text())
        for key in keys:
            if before[key] != after[key]:
                raise RuntimeError(f"Manifest {key} mismatch: {name}")
        if before["software"]["generator_files_sha256"] != after["software"]["generator_files_sha256"]:
            raise RuntimeError(f"Generator identity mismatch: {name}")
    receipt = {"status": "verified", "byte_identical_counts": counts,
               "matched_manifest_recipe_input_output_and_generator_records": len(manifest_paths),
               "matched_sha256": matches}
    (output / "replay-verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Verified {counts} and {len(manifest_paths)} manifest records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-tree", type=Path, required=True)
    parser.add_argument("--smartnialmeter-root", type=Path, required=True,
                        help="Directory containing raw/building_06 and raw/building_19")
    parser.add_argument("--empirical-bank", type=Path, default=REUSE_BANK,
                        help="Exact R1Hz reuse bank, default is the bundled bank if present")
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh directory for the generated traces and score tables")
    args = parser.parse_args()
    if not args.empirical_bank.is_file():
        parser.error("Supply the reconstructed measured-reuse NPZ with --empirical-bank.")
    output = args.output.resolve()
    output.mkdir(parents=True)
    receipts = receipt_hashes()
    stage(output, receipts)
    empirical_bank = args.empirical_bank.absolute()
    empirical_sha = json.loads((ARCHIVE / "freeze/banks.json").read_text())["empirical_reuse"]["sha256"]
    verify(empirical_bank, empirical_sha)
    if empirical_bank.name != REUSE_BANK.name:
        # The original manifest records the basename as part of the recipe identity.
        shutil.copyfile(empirical_bank, output / REUSE_BANK.name)
        empirical_bank = output / REUSE_BANK.name
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(
        HLST_TABLE_I_GENERATOR=str(args.generator_tree.resolve()),
        HLST_TABLE_I_SMARTNIALMETER=str(args.smartnialmeter_root.resolve()),
        HLST_TABLE_I_BANK_WAVEFORMS=str(SHARED_BANK.absolute()),
        HLST_TABLE_I_BANK_EMPIRICAL_REUSE=str(empirical_bank),
        MPLCONFIGDIR=str(output / "mpl"),
        MPLBACKEND="Agg",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    for script in ("generate.py", "score.py"):
        subprocess.run([sys.executable, str(output / script)], cwd=output, env=env, check=True)
    verify_outputs(output, receipts)


if __name__ == "__main__":
    main()
