"""Report which replay outputs match the verified original SHA-256 digests."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-exact", action="store_true", help="Fail if any output differs byte for byte")
    args = parser.parse_args()

    package = Path(__file__).resolve().parent
    expected = json.loads((package / "evidence" / "output-sha256.json").read_text())
    output = Path(os.environ["TABLE_V_OUTPUT"]) / "field-v1"
    observed = {}
    for name in expected:
        with (output / name).open("rb") as stream:
            observed[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    matches = {name: observed[name] == value for name, value in expected.items()}
    result = {"exact_match": matches, "observed_sha256": observed}
    (output / "output-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Byte-identical archived outputs: {sum(matches.values())}/{len(matches)}")
    if args.require_exact and not all(matches.values()):
        raise SystemExit("Replay output hashes differ: " + ", ".join(name for name, equal in matches.items() if not equal))


if __name__ == "__main__":
    main()
