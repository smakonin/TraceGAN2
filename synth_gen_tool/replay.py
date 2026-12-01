"""Turn a JSON generation recipe into the same arguments as a normal CLI run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from .exports import digest

INPUTS={"waveforms":"waveform_bank","profile":"profile","utility_csv":"utility","weather_csv":"weather"}


def recipe_hash(recipe):
    encoded=json.dumps(recipe,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def arguments(parser, default_bank):
    argv=sys.argv[1:]
    if not any(s=="--from-manifest" or s.startswith("--from-manifest=") for s in argv):
        return parser.parse_args(),None
    replay=argparse.ArgumentParser(description="Replay a saved generator recipe")
    replay.add_argument("--from-manifest",type=Path,required=True)
    replay.add_argument("--input-dir",type=Path,action="append",default=[])
    replay.add_argument("--output",type=Path)
    opts=replay.parse_args(argv)
    record=json.loads(opts.from_manifest.read_text())
    if record.get("schema_version")!=2 or not isinstance(record.get("generation_config"),dict):
        replay.error("Expected schema_version 2 and a generation_config object")
    recipe=record["generation_config"].copy()
    argv=[]
    actions={a.dest:a for a in parser._actions if a.dest not in ("help","from_manifest")}
    unknown=set(recipe)-actions.keys()
    if unknown:
        replay.error("Unknown recipe keys: "+", ".join(sorted(unknown)))
    sources=record.get("inputs",{})
    for key,value in recipe.items():
        if value is None or key=="output":
            continue
        action=actions[key]
        flag=action.option_strings[0]
        if key in INPUTS:
            source=sources.get(INPUTS[key],{})
            provided=Path(value)
            candidates=[opts.from_manifest.parent/provided,*[d/provided for d in opts.input_dir],provided]
            if key=="waveforms" and provided.name==default_bank.name:
                candidates.append(default_bank)
            existing=[p for p in candidates if p.is_file()]
            if key=="waveforms" and not source and provided.name==default_bank.name and not existing:
                # A standalone variant may name the default even when its channels
                # are procedural. Generation opens the bank only if it is needed.
                continue
            if source.get("used") is not False:
                expected=source.get("sha256") if source.get("filename")==provided.name else None
                existing=[p for p in existing if expected is None or digest(p)==expected]
                if not existing:
                    replay.error(f"Missing or mismatched {key} {value}; supply --input-dir or update its input identity")
            value=existing[0] if existing else provided
        if isinstance(action,argparse._StoreTrueAction):
            if type(value) is not bool:
                replay.error(f"{key} must be a JSON boolean")
            if value:
                argv.append(flag)
        elif key=="appliance_scale":
            for item in value:
                argv.extend([flag,item])
        elif key=="seasonal_cloud_cover":
            argv.extend([flag,",".join(map(str,value)) if isinstance(value,list) else str(value)])
        elif key=="dryer_audit_csv":
            dest=opts.output or opts.from_manifest.parent/"replay.csv"
            argv.extend([flag,str(dest.with_suffix(".dryer-audit.csv"))])
        else:
            argv.extend([flag,str(value)])
    argv.extend(["--output",str(opts.output or opts.from_manifest.parent/"replay.csv")])
    unchanged=record.get("recipe_sha256")==recipe_hash(record["generation_config"])
    comparison=record.get("csv_sha256") if unchanged else None
    return parser.parse_args(argv),comparison
