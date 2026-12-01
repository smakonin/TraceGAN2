"""Prepare only the pinned ENERTALK training and validation weeks."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

package=Path(__file__).resolve().parent
out=Path(os.environ["TABLE_V_OUTPUT"]).resolve()
out.mkdir(parents=True,exist_ok=True)
src=Path(os.environ["ENERTALK_ARCHIVES"]).resolve()
cases=json.loads((package/"enertalk-development-inputs.json").read_text())["cases"]
members=json.loads((package/"enertalk-members.json").read_text())

def seconds(z,entries,meter,start,end):
    chunks=[]
    for rec in entries:
        if rec["meter_id"]!=meter or rec["last_timestamp_ms"]<start or rec["first_timestamp_ms"]>=end:
            continue
        info=z.getinfo(rec["member"])
        assert info.CRC==rec["crc32"]
        d=pq.read_table(io.BytesIO(z.read(info)),columns=["timestamp","active_power"]).to_pandas()
        chunks.append(d[d.timestamp.between(start,end,inclusive="left")])
    if not chunks:
        return pd.Series(dtype=float)
    d=pd.concat(chunks).drop_duplicates()
    valid=~d.timestamp.duplicated(keep=False)&np.isfinite(d.active_power)&(d.active_power>=0)
    return d.loc[valid].groupby(d.loc[valid,"timestamp"]//1000).active_power.mean()

def counts(mask):
    a,b=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2).T
    lengths=b-a
    return (len(a),int(np.maximum(lengths-98,0).sum()),int((lengths//99).sum()))

rows=[]
for role in ["train","validation"]:
    for r in (case for case in cases if case["role"]==role):
        home=r["home"]
        archive=src/r["filename"]
        with archive.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==r["archive_sha256"]
        entries=members[home]
        begin=pd.Timestamp(r["start_local"],tz="Asia/Seoul")
        days=[]
        with zipfile.ZipFile(archive) as z:
            for day in pd.date_range(begin,periods=7):
                start=int(day.timestamp())*1000
                series=[seconds(z,entries,r[key],start,start+86400000) for key in ("site","target")]
                joint=pd.concat(series,axis=1,keys=["mains","fridge"]).dropna()
                bins=joint.groupby(joint.index//60)
                minutes=bins.mean().reindex(range(start//60000,start//60000+1440))
                minutes["joint_seconds"]=bins.size().reindex(minutes.index,fill_value=0)
                days.append(minutes)
        frame=pd.concat(days)
        assert len(frame)==10080 and np.all(np.diff(frame.index)==1)
        enough=frame.joint_seconds>=45
        valid=enough & (frame.mains>=frame.fridge)
        frame["valid"]=valid
        frame.index=pd.to_datetime(frame.index*60,unit="s",utc=True)
        frame.index.name="timestamp_utc"
        frame.to_csv(out/f"{role}-{home}-minutes.csv.gz")
        segments,overlap,disjoint=counts(valid)
        rows.append(dict(role=role,home=home,first_day=r["start_local"],total_minutes=len(frame),insufficient=int((~enough).sum()),target_exceeds_mains=int((enough&~valid).sum()),valid_minutes=int(valid.sum()),segments=segments,stride1_99=overlap,stride99_99=disjoint))
df=pd.DataFrame(rows)
df.to_csv(out/"train-validation-counts.csv",index=False)
print(df.to_string(index=False))
