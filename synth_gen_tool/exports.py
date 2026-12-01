"""Companion exports from the single canonical household CSV."""
import hashlib
from datetime import timezone, timedelta

import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def describe_run(args, names, bank_names, start, total, guide_cadence, weather):
    """Describe effective choices without embedding raw recordings or personal paths."""
    from importlib.metadata import version
    from pathlib import Path
    import sys

    sources={}
    for role,path,used in [
        ("utility",args.utility_csv,not args.feeling_lucky),
        ("weather",args.weather_csv,args.weather_csv is not None),
        ("profile",args.profile,args.profile is not None),
        ("waveform_bank",args.waveforms,bool(bank_names)),
    ]:
        sources[role]={"used":used,"filename":path.name if path else None,
                       "sha256":digest(path) if used and path else None}
    actual_bg=("varying" if args.feeling_lucky else "constant") if args.background=="auto" else args.background
    channels={}
    for name in names:
        if name=="pv":
            waveform="solar elevation with seeded clouds and multiplicative Gaussian noise"
            schedule="solar position on the native grid"
        elif name in {"heating","cooling","heat-pump"}:
            dynamic=name=="heat-pump" and args.thermal is not None
            waveform="indoor temperature and hysteresis" if dynamic else "weather-driven duty cycle"
            schedule="stateful thermal control" if dynamic else "15-minute control period"
        else:
            model=args.cycles.get(name,{})
            waveform="waveform bank" if name in bank_names else "phase sequence"
            if "oven_thermostats" in model:
                waveform="thermostat pair resampling"
            elif "heater_cycle" in model:
                waveform="heater cycling"
            if name in ("washer","dryer") and getattr(args,"laundry_weeks",None) and args.routine!="idle":
                schedule="activity day resampling" if args.routine=="activity" else "paired laundry calendar"
            elif "day_schedule" in model:
                schedule="active-day schedule"
            elif "start_gaps_seconds" in model:
                schedule="empirical start gaps"
            else:
                schedule="seeded idle gaps"
        channels[name]={"waveform":waveform,"schedule":schedule,
                        "power_multiplier":args.scales.get(name,1.),
                        "role":"positive production" if name=="pv" else "consumption"}
    return dict(
        inputs=sources, channels_resolved=channels,
        software={"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,
                  "matplotlib":version("matplotlib"),
                  "generator_files_sha256":{p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}},
        design_choices={
            "background":{"model":actual_bg,"source":"synthetic unassigned load",
                          "normalization":"per guide interval" if guide_cadence else "scenario power scale"},
            "meter_policy":"retain full-second prefix; curtail remainder" if guide_cadence else "unconstrained simulation",
            "priority":args.priority,
            "weather_source":weather,
            "mains_identity":"background + sum(consumption) - positive PV",
            "aggregation":"one-second native watts; duration-weighted mean per export bin",
            "guide_energy_check":"exact on native grid; bins crossing guide boundaries lose within-bin timing" if guide_cadence else None,
            "histogram":"time-weighted distribution per channel",
            "trace_pdf":"ordered first, minimum, maximum and last sample in each overview bucket",
            "event_accounting":"waveform proposals within horizon; HVAC control segments and PV processing blocks; state depends on delivered heat",
        },
        recording={"samples":(total+args.step_seconds-1)//args.step_seconds,
                   "duration_seconds":total,"start_inclusive":str(start),
                   "end_exclusive":str(start+pd.Timedelta(seconds=total)),
                   "timezone":str(start.tzinfo) if start.tzinfo else f"fixed UTC offset {args.utc_offset:+g} hours"},
    )


def trace_pdf(csv, path, cols, rows, step):
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    width = max(1,(rows+1999)//2000)
    with mpl.rc_context({"font.family":["Times New Roman","serif"],"pdf.fonttype":42}), PdfPages(path,metadata={"CreationDate":None,"ModDate":None}) as pdf:
        for col in cols:
            fig=Figure(figsize=(10,4),layout="constrained")
            ax=fig.subplots()
            times, watts = [], []
            for chunk in pd.read_csv(csv,usecols=[col],chunksize=width*max(1,65536//width)):
                for pos in range(0,len(chunk),width):
                    v=chunk[col].iloc[pos:pos+width]
                    for i in sorted(set([v.index[0],v.idxmin(),v.idxmax(),v.index[-1]])):
                        times.append(i*step/3600)
                        watts.append(v.loc[i])
            ax.plot(times,watts,lw=.7)
            ax.set(title=col,xlabel="Hours from start",ylabel="Mean active power (W)")
            pdf.savefig(fig)


def write_hdf(csv,path,cols,step,offset):
    types={"washer":"washing machine","dryer":"tumble dryer","wall-oven":"oven",
           "heat-pump":"heat pump","cooling":"air conditioner",
           "heating":"electric space heater"}
    meters={}
    appliances=[]
    with pd.HDFStore(path,"w",complevel=4,complib="zlib") as store:
        for chunk in pd.read_csv(csv,chunksize=65536):
            index=pd.DatetimeIndex(pd.to_datetime(chunk.pop("timestamp"),format="ISO8601"))
            if index.tz is None:
                index=index.tz_localize(timezone(timedelta(hours=offset)))
            index=index.tz_convert("UTC").as_unit("ns")
            for n,col in enumerate(cols,1):
                key=f"/building1/elec/meter{n}"
                frame=pd.DataFrame(chunk[col].to_numpy(),index=index,
                    columns=pd.MultiIndex.from_tuples([("power","active")],names=["physical_quantity","type"]))
                store.append(key,frame,format="table")
                meters[n]=dict(device_model="TraceGAN",data_location=key,name=col)
                meters[n].update({"site_meter":True} if n==1 else {"submeter_of":0})
                if n>1 and col not in ("background","pv") and not any(n in a["meters"] for a in appliances):
                    appliances.append(dict(type=types.get(col,col),instance=1,meters=[n]))
        store.get_node("/")._v_attrs.metadata=dict(name="TraceGAN",long_name="TraceGAN synthetic household",
            timezone="UTC",meter_devices={"TraceGAN":dict(model="TraceGAN",sample_period=step,max_sample_period=step,
            measurements=[dict(physical_quantity="power",type="active",units="W")])})
        store.get_node("/building1")._v_attrs.metadata=dict(instance=1,elec_meters=meters,appliances=appliances)
