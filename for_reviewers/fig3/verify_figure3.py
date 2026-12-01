"""Reproduce Figure 3 from the archived recipe and original data files."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
from io import StringIO
from pathlib import Path
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'figure3-run.manifest.json'
PLOT_SHA256 = 'e2145cec73dbe59023a56418cc4da286b6dc6279fc124534f6e74169681c9732'
AMPDS_SHA256 = 'c5564ba459b74b3df4ca6379769f953526ea3e00cc214f6d8bb914dd8fc11fad'


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def require_digest(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch for {path}: expected {expected}, got {actual}')


def run_replay(options, manifest):
    for name, expected in manifest['software']['generator_files_sha256'].items():
        require_digest(options.source / 'synth_gen_tool' / name, expected)
    for key, directory in [('weather', options.hue_dir), ('profile', HERE)]:
        identity = manifest['inputs'][key]
        require_digest(directory / identity['filename'], identity['sha256'])
    identity = manifest['inputs']['waveform_bank']
    if options.bank.name != identity['filename']:
        raise ValueError(f"The archived recipe requires the bank name {identity['filename']}")
    require_digest(options.bank, identity['sha256'])
    require_digest(options.ampds, AMPDS_SHA256)

    options.output_dir.mkdir(parents=True, exist_ok=False)
    source_guide = pd.read_csv(options.hue_dir / 'Residential_1.csv')
    ends = pd.to_datetime(source_guide.date) + pd.to_timedelta(source_guide.hour, unit='h')
    start = pd.Timestamp(manifest['start'])
    stop = pd.Timestamp(manifest['end_exclusive'])
    guide = options.output_dir / 'guide.csv'
    source_guide.loc[ends.gt(start) & ends.le(stop)].to_csv(guide, index=False)
    require_digest(guide, manifest['inputs']['utility']['sha256'])

    output = options.output_dir / 'house1-seed1308.csv'
    command = [sys.executable, '-B', '-E', '-m', 'synth_gen_tool.household',
               '--from-manifest', str(MANIFEST), '--output', str(output)]
    for directory in (options.output_dir, options.hue_dir, HERE, options.bank.parent):
        command.extend(('--input-dir', str(directory)))
    environment = dict(os.environ, MPLBACKEND='Agg',
                       MPLCONFIGDIR=str(options.output_dir / 'mplconfig'))
    subprocess.run(command, cwd=options.source, env=environment, check=True)
    return guide, output


def pulses(series):
    times = pd.DatetimeIndex(series.index)
    high = series.to_numpy() > 1500
    edge = np.diff(np.r_[False, high, False].astype(np.int8))
    starts = np.flatnonzero(edge == 1)
    ends = np.flatnonzero(edge == -1)
    return [
        [(times[lo]).isoformat(sep=' '), (times[hi-1]+pd.Timedelta(minutes=1)).isoformat(sep=' ')]
        for lo,hi in zip(starts,ends)
    ]


def main():
    if not __debug__:
        raise RuntimeError('Run the verification without Python optimization flags')
    args = ArgumentParser(description=__doc__)
    for name in ('source', 'hue-dir', 'ampds', 'bank', 'output-dir'):
        args.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    args.add_argument('--tex', type=Path,
                      help='also check the Figure 3 PGFPlots table in manuscript source')
    o = args.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    assert manifest['generation_config']['seed']==1308
    guide_path, minute_csv = run_replay(o, manifest)
    event_path = minute_csv.with_suffix('.events.csv')
    expected_csv = manifest['output_sha256'][minute_csv.name]
    expected_events = manifest['output_sha256'][event_path.name]
    require_digest(minute_csv, expected_csv)
    require_digest(event_path, expected_events)

    guide = pd.read_csv(guide_path)
    ends = pd.to_datetime(guide.date) + pd.to_timedelta(guide.hour,unit='h')
    assert len(ends)==168 and (ends.diff().iloc[1:]==pd.Timedelta(hours=1)).all()
    origin = ends.iloc[0]-pd.Timedelta(hours=1)
    span = pd.date_range(origin,periods=60*len(ends),freq='min')
    simulated = pd.read_csv(minute_csv,parse_dates=['timestamp']).set_index('timestamp')
    assert simulated.index.equals(span)
    hourly_energy = simulated.mains.to_numpy().reshape(168,60).sum(axis=1)/60000
    difference = np.abs(guide.energy_kWh-hourly_energy)
    np.testing.assert_allclose(hourly_energy,guide.energy_kWh,atol=1e-12,rtol=0)

    raw_meas = ['WHE','FGE','CWE','CDE','DWE']
    raw_sim = ['mains','fridge','washer','dryer','dishwasher']
    measured = pd.read_csv(o.ampds,usecols=['UNIX_TS',*raw_meas])
    measured.index = pd.to_datetime(measured.pop('UNIX_TS'),unit='s',utc=True).dt.tz_convert('America/Vancouver').dt.tz_localize(None)
    chart = pd.date_range('2013-02-25 11:00',periods=600,freq='min')
    expect = np.column_stack((measured.loc[chart,raw_meas].to_numpy(),simulated.loc[chart,raw_sim].to_numpy()))/1000
    rounded_plot = np.rint(expect * 1e10).astype('<i8')
    plot_digest = sha256(rounded_plot.tobytes()).hexdigest()
    assert plot_digest == PLOT_SHA256
    if o.tex is not None:
        text = o.tex.read_text().split('% BEGIN TRACE COMPARISON PLOT',1)[1]
        match = re.search(r'\\pgfplotstableread\{\s*(minute measMains.*?)\n\}\\traceganComparisonData',text,re.S)
        assert match is not None
        table = pd.read_csv(StringIO(match.group(1)),sep=r'\s+')
        np.testing.assert_array_equal(table.minute,np.arange(601))
        np.testing.assert_array_equal(table.iloc[-1,1:],table.iloc[-2,1:])
        np.testing.assert_allclose(table.iloc[:-1,1:].to_numpy(),expect,rtol=0,atol=1e-13)

    events = pd.read_csv(event_path)
    dryer = events[events.channel=='dryer'].set_index('event_id')
    assert list(dryer.index)==['dryer-1','dryer-2','dryer-3']
    assert dryer.status.eq('complete').all()
    np.testing.assert_array_equal(dryer.delivered_end_s-dryer.start_s,np.full(3,2176))
    np.testing.assert_array_equal(dryer.proposed_kWh,dryer.delivered_kWh)
    energy = dryer.delivered_kWh.sum()
    minute_energy = simulated.dryer.sum()/60000
    np.testing.assert_allclose(energy,minute_energy,atol=1e-12,rtol=0)

    case = dryer.loc['dryer-2']
    case_start = origin+pd.Timedelta(seconds=int(case.start_s))
    case_end = origin+pd.Timedelta(seconds=int(case.delivered_end_s))
    indices = pd.date_range(case_start.floor('min'),case_end.ceil('min'),freq='min',inclusive='left')
    pad_before = int((case_start-case_start.floor('min')).total_seconds())
    pad_after = len(indices)*60-pad_before-2176
    with np.load(o.bank) as bank:
        (sample,) = np.flatnonzero(bank['sample_ids']=='eval:326')
        assert bank['labels'][sample]==2
        wave = bank['watts'][sample,0].astype(float).clip(min=0)
    minute_wave = np.pad(wave,(pad_before,pad_after)).reshape(-1,60).mean(axis=1)
    casetrace = simulated.loc[indices,'dryer']
    np.testing.assert_allclose(casetrace,minute_wave,atol=1e-9,rtol=0)
    ensemble_match_ids = []
    with np.load(o.bank) as bank:
        for i in np.flatnonzero(bank['labels']==2):
            x = bank['watts'][i,0].astype(float).clip(min=0)
            y = np.pad(x,(pad_before,pad_after)).reshape(-1,60).mean(axis=1)
            if np.allclose(casetrace,y,atol=1e-9,rtol=0):
                ensemble_match_ids.append(str(bank['sample_ids'][i]))
    assert ensemble_match_ids==['eval:326']

    measured_case = measured.loc[pd.date_range('2013-02-25 16:53',periods=31,freq='min'),'CDE']
    measured_pulses, replay_pulses = pulses(measured_case),pulses(casetrace)
    assert len(measured_pulses)==6 and len(replay_pulses)==4
    np.testing.assert_allclose(measured.loc[span,'CDE'].sum()/60000,17.05,atol=0.005,rtol=0)
    result = dict(
        minute_csv_sha256=expected_csv, event_ledger_sha256=expected_events,
        pdf_hash_matches={name: digest(o.output_dir / name) == expected
                          for name, expected in manifest['output_sha256'].items()
                          if name.endswith('.pdf')},
        guide_hours=len(guide), matching_minutes=len(span), max_absolute_hourly_error_kwh=float(difference.max()),
        guide_total_kwh=float(guide.energy_kWh.sum()), generated_total_kwh=float(hourly_energy.sum()),
        embedded_plot_rows_verified=len(chart), embedded_plot_sha256=plot_digest,
        manuscript_source_checked=o.tex is not None, weekly_dryer_kwh=float(energy),
        dryer_episode_delivered_kwh={k:float(v) for k,v in dryer.delivered_kWh.items()},
        figure3_event_id='dryer-2', figure3_waveform_bank_sample_id='eval:326',
        figure3_event_start_local=case_start.isoformat(sep=' '), figure3_event_end_exclusive_local=case_end.isoformat(sep=' '),
        measured_cycle_pulses_above_1500w=len(measured_pulses),
        synthetic_cycle_pulses_above_1500w=len(replay_pulses))
    (o.output_dir / 'figure3-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
