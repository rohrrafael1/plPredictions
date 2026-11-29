"""Download the CC0 OpenFootball EPL archive, with provenance and validation."""
from __future__ import annotations
import argparse, hashlib, json, urllib.request, urllib.error
from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = 'https://raw.githubusercontent.com/openfootball/football.json/master'

def canonical(name):
    name = name.strip()
    for suffix in (' FC', ' AFC'):
        if name.endswith(suffix): name = name[:-len(suffix)]
    return {'AFC Bournemouth':'Bournemouth','Brighton & Hove Albion':'Brighton',
            'Wolverhampton Wanderers':'Wolves','Queens Park Rangers':'QPR',
            'West Bromwich Albion':'West Brom', 'Cardiff':'Cardiff City',
            'Hull':'Hull City', 'Stoke':'Stoke City'}.get(name, name)

def parse_season(payload, season, as_of):
    matches = payload.get('matches')
    if matches is None:
        matches = [m for r in payload['rounds'] for m in r['matches']]
    rows=[]
    for m in matches:
        day = pd.Timestamp(m['date'])
        if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
            raise ValueError('Match dates must be valid timezone-free calendar dates')
        score = m.get('score', {})
        if isinstance(score, dict): score = score.get('ft')
        if score is None: score = [None,None]
        if not isinstance(score, list) or len(score)!=2:
            raise ValueError(f'Invalid score: {m}')
        hg,ag=score
        if any(x is not None and (type(x) is not int or x < 0) for x in score):
            raise ValueError(f'Invalid goals: {m}')
        complete = hg is not None and ag is not None and day<=pd.Timestamp(as_of)
        rows.append(dict(season=season,date=day.strftime('%Y-%m-%d'),
                         home=canonical(m['team1']),away=canonical(m['team2']),
                         hg=hg if complete else None, ag=ag if complete else None,
                         result=('H' if hg>ag else 'A' if hg<ag else 'D') if complete else None))
    frame=pd.DataFrame(rows, columns=['season','date','home','away','hg','ag','result'])
    if (frame.home.eq('') | frame.away.eq('')).any():
        raise ValueError('Team names must not be empty')
    if frame.duplicated(['date','home','away']).any(): raise ValueError(f'Duplicate matches in {season}')
    if (frame.home==frame.away).any(): raise ValueError('Same team playing itself')
    return frame

def download(as_of, refresh=False, offline=False, data_dir=None):
    """Normalize cached snapshots or fetch missing files.

    ``offline`` forbids network access and refuses missing season files. Cached
    retrieval times are retained only when a previous manifest's hash matches;
    file modification times are not evidence of when a file was downloaded.
    """
    if refresh and offline:
        raise ValueError('--refresh and --offline cannot be combined')
    data_dir=Path(data_dir) if data_dir is not None else ROOT/'data'
    raw=data_dir/'raw'; raw.mkdir(parents=True,exist_ok=True)
    manifest_path=data_dir/'manifest.json'
    previous={}
    if manifest_path.exists():
        previous={item['season']:item for item in json.loads(manifest_path.read_text(encoding='utf-8'))['files']}
    manifest=[]; frames=[]
    last_year = as_of.year if as_of.month>=7 else as_of.year-1
    for year in range(2010,last_year+1):
        season=f'{year}-{str(year+1)[-2:]}'
        path=raw/f'{season}.json'; url=f'{BASE}/{season}/en.1.json'
        retrieved_at=None
        if refresh or not path.exists():
            if offline:
                raise FileNotFoundError(f'Missing offline snapshot: {path}')
            try:
                req=urllib.request.Request(url,headers={'User-Agent':'Personal-EPL-model/1.0'})
                with urllib.request.urlopen(req,timeout=60) as response: content=response.read()
                json.loads(content)
                path.write_bytes(content)
                retrieved_at=datetime.now(timezone.utc).isoformat()
            except urllib.error.HTTPError as exc:
                if exc.code==404 and year==last_year: continue
                raise
        content=path.read_bytes()
        checksum=hashlib.sha256(content).hexdigest()
        prior=previous.get(season,{})
        if retrieved_at is None and prior.get('sha256')==checksum:
            retrieved_at=prior.get('retrieved_at')
        frame=parse_season(json.loads(content),season,as_of)
        frames.append(frame)
        manifest.append(dict(season=season,url=url,sha256=checksum,
                             records=len(frame),completed=int(frame.hg.notna().sum()),
                             retrieved_at=retrieved_at))
        print(f'{season}: {len(frame)} fixtures, {frame.hg.notna().sum()} results',flush=True)
    if not frames:
        raise ValueError('No season data is available for this cutoff')
    data=pd.concat(frames,ignore_index=True).sort_values(['date','home','away']).reset_index(drop=True)
    if data.duplicated(['date','home','away']).any(): raise ValueError('Cross-season duplicate')
    data.to_csv(data_dir/'matches.csv',index=False)
    manifest_path.write_text(json.dumps(dict(as_of=as_of.isoformat(),
        source='https://github.com/openfootball/football.json',license='CC0-1.0',files=manifest),indent=2),encoding='utf-8')
    lic=raw/'LICENSE.md'
    if not lic.exists():
        bundled=ROOT/'DATA_LICENSE.md'
        if bundled.exists():
            lic.write_bytes(bundled.read_bytes())
        elif offline:
            raise FileNotFoundError('Offline source license is missing')
        else:
            with urllib.request.urlopen(f'{BASE}/LICENSE.md',timeout=30) as response: lic.write_bytes(response.read())
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--as-of',default=date.today().isoformat(),help='Latest allowed completed-result date (YYYY-MM-DD)')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--refresh',action='store_true',help='Fetch current upstream files, replacing cached snapshots')
    mode.add_argument('--offline',action='store_true',help='Use cached snapshots only; never access the network')
    p.add_argument('--data-dir',type=Path,help='Alternate output/cache directory (default: data beside this script)')
    args=p.parse_args(); download(date.fromisoformat(args.as_of),args.refresh,args.offline,args.data_dir)
