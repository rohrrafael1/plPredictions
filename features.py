"""Only prior dates enter a match's features; all same-day results update together."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse
import copy
from datetime import date
import math
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ['elo_diff', 'home_gf', 'home_ga', 'away_gf', 'away_ga',
                   'form_points', 'fast_gd', 'venue_edge', 'rest_diff',
                   'home_experience', 'away_experience']


def _validate_fixtures(frame):
    required = {'date', 'season', 'home', 'away'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(frame.columns))}')
    if not pd.api.types.is_datetime64_any_dtype(frame.date.dtype):
        raise ValueError('Dates must be parsed with pandas.to_datetime first')
    if frame.date.dt.tz is not None or frame.date.isna().any() or not frame.date.eq(frame.date.dt.normalize()).all():
        raise ValueError('Dates must be valid timezone-free calendar dates')
    for column in ['home', 'away']:
        if not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError('Team names must be nonempty strings')
    if frame.home.eq(frame.away).any():
        raise ValueError('A team cannot play itself')
    seasons = frame.season.astype('string')
    if not seasons.str.fullmatch(r'\d{4}-\d{2}', na=False).all():
        raise ValueError('Seasons must have YYYY-YY format')
    if not seasons.str[-2:].astype(int).eq((seasons.str[:4].astype(int) + 1) % 100).all():
        raise ValueError('Season end must follow its starting year')

@dataclass
class Team:
    elo: float=1450.
    gf: float=1.2
    ga: float=1.5
    points: float=1.1
    fast_gf: float=1.2
    fast_ga: float=1.5
    venue_h: float=0.
    venue_a: float=0.
    n: int=0
    last: object=None
    season: str=''

class FeatureState:
    def __init__(self): self.teams={}; self.last_date=None
    def team(self,name,season):
        if name not in self.teams: self.teams[name]=Team()
        t=self.teams[name]
        if t.season and t.season!=season:
            # Retain strength, partially regress offseason drift; long-absent clubs are conservative.
            gap=int(season[:4])-int(t.season[:4])
            decay=0.8**gap
            t.elo=1500+decay*(t.elo-1500)
            for key,prior in [('gf',1.35),('ga',1.35),('fast_gf',1.35),('fast_ga',1.35),('points',1.35)]:
                setattr(t,key,decay*getattr(t,key)+(1-decay)*prior)
            t.venue_h*=decay; t.venue_a*=decay
        t.season=season
        return t
    def features(self,row):
        h=self.team(row.home,row.season); a=self.team(row.away,row.season)
        def rest(t): return min(21,max(1,(row.date-t.last).days)) if t.last is not None else 14
        return dict(elo_diff=(h.elo-a.elo)/400,home_gf=h.gf,home_ga=h.ga,away_gf=a.gf,away_ga=a.ga,
                    form_points=h.points-a.points,fast_gd=(h.fast_gf-h.fast_ga)-(a.fast_gf-a.fast_ga),
                    venue_edge=h.venue_h-a.venue_a,rest_diff=(rest(h)-rest(a))/7,
                    home_experience=min(h.n,38)/38,away_experience=min(a.n,38)/38)
    def update_batch(self,batch):
        # Compute Elo deltas with pre-day ratings before applying any results.
        changes=[]
        for row in batch.itertuples():
            h=self.team(row.home,row.season); a=self.team(row.away,row.season)
            expected=1/(1+10**(-(h.elo-a.elo+65)/400))
            actual=1 if row.hg>row.ag else .5 if row.hg==row.ag else 0
            delta=20*(1+0.3*math.log1p(abs(row.hg-row.ag)))*(actual-expected)
            changes.append((row,h,a,delta))
        for row,h,a,delta in changes:
            h.elo+=delta; a.elo-=delta
            for t,gf,ga,venue in [(h,row.hg,row.ag,'venue_h'),(a,row.ag,row.hg,'venue_a')]:
                t.gf=.90*t.gf+.10*gf; t.ga=.90*t.ga+.10*ga
                t.fast_gf=.75*t.fast_gf+.25*gf; t.fast_ga=.75*t.fast_ga+.25*ga
                t.points=.9*t.points+.1*(3 if gf>ga else 1 if gf==ga else 0)
                setattr(t,venue,.85*getattr(t,venue)+.15*(gf-ga))
                t.n+=1; t.last=row.date
            self.last_date=row.date

def build_features(matches):
    """Return sorted completed history, aligned pre-match features, and state.

    Incomplete fixtures must be excluded by the caller. All matches on a date
    receive their features before any result from that date is applied.
    """
    _validate_fixtures(matches)
    if not {'hg', 'ag'}.issubset(matches.columns):
        raise ValueError('Completed history needs hg and ag columns')
    for column in ['hg', 'ag']:
        values = matches[column]
        if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError('Goals must be finite nonnegative integers')
        if not (np.isfinite(values) & values.ge(0) & values.eq(np.floor(values))).all():
            raise ValueError('Goals must be finite nonnegative integers; remove incomplete fixtures')
    appearances = pd.concat([matches[['date', 'home']].rename(columns={'home': 'team'}),
                             matches[['date', 'away']].rename(columns={'away': 'team'})])
    if appearances.duplicated(['date', 'team']).any():
        raise ValueError('Completed history cannot contain multiple games per team on one date')
    data=matches.sort_values(['date','home','away']).reset_index(drop=True)
    season_years = data.season.str[:4].astype(int)
    for column in ['home', 'away']:
        if (season_years.groupby(data[column]).diff().dropna() < 0).any():
            raise ValueError('Team seasons must move forward in chronological history')
    state=FeatureState(); rows=[]
    for _,batch in data.groupby('date',sort=True):
        rows.extend(state.features(r) for r in batch.itertuples())
        state.update_batch(batch)
    return data,pd.DataFrame(rows, columns=FEATURE_COLUMNS, dtype=float),state

def future_features(state,fixtures):
    """Evaluate independent future scenarios without changing saved history."""
    _validate_fixtures(fixtures)
    if state.last_date is not None and (fixtures.date<=state.last_date).any():
        raise ValueError('Forecast date must follow the latest observed result')
    # Every row is an independent scenario, including rows spanning different seasons.
    return pd.DataFrame([copy.deepcopy(state).features(r) for r in fixtures.itertuples()],
                        columns=FEATURE_COLUMNS, dtype=float)


def main():
    parser = argparse.ArgumentParser(description='Export chronological pre-match features from completed results.')
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent/'data/matches.csv')
    parser.add_argument('--as-of', type=date.fromisoformat, default=date.today(), help='Latest included result date (YYYY-MM-DD)')
    parser.add_argument('--output', type=Path, default=Path('work/features.csv'))
    args = parser.parse_args()
    matches = pd.read_csv(args.input, parse_dates=['date'])
    completed = matches[matches.hg.notna() & matches.ag.notna() & (matches.date <= pd.Timestamp(args.as_of))].copy()
    if completed.empty:
        parser.error('No completed matches are available on or before the cutoff')
    data, features, state = build_features(completed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([data, features], axis=1).to_csv(args.output, index=False)
    print(f'Wrote {len(data)} completed matches and {len(features.columns)} features to {args.output}')
    print(f'Latest observed result: {state.last_date:%Y-%m-%d}. No model has been fitted.')


if __name__ == '__main__':
    main()
