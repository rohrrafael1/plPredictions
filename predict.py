"""Forecast a matchup or fixture CSV using the saved model snapshot."""
import argparse, json
from datetime import date
from pathlib import Path
import pandas as pd
import joblib
from download_data import canonical
from train import forecast, ROOT

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home'); parser.add_argument('--away')
    parser.add_argument('--date',default=date.today().isoformat())
    parser.add_argument('--fixtures',type=Path,help='CSV with date,home,away columns')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    model_path=ROOT/'models'/'model.joblib'
    if not model_path.exists(): parser.error('Run python train.py --as-of 2026-11-10 first to create the saved ensemble.')
    bundle=joblib.load(model_path)
    if args.fixtures:
        fixtures=pd.read_csv(args.fixtures,parse_dates=['date'])
        if not {'date','home','away'}.issubset(fixtures.columns): parser.error('Fixture CSV requires date,home,away')
    else:
        if not args.home or not args.away: parser.error('Supply --home and --away, or --fixtures')
        fixtures=pd.DataFrame([dict(date=pd.Timestamp(args.date),home=args.home,away=args.away)])
    if fixtures.empty: parser.error('No fixtures supplied')
    if fixtures[['date','home','away']].isna().any().any(): parser.error('Missing fixture values')
    for col in ['home','away']: fixtures[col]=fixtures[col].map(canonical)
    known=set(bundle['state'].teams)
    source=pd.read_csv(ROOT/'data'/'matches.csv')
    known |= set(source.home)|set(source.away)
    unknown=(set(fixtures.home)|set(fixtures.away))-known
    if unknown: parser.error(f'Unknown team names: {sorted(unknown)}. Use names shown in the dashboard.')
    if (fixtures.home==fixtures.away).any(): parser.error('A team cannot play itself')
    if (fixtures.date<=pd.Timestamp(bundle['as_of'])).any():
        parser.error(f"This model was fitted as of {bundle['as_of']}; choose a later match date. Use holdout_predictions.csv for historical predictions.")
    fixtures['season']=fixtures.date.map(lambda d:f'{d.year if d.month>=7 else d.year-1}-{str(d.year+1 if d.month>=7 else d.year)[-2:]}')
    predictions=forecast(bundle,fixtures)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(predictions).to_csv(args.output,index=False)
        print(f'Saved {len(predictions)} predictions to {args.output}')
    else: print(json.dumps(dict(model_as_of=bundle['as_of'],latest_result=bundle['latest_result'],
                                notice='Snapshot forecast; no results after latest_result, injuries or lineups are included.',predictions=predictions),indent=2))

if __name__=='__main__': main()
