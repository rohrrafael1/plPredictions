"""Reproducible monthly walk-forward selection, held-out evaluation and forecasts."""
from __future__ import annotations
import argparse, itertools, json, platform, warnings
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import sklearn, scipy, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
from threadpoolctl import threadpool_limits
from features import build_features, future_features
from poisson_model import GoalModel

ROOT=Path(__file__).resolve().parent
LABELS=['H','D','A']

def fit_logistic(data,X,cutoff,config):
    if not (data.date<cutoff).all(): raise ValueError('Training cutoff violation')
    columns=['elo_diff'] if config.get('elo_only') else list(X.columns)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=config['C'],max_iter=1500))
    weights=np.exp2(-(cutoff-data.date).dt.days.to_numpy()/config['half_life'])
    weights=weights/weights.mean()
    model.fit(X[columns],data.result,logisticregression__sample_weight=weights)
    return model,columns

def logistic_predict(fitted,X):
    model,cols=fitted
    p=model.predict_proba(X[cols]); classes=list(model.classes_)
    return p[:,[classes.index(c) for c in LABELS]]

def walk_forward(data,X,indices,config):
    indices=np.array(indices); out=np.zeros((len(indices),3))
    periods=data.loc[indices,'date'].dt.to_period('M')
    for month in sorted(periods.unique()):
        cutoff=month.start_time
        train=data.index[(data.date<cutoff)&(data.season>='2012-13')]
        positions=np.flatnonzero((periods==month).to_numpy()); test=indices[positions]
        if train.empty or data.loc[train,'date'].max() >= data.loc[test,'date'].min():
            raise ValueError('Walk-forward training must precede prediction dates')
        if config['kind']=='goal':
            model=GoalModel(config['half_life'],config['ridge']).fit(data.loc[train],cutoff)
            out[positions]=model.predict_proba(data.loc[test])
        elif config['kind']=='frequency':
            counts=data.loc[train,'result'].value_counts()
            out[positions]=np.array([counts.get(c,0)+1 for c in LABELS])/(len(train)+3)
        else:
            fitted=fit_logistic(data.loc[train],X.loc[train],cutoff,config)
            out[positions]=logistic_predict(fitted,X.loc[test])
    if not np.isfinite(out).all() or not np.allclose(out.sum(axis=1),1): raise ValueError('Bad probabilities')
    return out

def metrics(y,p,name):
    yi=np.array([LABELS.index(v) for v in y]); guess=p.argmax(axis=1)
    return dict(model=name,n=len(y),accuracy=float((guess==yi).mean()),
                log_loss=float(-np.log(np.clip(p[np.arange(len(y)),yi],1e-15,1)).mean()),
                brier=float(((p-np.eye(3)[yi])**2).sum(axis=1).mean()),
                draw_recall=float((guess[yi==1]==1).mean()) if (yi==1).any() else None)

def calibration(y,p):
    y=np.array([LABELS.index(v) for v in y]); output=[]
    for k,name in enumerate(['Home','Draw','Away']):
        bins=[]
        membership=np.minimum((p[:,k]*10).astype(int),9)
        for bin_index in range(10):
            mask=membership==bin_index
            if mask.any(): bins.append(dict(predicted=float(p[mask,k].mean()),observed=float((y[mask]==k).mean()),n=int(mask.sum())))
        output.append(dict(outcome=name,bins=bins))
    return output

def cluster_interval(data,p):
    correct=p.argmax(axis=1)==np.array([LABELS.index(c) for c in data.result])
    groups=data.date.dt.to_period('M').astype(str).to_numpy(); unique=np.unique(groups)
    chunks=[correct[groups==g] for g in unique]
    rng=np.random.default_rng(20261110)
    estimates=[np.concatenate([chunks[i] for i in rng.integers(0,len(chunks),len(chunks))]).mean() for _ in range(2000)]
    return np.quantile(estimates,[.025,.975]).tolist()

def forecast(bundle,fixtures):
    if fixtures.empty: return []
    if (fixtures.date<=pd.Timestamp(bundle['as_of'])).any():
        raise ValueError('Forecast dates must be later than the saved model fitting date')
    x=future_features(bundle['state'],fixtures)
    pl=logistic_predict(bundle['logistic'],x)
    pg=bundle['goal'].predict_proba(fixtures)
    w=bundle['logistic_weight']; p=w*pl+(1-w)*pg
    details=bundle['goal'].predict_details(fixtures)
    rows=[]
    for i,row in enumerate(fixtures.itertuples()):
        rows.append(dict(home=row.home,away=row.away,date=row.date.strftime('%Y-%m-%d'),
                         p_home=float(p[i,0]),p_draw=float(p[i,1]),p_away=float(p[i,2]),**details[i]))
    return rows

def train(as_of):
    all_rows=pd.read_csv(ROOT/'data'/'matches.csv',parse_dates=['date'])
    completed=all_rows[all_rows.hg.notna()&all_rows.ag.notna()&(all_rows.date<=pd.Timestamp(as_of))].copy()
    # Validate season completeness structurally, not just number of rows.
    full=[]
    for season,g in completed.groupby('season'):
        appearances=pd.concat([g.home,g.away]).value_counts()
        if len(g)==380 and len(appearances)==20 and (appearances==38).all() and not g.duplicated(['home','away']).any(): full.append(season)
    if len(full)<6: raise ValueError('Need at least six complete seasons')
    test_season=full[-1]; val_seasons=full[-3:-1]
    data,X,state=build_features(completed)
    validation=data.index[data.season.isin(val_seasons)]
    test=data.index[data.season==test_season]
    if data.loc[validation,'date'].max()>=data.loc[test,'date'].min(): raise ValueError('Season chronology invalid')
    models_dir=ROOT/'models'; models_dir.mkdir(exist_ok=True)
    reports=ROOT/'reports'; reports.mkdir(exist_ok=True)
    candidates=[]
    configs=[dict(kind='logistic',C=c,half_life=h) for c,h in itertools.product([.1,1.],[730,1460])]
    configs += [dict(kind='goal',half_life=h,ridge=r) for h,r in itertools.product([365,730],[.005,.02])]
    for config in configs:
        probs=walk_forward(data,X,validation,config)
        score=metrics(data.loc[validation,'result'],probs,str(config))
        candidates.append((score['log_loss'],config,probs))
        print(f'Validation {config}: log loss {score["log_loss"]:.5f}',flush=True)
    best_l=min((v for v in candidates if v[1]['kind']=='logistic'),key=lambda v:v[0])
    best_g=min((v for v in candidates if v[1]['kind']=='goal'),key=lambda v:v[0])
    blends=[]
    for w in [0,.25,.5,.75,1.]:
        p=w*best_l[2]+(1-w)*best_g[2]
        blends.append((metrics(data.loc[validation,'result'],p,'blend')['log_loss'],w))
    val_loss,weight=min(blends)
    selected='Poisson goal model' if weight==0 else 'Elo + form logistic model' if weight==1 else f'Ensemble ({weight:.0%} logistic / {1-weight:.0%} Poisson)'
    # Save settings before inspecting any test outcomes; no tuning after this point.
    settings=dict(test_season=test_season,validation_seasons=val_seasons,logistic=best_l[1],goal=best_g[1],
                  logistic_weight=weight,selected_model=selected,validation_log_loss=val_loss,
                  candidates=[dict(config=v[1],log_loss=v[0]) for v in candidates],
                  blends=[dict(log_loss=s,logistic_weight=w) for s,w in blends])
    (reports/'selection.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print(f'Locked selection: {selected}; test {test_season}',flush=True)
    test_l=walk_forward(data,X,test,best_l[1]); test_g=walk_forward(data,X,test,best_g[1])
    selected_p=weight*test_l+(1-weight)*test_g
    freq_config=dict(kind='frequency')
    baseline=walk_forward(data,X,test,freq_config)
    elo=walk_forward(data,X,test,dict(kind='logistic',C=1.,half_life=1460,elo_only=True))
    metric_rows=[metrics(data.loc[test,'result'],p,name) for name,p in [
        (selected,selected_p),('Historical outcome frequency',baseline),('Elo-only logistic',elo),
        ('Elo + recent form',test_l),('Poisson goal model',test_g)]]
    predictions=data.loc[test,['date','season','home','away','hg','ag','result']].copy()
    for k,c in enumerate(['home','draw','away']): predictions[f'p_{c}']=selected_p[:,k]
    predictions['prediction']=[LABELS[i] for i in selected_p.argmax(axis=1)]
    predictions.to_csv(reports/'holdout_predictions.csv',index=False)
    evaluation=dict(validation_seasons=val_seasons,test_season=test_season,selected_model=selected,
                    metrics=metric_rows,holdout_ci=cluster_interval(data.loc[test],selected_p),
                    calibration=calibration(data.loc[test,'result'],selected_p),
                    schedule='Monthly expanding-window refit; settings frozen before holdout; prior completed dates only',
                    brier_definition='Mean of sum of squared errors across H, D, A (range 0 to 2)')
    partial=data.index[data.season>test_season]
    if len(partial):
        recent=weight*walk_forward(data,X,partial,best_l[1])+(1-weight)*walk_forward(data,X,partial,best_g[1])
        evaluation['recent_check']=metrics(data.loc[partial,'result'],recent,'Later available results')
        evaluation['recent_check']['start']=data.loc[partial,'date'].min().strftime('%Y-%m-%d')
        evaluation['recent_check']['end']=data.loc[partial,'date'].max().strftime('%Y-%m-%d')
    (reports/'evaluation.json').write_text(json.dumps(evaluation,indent=2),encoding='utf-8')
    # Refit for current snapshot only after frozen evaluation is written.
    cutoff=pd.Timestamp(as_of)+pd.Timedelta(days=1)
    usable=data.index[data.season>='2012-13']
    bundle=dict(logistic=fit_logistic(data.loc[usable],X.loc[usable],cutoff,best_l[1]),
                goal=GoalModel(best_g[1]['half_life'],best_g[1]['ridge']).fit(data.loc[usable],cutoff),
                state=state,logistic_weight=weight,settings=settings,as_of=as_of,
                latest_result=data.date.max().strftime('%Y-%m-%d'))
    joblib.dump(bundle,models_dir/'model.joblib')
    current=all_rows[all_rows.season==all_rows.season.max()]
    teams=sorted(set(current.home)|set(current.away))
    prediction_date=pd.Timestamp(as_of)+pd.Timedelta(days=1)
    pairings=pd.DataFrame([dict(home=h,away=a,date=prediction_date,season=current.season.iloc[0]) for h in teams for a in teams if h!=a])
    upcoming=all_rows[(all_rows.date>pd.Timestamp(as_of))&all_rows.hg.isna()].sort_values(['date','home']).head(10)
    live=dict(teams=teams,prediction_date=prediction_date.strftime('%Y-%m-%d'),
              matchups=forecast(bundle,pairings),upcoming=forecast(bundle,upcoming))
    if live['upcoming']: pd.DataFrame(live['upcoming']).to_csv(reports/'upcoming_predictions.csv',index=False)
    missing=all_rows[(all_rows.date<=pd.Timestamp(as_of))&all_rows.hg.isna()]
    report=dict(as_of=as_of,source=dict(name='OpenFootball',url='https://github.com/openfootball/football.json',license='CC0-1.0'),
        data=dict(n_matches=len(data),start=data.date.min().strftime('%Y-%m-%d'),last_result=bundle['latest_result'],
                  stale_days=int((pd.Timestamp(as_of)-data.date.max()).days),unreported=len(missing),
                  season_counts=[dict(season=s,matches=int(n)) for s,n in data.groupby('season').size().items()]),
        evaluation=evaluation,live=live,limitations=[
            'Current-season results in the source are incomplete. Forecasts use the displayed data cutoff; refresh the archive before treating them as current.',
            'The selected model never ranked a draw first in the held-out season (0% draw recall); its draw probabilities were also somewhat low.',
            'Results-only model: no injuries, starting lineups, transfers, shot-based xG, cup matches or bookmaker prices.',
            'Goal forecasts assume independent Poisson scoring; score probabilities and totals have not been separately backtested.',
            'Promoted or long-absent clubs have limited recent Premier League evidence.',
            'Historical walk-forward simulation uses a current archive; original publication timestamps and historical revisions are unavailable.',
            'No market-odds benchmark or profitability claim. Probabilities express uncertainty, not certain outcomes.'
        ],versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    (reports/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    template=ROOT/'dashboard.template.html'
    if template.exists():
        (ROOT/'dashboard.html').write_text(template.read_text(encoding='utf-8').replace('__REPORT_JSON__',json.dumps(report).replace('</','<\\/')),encoding='utf-8')
    print(json.dumps(dict(data=report['data'],evaluation=evaluation),indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--as-of',default=date.today().isoformat()); args=p.parse_args()
    with threadpool_limits(limits=1): train(date.fromisoformat(args.as_of).isoformat())
