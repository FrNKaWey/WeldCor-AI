import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
P=Path(__file__).parent
CAT=['family','grade','environment','region']; NUM=['temperature','ph','salt','co2','flow','duration','caustic','ks1','heat','speed']; F=CAT+NUM

def load():
 n=pd.read_csv(P/'nist_numeric_corrosion.csv'); w=pd.read_csv(P/'weld_review_v2.csv'); e=pd.read_csv(P/'electrochemical_checked_v2.csv'); k=pd.read_csv(P/'weld_corrosion_data.csv'); c=pd.read_csv(P/'corrosion_data.csv')
 a=pd.DataFrame(dict(family=n['Material Group'].str.strip().str.lower(),grade=n.Material.str.strip(),environment=n.Environment.str.strip(),region='General',temperature=n.temperature_numeric_C,ph=pd.to_numeric(n['Condition/Comment'].str.extract(r'(?i)\bpH\s*[:=]?\s*(\d+(?:\.\d+)?)')[0],errors='coerce'),rate=n.corrosion_rate_mm_y,group='NIST '+n['Reference #'].astype(str)))
 a['duration']=pd.to_numeric(n.Duration.str.extract(r'^\s*(\d+(?:\.\d+)?)\s*yr\s*$')[0],errors='coerce')*8766
 w=w[w.training_candidate.astype(str).str.lower()=='true']; b=pd.DataFrame(dict(family='carbon and alloy steels',grade=w.material,environment='CO2 brine',region=w.region,temperature=w.temperature_C,ph=w.pH,salt=w.NaCl_wt_percent,co2=w.CO2_partial_pressure_bar,flow=w.flow_velocity_m_s,duration=w.exposure_days*24,rate=w.intrinsic_corrosion_rate_mm_y,group=w.study_id))
 k=k[k.Quality_Flag=='Reported']; d=pd.DataFrame(dict(family='carbon and alloy steels',grade='Carbon steel weldment (Kan)',environment='CO2 brine',region=k.Weld_Region,temperature=k.Temperature_C,salt=k.NaCl_pct,co2=k.CO2_bar,duration=k.Immersion_h,caustic=k.Caustic_ppm,ks1=k.KS1_ppm,rate=k.Corrosion_Rate_mm_y,group='Kan 2012'))
 h=pd.DataFrame(dict(family='stainless steels',grade=e.material,environment=e.environment,region=e.region,temperature=e.temperature_C,heat=e.heat_input_kJ_mm,speed=e.welding_speed_m_min,rate=e.reported_CR_mm_y,group=e.study))
 j=pd.DataFrame(dict(family='carbon and alloy steels',grade='Carbon steel (gas gathering study)',environment='CO2 brine',region='General',temperature=c.Temperature_C,ph=c.pH,co2=c.CO2_Partial_Pressure_MPa*10,flow=c.Flow_Velocity_m_s,rate=c.Uniform_Corrosion_mm_y,group='Gas gathering 2026'))
 out=pd.concat([a,b,d,h,j],ignore_index=True).dropna(subset=CAT+['rate','group']); out=out[np.isfinite(out.rate)&(out.rate>=0)].copy(); out['synthetic']=False; return out

def augment(d):
 rng=np.random.default_rng(42); pairs=[]
 for _,g in d.groupby(CAT+['group']):
  for _,s in g.groupby(g[NUM].notna().astype(int).astype(str).agg(''.join,axis=1)):
   if len(s)>1 and s[NUM].nunique().max()>1: pairs.append(s)
 rows=[]
 if pairs:
  for _ in range(round(len(d)*.1)):
   s=pairs[rng.integers(len(pairs))]; x,y=s.iloc[rng.choice(len(s),2,replace=False)].to_dict('records'); t=rng.uniform(.15,.85); x.update({f:(1-t)*x[f]+t*y[f] for f in NUM}); x['rate']=np.expm1((1-t)*np.log1p(x['rate'])+t*np.log1p(y['rate'])); x['synthetic']=True; rows.append(x)
 return pd.concat([d,pd.DataFrame(rows)],ignore_index=True)

def fit(d,aug=False):
 z=augment(d) if aug else d
 prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),CAT),('num','passthrough',NUM)])
 m=make_pipeline(prep,ExtraTreesRegressor(n_estimators=100,min_samples_leaf=1,random_state=42,n_jobs=-1)); m.fit(z[F].fillna(-999),np.log1p(z.rate)); return m

def predict(m,q): return np.expm1(m.predict(q[F].fillna(-999))).clip(0)

def validate(d):
 results=[]
 for tr,te in GroupKFold(3).split(d,groups=d.group):
  a,b=d.iloc[tr],d.iloc[te]
  for aug in [False,True]:
   p=predict(fit(a,aug),b); results.append(dict(augmentation=aug,MAE=mean_absolute_error(b.rate,p),log_MAE=mean_absolute_error(np.log1p(b.rate),np.log1p(p)),weld_MAE=mean_absolute_error(b.loc[b.region.isin(['BM','HAZ','WM']),'rate'],p[b.region.isin(['BM','HAZ','WM']).to_numpy()]) if b.region.isin(['BM','HAZ','WM']).any() else np.nan))
 return pd.DataFrame(results).groupby('augmentation').mean()
