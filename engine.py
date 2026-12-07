from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error
from unified import load
P=Path(__file__).parent
REG=['BM','HAZ','WM']
NUM={'temperature':(35,25),'ph':(6,2),'salt':(3.5,3),'co2':(0,1),'oxygen':(0,1),'inhibitor':(0,80),'heat':(0.4,0.4)}
def dataset():
 d=load(); d=d[d.region.isin(REG)&(d.family=='carbon and alloy steels')].copy(); d['co2']=1.; d['environment']='Chloride solution'; d['source']=d.group; d['oxygen']=np.nan; d['inhibitor']=np.nan; d['heat']=np.nan
 # Kan treatment rows excluded: chemical treatments cannot be treated as untreated.
 d=d[(d.group!='Kan 2012')|((d.caustic==0)&(d.ks1==0))]
 rows=[]
 def add(grade, family, source, vals, **kw):
  for region,rate in zip(REG,vals): rows.append(dict(grade=grade,family=family,group=source,source=source,region=region,rate=rate,**kw))
 for j,(a,b) in enumerate(zip([[.12,.28,.24],[.19,.12,.29],[.19,.42,.16],[.26,.21,.30]],[[.58,.55,1],[.56,.65,1.28],[.58,.63,1.16],[.54,.28,.68]]),1):
  for c,v in enumerate([a,b]): add(f'St-{j}','carbon and alloy steels','Abdurrahim 2004 Tables 16-17',v,environment='Chloride solution',ph=6.2 if c else 6.3,salt=3.5,co2=c)
 # Aluminum equivalent penetration rates, pure-Al EW approximation, NZ retained as weld center proxy.
 factor=.00327*(26.9815/3)/2.70
 for grade,source,c,v in [('AA6061','Chen 6061 Tables 1-2',0,[2.44,.76,2.29]),('AA6061','Chen 6061 Tables 1-2',1,[8.57,2.87,5.02]),('AA5086','Chen 5086 Table 1',0,[1.70,.73,1.15]),('AA5086-AA6061 (5086 side)','Chen dissimilar Tables 1-2',0,[1.70,.54,1.21]),('AA5086-AA6061 (5086 side)','Chen dissimilar Tables 1-2',1,[1.27,.53,1.44]),('AA5086-AA6061 (6061 side)','Chen dissimilar Tables 1-2',0,[2.44,1.17,1.21]),('AA5086-AA6061 (6061 side)','Chen dissimilar Tables 1-2',1,[8.57,.56,1.44])]:
  add(grade,'aluminium alloys',source,np.array(v)*factor,environment='Chloride solution',temperature=30,salt=3.15,oxygen=c)
 # Shared BM measurements and shared NZ of dissimilar joint must not be counted twice.
 # Figure 9, page 10: approximate graphical readings, mpy converted to mm/y.
 for dose,v in [(0,[24,20,26]),(5,[61,49,94]),(10,[66,29,54]),(20,[36,21,29]),(40,[28,20,25]),(80,[20,16,22]),(160,[17,9,11])]:
  add('API X65 HE','carbon and alloy steels','McIntyre 2014 Fig 9 (approx)',np.array(v)*.0254,environment='Conditioned seawater',temperature=25,ph=6.6,co2=1,inhibitor=dose)
 z=pd.DataFrame(rows); mask=z.grade.str.contains('side')&(((z.region=='BM')&((z.grade.str.contains('6061 side'))|((z.grade.str.contains('5086 side'))&(z.oxygen==0))))|((z.region=='WM')&z.grade.str.contains('6061 side')))
 z=z[~mask]
 d=pd.concat([d,z],ignore_index=True); d=d[d.rate>0].copy(); return d

def features(row):
 f={}; fam=row['family']; reg=row['region']; grade=row['grade']; f['family='+fam]=1; f['region='+reg]=1; f['familyregion='+fam+reg]=1; f['environment='+row.get('environment','Chloride solution')]=1; f['grade='+grade]=1; f['graderegion='+grade+reg]=1
 for k,(center,scale) in NUM.items():
  v=row.get(k,np.nan)
  if pd.notna(v):
   x=(np.log1p(float(v))-np.log1p(center)) if k=="duration" else (float(v)-center)/scale; f[k]=x; f[k+'known']=1; f[fam+k]=x; f[reg+k]=x
 return f

def fit(d):
 m=make_pipeline(DictVectorizer(),Ridge(alpha=2.0,solver='lsqr')); m.fit([features(r) for r in d.to_dict('records')],np.log(d.rate)); return m

def predict(m,q):
 return np.exp(m.predict([features({**q,'region':r}) for r in REG]))

def validate(d):
 out=[]
 # group aluminum papers together because their BM measurements overlap
 groups=d.group.where(d.family!='aluminium alloys','Chen aluminium series')
 for tr,te in LeaveOneGroupOut().split(d,groups=groups):
  a,b=d.iloc[tr],d.iloc[te]; m=fit(a); p=np.exp(m.predict([features(r) for r in b.to_dict('records')])); base=np.repeat(np.exp(np.log(a.rate).mean()),len(b)); out.append({'Held-out study':groups.iloc[te[0]],'n':len(b),'MAE':mean_absolute_error(b.rate,p),'Baseline MAE':mean_absolute_error(b.rate,base),'Log MAE':mean_absolute_error(np.log(b.rate),np.log(p))})
 return pd.DataFrame(out)
