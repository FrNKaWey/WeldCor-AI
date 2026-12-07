import numpy as np
import pandas as pd
from engine import dataset as old_dataset, fit as old_fit, predict as old_predict, REG
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error

def dataset():
 d=old_dataset(); rows=[]
 def add(source,family,grade,env,values,**kw):
  for region,rate in zip(REG,values):
   if rate is not None: rows.append(dict(source=source,group=source,family=family,grade=grade,environment=env,region=region,rate=rate,**kw))
 ss='stainless steels'; al='aluminium alloys'; cs='carbon and alloy steels'
 for v in [[2.823,2.471,2.140],[None,2.948,2.216],[None,.293,5.308]]: add('Elsayed 2024 Table 4 p165',ss,'304 / 308L','Chloride solution',v,salt=3.5)
 for grade,v in [('AA6061-T6',[.037,.014,.018]),('AA6061-T6',[.017,.012,.020]),('AA6061-T4',[.027,.050,.034]),('AA6061-T4',[.038,.048,.041])]: add('Guzman 2022 Table 7 p14',al,grade,'Chloride solution',v,salt=3.5)
 for grade,v in [('E40-A',[1.16,.85,1.23]),('E40-B',[1.64,1.19,1.10])]: add('Li 2023 Table 2 p7 (depth-derived)',cs,grade,'Seawater',v)
 # Acid data are BM and weld specimens only, not HAZ. Published mpy values.
 for grade,v in [('316L',[37.8,None,80.8]),('317L',[8,None,18.2]),('904L',[3.7,None,4.9])]: add('Chandra Table 7 p20 Al-added phosphoric acid',ss,grade,'Phosphoric acid',[x*.0254 if x is not None else None for x in v],temperature=50)
 return pd.concat([d,pd.DataFrame(rows)],ignore_index=True)

def curve(x,y):
 m=make_pipeline(PolynomialFeatures(3,include_bias=False),StandardScaler(),Ridge(alpha=.15)); m.fit(np.asarray(x).reshape(-1,1),np.log(y)); return m
P=np.array([0,.5,1,1.5,2.5,3,5,7,9,11,13,15]); Y=np.array([.0085,.0854,3.3053,6.5953,5.8558,4.6675,3.4778,3.9368,5.2156,5.2429,5.2958,5.277])
# Tree model on log pressure; limited to the source conditions, not universal.
def pressure_model():
 m=GradientBoostingRegressor(n_estimators=80,max_depth=2,learning_rate=.06,random_state=42); m.fit(np.log1p(P).reshape(-1,1),np.log(Y)); return m

def iso(family,t,rh,p,s):
 if family=='carbon and alloy steels': return (1.77*p**.52*np.exp(.020*rh+(.150 if t<=10 else -.054)*(t-10))+.102*s**.62*np.exp(.033*rh+.040*t))/1000
 if family=='aluminium alloys': return (.0042*p**.73*np.exp(.025*rh+(.009 if t<=10 else -.043)*(t-10))+.0018*s**.60*np.exp(.020*rh+.094*t))/1000
 return None

def validation(d):
 out=[]
 groups=d.group.where(~d.group.str.startswith("Chen"),"Chen overlapping series")
 for tr,te in LeaveOneGroupOut().split(d,groups=groups):
  a,b=d.iloc[tr],d.iloc[te]; m=old_fit(a); from engine import features
  pred=np.exp(m.predict([features(r) for r in b.to_dict('records')])); base=np.exp(np.log(a.rate).mean()); out.append(dict(study=groups.iloc[te[0]],n=len(b),MAE=mean_absolute_error(b.rate,pred),baseline_MAE=mean_absolute_error(b.rate,np.full(len(b),base))))
 return pd.DataFrame(out)
