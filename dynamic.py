import numpy as np
import pandas as pd
from engine import fit, predict, REG, features, NUM
from upgrade import dataset, validation
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error
# Figure 8-10, printed p186, outer ring, uninhibited: red bars (self corrosion), approximate digitization.
FLOW=np.array([[0,1.06,1.06,1.09],[2,1.17,1.21,1.30],[5,1.39,1.47,1.64],[8,1.65,1.78,1.90],[10,1.92,2.06,2.22]])
NUM.update({'duration':(6,6),'flow':(5,5)})
FIELDS=['temperature','ph','salt','co2','oxygen','inhibitor','duration','flow']
def data():
 d=dataset(); rows=[]
 for v,*rates in FLOW:
  for r,y in zip(REG,rates): rows.append(dict(family='carbon and alloy steels',grade='API X65 (jet impingement)',environment='CO2 synthetic seawater',region=r,rate=y,flow=v,temperature=25,ph=4,co2=1,group='Nofrizal 2019 Fig 8-10 p186',source='Nofrizal 2019 Fig 8-10 p186; approximate red bars; Table 8-1 at 10 m/s'))
 d=pd.concat([d,pd.DataFrame(rows)],ignore_index=True)
 d.loc[d.group.str.startswith('Chandra'),'environment']='Phosphoric acid (Al-added)'
 return d

def controls(local):
 # Require observed variation within a study, not merely across unrelated studies.
 out={}
 for k in FIELDS:
  if k not in local: continue
  z=local[k].dropna(); varying=any(g[k].nunique()>1 for _,g in local.groupby('group'))
  if len(z) and varying: out[k]=(float(z.min()),float(z.max()))
 # pH and CO2 are confounded in Abdurrahim; do not expose independently.
 if local.group.str.startswith('Abdurrahim').all(): out.pop('ph',None)
 return out

def bounds(k,lo,hi):
 limits={'temperature':(-5,100),'ph':(0,14),'salt':(0,26),'duration':(.01,1e6),'flow':(0,10),'inhibitor':(0,160)}
 if k not in limits:return lo,hi
 a,b=limits[k]; pad=.10*(hi-lo); return max(a,lo-pad),min(b,hi+pad)

def query(local,values):
 q={k:local.iloc[0][k] for k in ['family','grade','environment']}
 for k in FIELDS:
  z=local[k].dropna() if k in local else pd.Series(dtype=float)
  if k in values:q[k]=values[k]
  elif len(z) and z.nunique()==1:q[k]=float(z.iloc[0])
  else:q[k]=np.nan
 if local.group.str.startswith('Abdurrahim').all() and 'co2' in values:
  z=local.loc[local.co2==values['co2'],'ph'].dropna(); q['ph']=float(z.median()) if len(z) else np.nan
 return q

def estimate(d,m,local,values):
 q=query(local,values); return predict(m,q)
