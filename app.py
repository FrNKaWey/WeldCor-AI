import streamlit as st
import numpy as np
import pandas as pd
from dynamic import data,controls,bounds,estimate,FIELDS
from engine import fit,REG
from upgrade import validation,pressure_model,iso
st.set_page_config(page_title='WeldCor AI | KFUPM',page_icon='⚙️',layout='wide')
st.markdown('''<style>.block-container{max-width:1250px;padding-top:2.2rem} [data-testid="stMetric"]{background:#152235;border:1px solid #29445a;border-radius:14px;padding:18px} [data-testid="stSidebar"]{border-right:1px solid #29445a} h1{letter-spacing:-1.5px} .stButton button{font-weight:700;border-radius:9px}</style>''',unsafe_allow_html=True)
@st.cache_resource
def setup():
 d=data();return d,fit(d),validation(d),pressure_model()
d,m,v,pm=setup()
st.sidebar.title('⚙️ WeldCor AI')
st.sidebar.caption('Corrosion Intelligence Platform')
page=st.sidebar.radio('Navigation',['Corrosion Predictor','Model Performance','AI Prediction Methodology','Electrochemical Calculator · ASTM G102','References'])
st.sidebar.divider()
st.sidebar.markdown('**KFUPM**')
st.sidebar.caption('ME 472 – Corrosion Engineering')
st.sidebar.caption('By Naif Almethen and Abdullah Alsaeed')
if page=='References':
 st.title('References & data provenance');st.dataframe(d[['source','grade','environment','region','rate']],hide_index=True,use_container_width=True)
 st.markdown('**Source locations:** Huang Tables 2–3 (2014 duplicate series; not added twice); Abdurrahim Tables 16–17 pp.73–74; Kan Table 4.1; Chen Tables 1–2; McIntyre Figure 9 p.10; Elsayed Table 4 p.165; Guzman Table 7 p.14; Li Table 2 p.7; Chandra Table 7 p.20; Nofrizal Figure 8-10 p.186 and Table 8-1 p.184; ISO 9223:2012 Eq.1,4 printed p.5; Bai 2018 Fig.4 and Eq.1; Lopez-Baltazar 2025 Figs.3,6.')
 st.caption('Original V10 regional audit retained. Graph-derived values are approximate; electrochemical equivalent rates and depth-derived rates differ in measurement basis. No synthetic records added.')
 st.stop()
if page=='Model Performance':
 st.title('Model Performance')
 st.dataframe(v,hide_index=True,use_container_width=True);st.caption('Leave-one-study-out; MAE in mm/year. No independent external validation.')
 st.stop()
if page=='AI Prediction Methodology':
 st.title('AI Prediction Methodology')
 st.caption('Experimental evidence, machine learning and corrosion engineering')
 st.markdown('### 01 · Prediction workflow')
 st.graphviz_chart('digraph { rankdir=TB; node [shape=box]; "Published experimental data" -> "Unit conversion and feature encoding" -> "Log-rate ridge regression" -> "BM / HAZ / WM (or NZ) predictions"; }')
 st.write('The regional model learns from '+str(len(d))+' positive corrosion-rate records. Material family, grade, environment and weld region are encoded as categorical features. Reported operating conditions are scaled; missing numerical values are omitted with known-value indicators. Family and region interactions allow different learned responses. The model pools studies rather than retrieving a matching table row.')
 st.markdown('### 02 · How the AI predicts')
 st.write('Ridge regression learns from published corrosion-rate measurements and predicts a rate for each weld region under the selected conditions. The following course equations explain corrosion measurements; they are not directly evaluated by the regional regression.')
 st.markdown('### 03 · Faraday’s law')
 st.latex(r'm=Iat/(zF),\qquad r=ia/(zF)')
 st.write('I: current; a: atomic weight; t: time; z: number of equivalents exchanged; F: Faraday constant; i: current density; r: mass loss per unit area per unit time.')
 st.caption('ME 472 — Kinetics 1 and Kinetics 2: Faraday’s Law.')
 st.markdown('### 04 · Linear polarization resistance')
 st.latex(r'R_p=\Delta E/\Delta i')
 st.write('The Stern–Geary approximation relates polarization resistance to corrosion current density under activation-controlled polarization.')
 st.caption('ME 472 — Kinetics 2: DC polarization methods.')
 st.markdown('### 05 · Tafel equations and corrosion potential')
 st.latex(r'\eta_a=\beta_a\log(i_a/i_0),\qquad \eta_c=\beta_c\log(i_c/i_0)')
 st.write('Tafel extrapolation to the corrosion potential is used to determine corrosion current. The slope of the potential-current density curve near E_corr gives Rp.')
 st.caption('ME 472 — Kinetics 1: Tafel equations; Kinetics 2: Tafel extrapolation and linear polarization.')
 st.caption('Atmospheric and CO₂ reference predictions are separate research-based calculations; see References.')
 st.stop()
if page=='Electrochemical Calculator · ASTM G102':
 st.title('Electrochemical Calculator · ASTM G102')
 st.latex(r'CR=0.00327 i_{corr} EW/\rho');a,b,c=st.columns(3);i=a.number_input('i_corr (µA/cm²)',min_value=0.,value=10.);ew=b.number_input('Equivalent weight (g/equiv)',min_value=.001,value=27.92);rho=c.number_input('Density (g/cm³)',min_value=.001,value=7.85);st.number_input('Measured E_corr (V)',value=-.5);st.metric('Equivalent corrosion rate',f'{.00327*i*ew/rho:.4f} mm/year');st.caption('E_corr is contextual, not a direct Faraday conversion input.')
 st.divider()
 st.subheader('Stern–Geary calculator')
 st.latex(r'i_{corr}=\frac{\beta_a\beta_c}{2.303R_p(\beta_a+\beta_c)}')
 x,y,z=st.columns(3)
 ba=x.number_input('Anodic Tafel slope (mV/decade)',min_value=0.001,value=120.0)
 bc=y.number_input('Cathodic Tafel slope magnitude (mV/decade)',min_value=0.001,value=120.0)
 rp=z.number_input('Polarization resistance (Ω·cm²)',min_value=0.001,value=1000.0)
 B=(ba*bc)/(2.303*(ba+bc))/1000
 ic=B/rp*1e6
 x,y,z=st.columns(3)
 x.metric('Stern–Geary constant',f'{B*1000:.3f} mV')
 y.metric('Calculated i_corr',f'{ic:.4f} µA/cm²')
 z.metric('Equivalent corrosion rate',f'{.00327*ic*ew/rho:.4f} mm/year')
 st.caption('Uses the equivalent weight and density above. Separate engineering calculation; does not change AI predictions.')
 st.stop()
st.title('WeldCor AI');st.caption('Corrosion Intelligence Platform')
st.markdown('### 01  ·  Material & operating conditions')
a,b=st.columns(2,gap='large')
labels={'temperature':'Temperature (°C)','ph':'pH','salt':'NaCl concentration (wt%)','duration':'Exposure time (h)','flow':'Jet flow velocity (m/s)','inhibitor':'Inhibitor (mg/L)'}
with a:
 family=st.selectbox('Material',sorted(d.family.unique()),format_func=str.title)
 grade=st.selectbox('Material grade',sorted(d[d.family==family].grade.unique()))
 gd=d[d.grade==grade]; envs=sorted(gd.environment.unique()); envs+=['Outdoor atmosphere','Marine atmosphere'] if family!='stainless steels' else []
 env=st.selectbox('Chemical environment',envs); air='atmosphere' in env
 local=gd[gd.environment==env]; vals={}
 if not air:
  active=controls(local)
  vals['co2']=int(st.radio('Added CO₂?',['No','Yes'],horizontal=True,key=f'{grade}:{env}:co2')=='Yes')
  if 'oxygen' in active: vals['oxygen']=int(st.radio('Oxygen condition',['Deaerated','Aerated'],horizontal=True)=='Aerated')
with b:
 if air:
  t=st.slider('Annual average temperature (°C)',-10.,40.,25.); rh=st.slider('Annual average relative humidity (%)',30.,95.,70.); sd=st.slider('Chloride deposition (mg/m²/day)',0.,600.,100.); pdp=st.slider('SO₂ deposition (mg/m²/day)',0.,100.,5.)
 else:
  core={'temperature':(0.,100.,25.),'ph':(0.,14.,7.),'salt':(0.,10.,3.5)}
  for k,(low,high,default) in core.items():
   z=local[k].dropna()
   if k in active:
    lo,hi=active[k]; low,high=bounds(k,lo,hi)
   elif len(z):
    pad={'temperature':15.,'ph':2.,'salt':2.}[k]
    low=max(low,float(z.min())-pad); high=min(high,float(z.max())+pad)
    if high<=low: low,high=core[k][:2]
   default=float(z.median()) if len(z) else default
   vals[k]=st.slider(labels[k],float(low),float(high),float(np.clip(default,low,high)),key=f'{grade}:{env}:{k}')
  for k in active:
   if k in ['co2','oxygen',*core]:continue
   lo,hi=active[k]; low,high=bounds(k,lo,hi)
   if st.checkbox('Specify '+labels[k],value=True,key=f'{grade}:{env}:{k}:enabled'):
    vals[k]=st.slider(labels[k],float(low),float(high),float((lo+hi)/2),key=f'{grade}:{env}:{k}')
  if vals['co2']:
   pressure=st.slider('CO₂ partial pressure (MPa)',0.01,15.,1.,key=f'{grade}:{env}:pressure')
   st.metric('J55 reference corrosion rate',f'{np.exp(pm.predict([[np.log1p(pressure)]])[0]):.4f} mm/year')
   st.caption('Pressure reference only: J55 oil/brine at 65°C, total pressure 15 MPa. Does not change BM/HAZ/WM predictions for the selected material.')
  unsupported=[labels.get(k,'Added CO₂') for k in ['temperature','ph','salt','co2'] if k not in active]
  if unsupported:st.caption('Exploratory pooled-model inputs; local independent effects not established: '+', '.join(unsupported))
st.divider();st.markdown('### 02  ·  Prediction')
if st.button('Predict corrosion',type='primary',use_container_width=True):
 if air:
  st.metric('First-year general corrosion · ISO 9223',f'{iso(family,t,rh,pdp,sd):.5f} mm/year');st.caption('Standard-metal estimate; not grade-specific. Regional atmospheric rates are not established.')
 else:
  from dynamic import query
  from engine import predict
  q=query(local,vals); q.update(vals); p=predict(m,q); names=['Base metal (BM)','Heat-affected zone (HAZ)','Weld center (NZ)' if grade in ['AA6061','AA5086'] or 'side' in grade else 'Weld metal (WM)']
  for c,n,x in zip(st.columns(3),names,p):c.metric(n,f'{x:.4f} mm/year')
  st.bar_chart(pd.DataFrame({'Corrosion rate (mm/year)':p},index=names));st.write('Highest predicted rate: **'+names[int(np.argmax(p))]+'**')
  outside=any(k in vals and not lo<=vals[k]<=hi for k,(lo,hi) in active.items()); missing=set(REG)-set(local.region)
  if outside:st.warning('Limited extrapolation beyond observed input range; not independently validated.')
  if missing:st.warning('Pooled estimate for unmeasured local regions: '+', '.join(sorted(missing)))
  st.caption('Pooled log-rate ridge regression • exploratory • '+str(len(local))+' local records. Core inputs use pooled learned effects; local coverage varies.')
