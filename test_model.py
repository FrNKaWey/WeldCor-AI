from dynamic import *
d=data();m=fit(d);count=0; cases=0
for _,g in d.groupby(['grade','environment']):
 a=controls(g);q={k:(lo+hi)/2 for k,(lo,hi) in a.items()}; p=estimate(d,m,g,q);assert np.isfinite(p).all() and (p>0).all();cases+=1
 for k,(lo,hi) in a.items():
  x=estimate(d,m,g,{**q,k:lo});y=estimate(d,m,g,{**q,k:hi});assert not np.allclose(x,y),(g.grade.iloc[0],k);count+=1
  for z in bounds(k,lo,hi):
   p=estimate(d,m,g,{**q,k:z});assert np.isfinite(p).all() and (p>0).all()
print(f'{cases} grade/environment combinations; {count} varying controls passed endpoint sensitivity and finite-rate checks.')
