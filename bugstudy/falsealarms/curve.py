"""False alarms against the number of mining tests, run in the work dir."""
import sys
from filt import *
d=Data('.','ref_rva23','rva23',most=326);rng=np.random.default_rng(3);print('mining tests -> unseen tests with a false alarm, rules (no filter, mean of 6 draws)')
for m in(20,40,80,160,300):
  a=[]
  for _ in range(6): o=rng.permutation(d.T);g=~d.F[o[:m]].any(0)&(d.E[o[:m]].sum(0)>=1);a.append((d.F[np.ix_(o[m:],np.flatnonzero(g))].any(1).mean(),g.sum()))
  print(m,np.round(np.mean(a,0),2))
