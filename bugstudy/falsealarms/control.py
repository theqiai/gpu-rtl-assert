import csv,sys,numpy as np
rng=np.random.default_rng(20261220)
for f in sys.argv[1:]:
  R=list(csv.DictReader(open(f)))
  for g in('CVA6','BlackParrot'):
    q=[r for r in R if (r['config'][:2]=='bp')==(g!='CVA6')]
    if not q: continue
    A={r['commit']:r for r in q if r['filter']=='all'}
    for s in('1.0','0.3','0.18'):
      x=[r for r in q if r['share']==s];c=[r for r in x if int(r['real_in_time'])]
      d=[sum(rng.hypergeometric(int(A[r['commit']]['real_in_time']),int(A[r['commit']]['rules'])-int(A[r['commit']]['real_in_time']),int(r['rules']))>0 for r in x) for _ in range(100)]
      print(f,g,s,len(x),'bugs caught',len(c),'| random same size',np.median(d),min(d),max(d),'| real>=half',sum(2*int(r['real'])>=int(r['alarms']) for r in c),'| bugs with false',sum(int(r['false'])>0 for r in x),'median false',np.median([int(r['false']) for r in x]),'median alarms',np.median([int(r['alarms']) for r in x]))
