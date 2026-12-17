"""After the held-out test: where do the rules that catch a bug sit in the evidence ranking? Also checks all-rules counts against bugs.csv."""
import sys
import csv
from filt import *
B=list(csv.DictReader(open('bugs.csv')));N=0xffffffff;w=csv.writer(open('fa/why.csv','w'));w.writerow('commit config real_in_time median_rank_pct best_rank_pct false_median_rank_pct zero_chance_share'.split());bad=0
for b in B:
  c,k=b['commit'],b['config'];d=Data('.',f'{c}_{k}',k,most=0);z=np.load(f'fa/{c}_{k}.npz');bug,fix=z['bug'][:,d.idx],z['fix'][:,d.idx];st=((bug<z['div'][:,None])&(fix==N)).any(0);fa=(fix!=N).any(0)
  if st.sum()!=int(b['real_alarms_before_divergence']) or len(d.idx)!=int(b['rules']) or fa.sum()!=int(b['false_alarms']): bad+=1;print('differs',c,st.sum(),b['real_alarms_before_divergence'],len(d.idx),b['rules'],fa.sum(),b['false_alarms'])
  if not st.any(): continue
  q,who,ev=evidence(d,np.arange(d.T));s=SCORES['chance'](d,q,who,ev);o=np.argsort(np.argsort(-s,kind='stable'))/len(s)*100;r=[c,k,int(st.sum()),round(float(np.median(o[st])),1),round(float(o[st].min()),1),round(float(np.median(o[fa])),1) if fa.any() else '',round(float((ev['tot'][st]<1).mean()),2)];w.writerow(r);print(*r)
print('bugs whose counts differ from the first study:',bad)
