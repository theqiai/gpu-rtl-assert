"""Cross-validated false alarms on the fixed build, run in the work dir. cvrun.py <config> <-|wide dir> <target,...> <filter> ..."""
import sys
from filt import *
k,sub=sys.argv[1:3];sh=tuple(map(float,sys.argv[3].split(',')));d=Data('.',f'ref_{k}',k) if sub=='-' else Wide('.',f'ref_{k}',k,sub)
for n in sys.argv[4:]: print(k,sub,n,{a:(b[0],b[1],f'{b[0]/b[1]:.0%}',b[2]) for a,b in cv(d,n,sh).items()},flush=True)
