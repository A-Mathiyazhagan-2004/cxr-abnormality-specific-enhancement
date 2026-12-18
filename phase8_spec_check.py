"""Exploratory, decided after seeing 8B: does the ablation control alone show the same advantage over the other pipelines?"""
import sys,io,contextlib
sys.argv=['x','round1']
src=open('phase8_analyze.py').read().split('# 8A\n')[0]; exec(src)
o=[]
for n,ds in NOISE.items():
    for k,l in PAIRS:
        for m in MODELS:
            oth=avg([mean_comp(ds,m,c,l) for c in V3 if l not in TGT[c]]); a=test(mean_comp(ds,m,k,l),oth); b=test(mean_comp(ds,m,CTRL[k],l),oth); c=test(mean_comp(ds,m,k,l),mean_comp(ds,m,CTRL[k],l))
            o.append(dict(noise=n,pipe=k,label=l,ctrl=CTRL[k],model=m[:5],pipe_vs_others=100*a[0],ctrl_vs_others=100*b[0],pipe_vs_ctrl=100*c[0],p=c[1]))
t=pd.DataFrame(o); t.to_csv(os.path.join(A,'B_exploratory_control.csv'),index=False); print(t.round(3).to_string()); print(t.groupby(['noise','pipe'])[['pipe_vs_others','ctrl_vs_others','pipe_vs_ctrl']].mean().round(1))
print('positives',{l:int(Y[:,J[l]].sum()) for l in C.LABELS})
