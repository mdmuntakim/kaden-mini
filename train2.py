import sys,time,math,os,pickle,numpy as np
from ev import *
from data2 import data,old
def enc(q,a):
    p=bpe.encode(f"User: {q}\nAI: ");return (p+bpe.encode(a.strip()+"\n")+[0])[:129],len(p)
G={d:[enc(q,a) for q,a,x in data if x==d] for d in ('english','english_grammar','code')}
O=[enc(q,a) for q,a,x in old]
R=np.random.default_rng(int(time.time()))
from data2 import CP,OPS,NM,NNAMES,TC
from data2 import N3
BAN=set(NNAMES)|{n for _,n,_ in TC}|set(N3)
WD=sorted({w for w in NM+"get set max min make find calc run sum add join pack scan load save read write test check build sort count merge flip pick drop keep work item data value list num text word total result score age price size name key node tree map zip fetch derive eval trans form inspect hand hand_le evaluate_it".split()})
def rcode():
    while True:
        u=R.random()
        n=str(R.choice(WD)) if u<0.3 else str(R.choice(WD))+'_'+str(R.choice(WD)) if u<0.6 else ''.join(str(R.choice(list('bcdfghklmnprstvw')))+str(R.choice(list('aeiou')))+(str(R.choice(list('nrlst'))) if R.random()<.4 else '') for _ in range(int(R.integers(1,4))))
        if n not in BAN: break
    o=OPS[R.integers(len(OPS))]
    q=CP[R.integers(len(CP))].format(n=n,a=o[1],d=o[0])
    return enc(q,f"def {n}({o[1]}):\n    return {o[2]}")
import json
from data2 import VP,BAD,ren
TR=[enc(r['prompt'],r['answer']) for r in map(json.loads,open('data/hwad_10m_train_pairs.jsonl')) if r['prompt'].strip().lower() not in VP and not BAD.search(r['answer'])]
TR=[enc(ren(r['prompt']),ren(r['answer'])) for r in map(json.loads,open('data/hwad_10m_train_pairs.jsonl')) if r['prompt'].strip().lower() not in VP and not BAD.search(r['answer'])]
from data2 import data as D2
ID=[enc(q,a) for q,a,x in D2 if 'Kaden' in a]
from data4 import P,TRAIN_T,HELD
def rprog():
    k,d,a,b,_=P[R.integers(len(P))]
    u=R.random()
    n=k if u<0.4 else str(R.choice(WD)) if u<0.6 else str(R.choice(WD))+'_'+str(R.choice(WD))
    if n.startswith('zed'): n=k
    if R.random()<0.15: q=str(R.choice(["Write a function {n}({a}).","Write a Python function {n}({a})."])).format(n=k,a=a);n=k
    else: q=str(R.choice(TRAIN_T)).format(n=n,a=a,d=d)
    return enc(q,f"def {n}({a}):\n{b}")
import code4
def mcode():
    n,a,d,b,_=code4.T[R.integers(len(code4.T))]
    al=code4.ALIAS[n]
    if R.random()<0.35: n=str(R.choice(WD))+'_'+str(R.choice(WD))
    q=code4.ASK[R.integers(len(code4.ASK))].format(n=n,a=a,d=d,al=al)
    if '{' in q: q=q
    name=n if n+'(' in q else code4.ALIAS and [t[0] for t in code4.T if t[3]==b][0]
    return enc(q,code4.code(name,a,b))
def batch(n=16):
    S=[]
    for _ in range(n):
        u=R.random()
        if u>=0.72: S.append(mcode());continue
        if u<0.04: S.append(ID[R.integers(len(ID))]);continue
        if u<0.1: S.append(TR[R.integers(len(TR))]);continue
        if u>=0.45: S.append(rprog() if u>=0.58 else rcode());continue
        L=O if u<0.2 else G['english'] if u<0.4 else G['english_grammar']
        S.append(L[R.integers(len(L))])
    T=max(len(s[0]) for s in S)-1
    x=np.zeros((n,T),np.int64);y=x.copy();mk=np.zeros((n,T),np.float32)
    for i,(f,pl) in enumerate(S):
        l=len(f)-1;x[i,:l]=f[:-1];y[i,:l]=f[1:];mk[i,:l]=0.05;mk[i,max(pl-1,0):l]=1
    return x,y,mk
TOTAL=int(os.environ.get('TOTAL',100000))
BATCH=int(os.environ.get('BATCH',16))
if os.path.exists('ck2.pkl'): step,m.params,M,S2=pickle.load(open('ck2.pkl','rb'))
else:
    step=0
    M={k:np.zeros_like(v) for k,v in m.params.items()};S2={k:np.zeros_like(v) for k,v in m.params.items()}
t0=time.time();tot=0;c=0
print(f'[train2] starting at optimizer step {step}/{TOTAL} (batch {BATCH}, budget {os.environ.get("MAX_SECONDS",240)}s)',flush=True)
last_progress=t0
while step<TOTAL and time.time()-t0<float(os.environ.get('MAX_SECONDS',240)):
    step+=1
    lr=7e-4*min(1,step/200)*(0.1+0.9*0.5*(1+math.cos(math.pi*step/TOTAL)))
    x,y,mk=batch(BATCH)
    l,_,g=m.forward_backward(x,y,loss_mask=mk);tot+=l;c+=1
    n=math.sqrt(sum(float((v*v).sum()) for v in g.values()));cl=min(1,1/(n+1e-9))
    for k,p in m.params.items():
        gr=g[k]*cl
        M[k]*=.9;M[k]+=.1*gr;S2[k]*=.98;S2[k]+=.02*gr*gr
        if p.ndim>=2:p*=1-lr*0.02
        p-=lr*(M[k]/(1-.9**step))/(np.sqrt(S2[k]/(1-.98**step))+1e-8)
    now=time.time()
    if now-last_progress>=10:
        print(f'[train2] step {step}/{TOTAL} ({100.0*step/TOTAL:.1f}%) | loss {tot/c:.4f} | {c/(now-t0+1e-9):.2f} steps/s',flush=True)
        last_progress=now
pickle.dump((step,m.params,M,S2),open('ck2.pkl','wb'))
print('step',step,'loss',round(tot/c if c else 0,3),flush=True)
print(f'[train2] saved checkpoint at step {step}/{TOTAL} | {c} steps this run | {time.time()-t0:.1f}s',flush=True)
