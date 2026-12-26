import pickle,re,numpy as np
from ev import *
from data2 import TF,TG,TC,NF,NC
def ask(q,n=60):
    ids=bpe.encode(f"User: {q}\nAI: ");out=[]
    for _ in range(n):
        t=int(logits(np.array([(ids+out)[-128:]]))[0,-1].argmax())
        if t==0 or len(ids)+len(out)>=127: break
        out.append(t)
        if bpe.decode(out).endswith('\n') and not bpe.decode(out).startswith('def '): break
    return bpe.decode(out).strip()
def code(T):
    c=0
    for q,n,o in T:
        try:
            ns={};exec(ask(q),{},ns);c+=all(ns[n](*x)==eval(o[2],{},dict(zip(o[1].split(', '),x))) for x in o[3])
        except Exception: pass
    return f"{c}/{len(T)}"
def fc(T): return f"{sum(ask(q)==a for q,a in T)}/{len(T)}"
def run(): return dict(old_facts=fc(TF),new_facts=fc(NF),grammar=fc(TG),old_code=code(TC),new_code=code(NC))
