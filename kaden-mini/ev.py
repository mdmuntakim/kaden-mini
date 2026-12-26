import sys,json,numpy as np
import os
from pathlib import Path
from benchmarks.tiny_benchmark_numpy import TinyTransformerNP
from scripts.tbin_io import read_tbin
from scripts.train_hwad_10m_grammar import _encode_pairs
from tokenizer.numpy_bpe import PureBPE
md,w=read_tbin(os.environ.get('KADEN_BASE') or 'kaden-mini-1.3-10m-q4.tbin',True)
bpe=PureBPE.from_gguf_merges(md['tokenizer.ggml.merges'])
m=TinyTransformerNP(1536,8,288,6,896,128)
m.params={k:np.asarray(w[k],np.float32).copy() for k in m.params}
def rows(f): return [json.loads(l) for l in open('data/'+f) if l.strip()]
tr,va=rows('hwad_10m_train_pairs.jsonl'),rows('hwad_10m_val_pairs.jsonl')
V=_encode_pairs(va,bpe,128)
def ev(ix):
    s=c=0
    for i in range(0,len(ix),8):
        j=ix[i:i+8];x,y,mm=(a[j,:96] for a in V)
        l=m.forward_backward(x,y,compute_grads=False,loss_mask=mm)[0];s+=l*mm.sum();c+=mm.sum()
    return s/c
def evalall():
    d={}
    for dm in ('english','english_grammar','code'):
        d[dm]=round(float(ev([i for i,r in enumerate(va) if r.get('domain','english')==dm])),3)
    d['all']=round(float(ev(list(range(len(va))))),3);return d
def gen(p,n=40):
    ids=bpe.encode(f"User: {p}\nAI: ");out=[]
    for _ in range(n):
        x=np.array([(ids+out)[-128:]]);h=x
        t=x.shape[1]
        z=logits(x)[0,-1];nx=int(z.argmax())
        if bpe.decode([nx])=='\n':break
        out.append(nx)
    return bpe.decode(out)
def logits(x):
    from benchmarks.tiny_benchmark_numpy import rmsnorm_fwd as R,apply_rope,softmax,silu
    p_=m.params;B,T=x.shape;h=p_['tok_emb'][x];mask=np.triu(np.ones((T,T),bool),1)
    for i in range(8):
        g=lambda n:p_[f'l{i}.{n}']
        hn=R(h,g('an_g'))[0]
        q,k,v=[(hn@g(n)).reshape(B,T,6,48).transpose(0,2,1,3) for n in ('wq','wk','wv')]
        q=apply_rope(R(q,g('qn_g'))[0],m.cos[:T],m.sin[:T]);k=apply_rope(R(k,g('kn_g'))[0],m.cos[:T],m.sin[:T])
        a=softmax(np.where(mask,-1e9,q@k.transpose(0,1,3,2)/48**.5))
        h=h+(a@v).transpose(0,2,1,3).reshape(B,T,288)@g('wo')
        f=R(h,g('fn_g'))[0];h=h+(silu(f@g('wg'))*(f@g('wu')))@g('wd')
    return R(h,p_['fn_g'])[0]@p_['tok_emb'].T
