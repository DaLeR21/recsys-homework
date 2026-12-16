"""Построение списков: контент + приближённый Personalized PageRank по графу."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from .data import stable, SEED


def top_ids(values, k, exclude):
    s = np.asarray(values).ravel().copy()
    s[exclude] = -np.inf
    ids = np.argsort(-s, kind='stable')[:min(k,len(s)-1)]
    return ids[np.isfinite(s[ids]) & (s[ids] > 0)]


def build_pairs(users,catalog,texts,k=40):
    n=len(catalog)
    if n < 3:
        raise ValueError('Слишком маленький каталог')
    ids={i:j for j,i in enumerate(catalog)}
    doc=[texts[i] for i in catalog]
    word=TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=30000,dtype=np.float32,token_pattern=r'(?u)\b\w+\b').fit_transform(doc)
    char=TfidfVectorizer(analyzer='char',ngram_range=(3,4),min_df=1,max_features=40000,dtype=np.float32).fit_transform(doc)
    # LSA: простой текстовый энкодер, обученный только на доступном каталоге.
    dim=min(64,word.shape[1]-1,n-1)
    if dim<2:
        raise ValueError('Недостаточно разнообразных текстов для LSA')
    emb=normalize(TruncatedSVD(n_components=dim,random_state=SEED).fit_transform(word)).astype(np.float32)
    rr,cc=[],[]
    for u,d in enumerate(users.values()):
        for i,r in d['history'].items():
            if i in ids and r==1:
                rr.append(u);cc.append(ids[i])
    X=sparse.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(users),n))
    pop=np.asarray(X.sum(axis=0)).ravel()
    # Случайное блуждание item -> user -> item. P = D_item^-1 X.T D_user^-1 X.
    Xuser=normalize(X,norm='l1',axis=1)
    P=normalize(X.T.tocsr(),norm='l1',axis=1) @ Xuser
    P=P.tocsr(); P.setdiag(0); P.eliminate_zeros()
    # Обрезаем соседей для экономии памяти. Перенормируем строки.
    rows,cols,data=[],[],[]
    for i in range(n):
        a,b=P.indptr[i:i+2]; idx=P.indices[a:b]; val=P.data[a:b]
        keep=np.lexsort((idx,-val))[:80]
        rows.extend([i]*len(keep)); cols.extend(idx[keep]); data.extend(val[keep])
    P=normalize(sparse.csr_matrix((data,(rows,cols)),shape=(n,n),dtype=np.float32),norm='l1',axis=1)
    # Усечённый PPR без нулевого шага: (1-alpha)*(alpha P + alpha^2 P^2).
    alpha=.65
    P2=P@P
    # Два ненулевых шага достаточно для учебного приближения.
    G=((1-alpha)*(alpha*P+alpha**2*P2)).tocsr()
    out=[]
    lengths=np.array([len(t.split()) for t in doc])
    for start in range(0,n,128):
        end=min(start+128,n)
        lex=(word[start:end]@word.T).toarray()
        sem=emb[start:end]@emb.T
        gr=G[start:end].toarray()
        for row,i in enumerate(range(start,end)):
            cand=np.unique(np.concatenate([top_ids(lex[row],k,i),top_ids(sem[row],k,i),top_ids(gr[row],k,i)]))
            if not len(cand):continue
            cs=(char[i]@char[cand].T).toarray().ravel()
            graph=gr[row,cand]
            gnorm=graph/max(float(gr[row].max()),1e-12)
            for j,l,s,c,g,gn in zip(cand,lex[row,cand],sem[row,cand],cs,graph,gnorm):
                out.append((catalog[i],catalog[j],float(l),float(s),float(c),float(g),float(gn),float(np.log1p(pop[j])),float(np.log1p(pop[i])),float(abs(np.log1p(lengths[i])-np.log1p(lengths[j]))),float(max(l,s,gn))))
    cols=['anchor','item','lex','semantic','char','ppr','ppr_norm','log_pop','anchor_pop','length_diff','generator']
    pairs=pd.DataFrame(out,columns=cols)
    if pairs.empty:raise ValueError('Не удалось получить i2i-пары')
    return pairs,dict(zip(catalog,pop))
