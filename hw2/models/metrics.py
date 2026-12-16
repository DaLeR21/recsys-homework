"""Метрики без удаления потерянных при кандидатогенерации целей."""
import numpy as np
import pandas as pd
from .ranking import anchors,candidates,FINAL


def scores(ranked,targets,k=10):
    if not targets:raise ValueError('Пустой набор целей')
    hits=np.array([i in targets for i in ranked[:k]],dtype=float)
    dcg=(hits/np.log2(np.arange(len(hits))+2)).sum()
    idcg=(1/np.log2(np.arange(min(len(targets),k))+2)).sum()
    return float(dcg/idcg),float(hits.sum()/len(targets))


def cohort(users,catalog,part):
    eligible={}; stats=dict(users=len(users),users_no_anchor=0,users_no_target=0,raw_positive=0,excluded_no_anchor=0,excluded_seen=0,excluded_catalog=0,eligible_targets=0)
    for u,d in users.items():
        t={i for i,r in d[part].items() if r==1};stats['raw_positive']+=len(t)
        if not anchors(u,d,catalog):
            stats['users_no_anchor']+=1;stats['excluded_no_anchor']+=len(t);continue
        known=set(d['history'])
        if part in ('validation','test'):known.update(d['attraction'])
        if part=='test':known.update(d['validation'])
        stats['excluded_seen']+=len(t&known);t-=known
        stats['excluded_catalog']+=len(t-catalog);t &= catalog
        if not t:stats['users_no_target']+=1;continue
        stats['eligible_targets']+=len(t);eligible[u]=t
    stats['eligible_users']=len(eligible)
    assert stats['raw_positive']==stats['excluded_no_anchor']+stats['excluded_seen']+stats['excluded_catalog']+stats['eligible_targets']
    if not eligible:raise ValueError(f'Нет допустимых целей: {stats}')
    return eligible,stats


def candidate_recall(users,catalog,cohort_,lists_before,lists_after,M=100,part='validation'):
    rows=[]
    for name,lists in [('до',lists_before),('после',lists_after)]:
        recalls=[];lengths=[]
        for u,t in cohort_.items():
            c=candidates(u,users[u],lists,catalog,part,M)
            recalls.append(len(t & {r['item'] for r in c})/len(t));lengths.append(len(c))
        rows.append({'фильтр':name,f'Recall@{M}':np.mean(recalls),'среднее число кандидатов':np.mean(lengths),'средняя длина i2i (весь каталог)':sum(len(v) for v in lists.values())/len(catalog)})
    return pd.DataFrame(rows)


def pair_ndcg(examples):
    res=[];excluded=0
    if examples.empty:raise ValueError('Нет оценённых пар для сравнения')
    for _,g in examples.groupby(['user','anchor']):
        targets=set(g.loc[g.label==1,'item'])
        if not targets:excluded+=1;continue
        res.append([scores(g.sort_values([col,'item'],ascending=[False,True]).item.tolist(),targets)[0] for col in ('relevance','attractiveness')])
    if not res:raise ValueError('Нет положительных оценок в группах')
    return pd.DataFrame({'сортировка':['relevance','attractiveness'],'NDCG@10':np.mean(res,axis=0),'групп':len(res),'без положительных целей исключено':excluded})


def evaluate(users,catalog,cohort_,lists,lists_before,pop,final,part='test',M=100):
    rows=[]
    popularity=sorted(catalog,key=lambda i:(-pop[i],i))
    for u,t in cohort_.items():
        d=users[u];seen=set(d['history'])|set(d['attraction'])
        if part=='test':seen |= set(d['validation'])
        c=candidates(u,d,lists,catalog,part,M)
        raw=candidates(u,d,lists_before,catalog,part,M)
        methods={'Популярность':[i for i in popularity if i not in seen][:10],
                 'i2i без фильтра (relevance)':[r['item'] for r in sorted(raw,key=lambda x:(-x['relevance'],x['item']))][:10],
                 'i2i relevance':[r['item'] for r in sorted(c,key=lambda x:(-x['relevance'],x['item']))][:10],
                 'i2i attractiveness':[r['item'] for r in sorted(c,key=lambda x:(-x['attractiveness'],x['item']))][:10]}
        if c:
            frame=pd.DataFrame(c);frame['score']=final.predict_proba(frame[FINAL])[:,1]
            methods['Финальный бустинг']=frame.sort_values(['score','item'],ascending=[False,True]).item.head(10).tolist()
        else:methods['Финальный бустинг']=[]
        for name,rank in methods.items():
            n,r=scores(rank,t);rows.append((u,name,n,r,len(rank)))
    result=pd.DataFrame(rows,columns=['user','method','NDCG@10','Recall@10','length'])
    return result.groupby('method',sort=False).agg({'NDCG@10':'mean','Recall@10':'mean','length':'mean','user':'count'}).rename(columns={'user':'users'}).reset_index()
