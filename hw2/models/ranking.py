"""Модели релевантности, аттрактивности и финальный ранкер."""
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from .data import stable, SEED

REL=['char','ppr','ppr_norm','log_pop','anchor_pop','length_diff']
ATTR=REL+['lex','semantic','relevance']
FINAL=['relevance','attractiveness','generator','ppr','log_pop','n_anchors','history_length']


def fit_binary(df, cols, y, depth=4):
    if len(df)==0 or df[y].nunique()!=2:
        raise ValueError(f'Для {y} нужны оба класса. Увеличьте max_users/max_items/k.')
    m=HistGradientBoostingClassifier(max_iter=100,max_depth=depth,learning_rate=.08,random_state=SEED,early_stopping=False)
    m.fit(df[cols],df[y].astype(int))
    return m


def relevance_model(pairs):
    pairs=pairs.copy()
    # Разбиение по неупорядоченной паре: (i,j) и (j,i) не расходятся.
    fold=np.array([stable(tuple(sorted((a,b))))%5 for a,b in zip(pairs.anchor,pairs.item)])
    train=fold>=2; dev=fold==1; holdout=fold==0
    score=.5*pairs.lex+.5*pairs.semantic.clip(0,1)
    cutoff=max(.03,float(score[train].quantile(.7)))
    pairs['related']=(score>=cutoff).astype(int)
    model=fit_binary(pairs[train],REL,'related')
    pairs['relevance']=model.predict_proba(pairs[REL])[:,1]
    # На dev выбираем порог по F1. Holdout только для оценки.
    options=[]
    y=pairs.loc[dev,'related'].to_numpy()
    for th in (.2,.3,.4,.5,.6,.7,.8):
        p=pairs.loc[dev,'relevance'].to_numpy()>=th
        f=2*np.sum(p & (y==1))/max(1,np.sum(p)+np.sum(y))
        options.append((f,th))
    threshold=max(options,key=lambda x:(x[0],x[1]))[1]
    pairs['keep']=pairs.relevance>=threshold
    report=[]
    for name,mask in [('до',holdout),('после',holdout & pairs.keep.to_numpy())]:
        d=pairs[mask]; report.append({'фильтр':name,'размечено пар':len(d),'доля связанных (псевдоразметка)':d.related.mean()})
    return pairs,pd.DataFrame(report),threshold,cutoff


def anchors(uid,d,catalog,limit=20):
    # Нет искусственного порядка событий: устойчивый hash-отбор из положительной истории.
    return sorted((i for i,r in d['history'].items() if r==1 and i in catalog),key=lambda i:stable((SEED,uid,i)))[:limit]


def index_lists(pairs,filtered=True):
    df=pairs[pairs.keep] if filtered else pairs
    cols=['item']+list(dict.fromkeys(ATTR+['generator']+(['attractiveness'] if 'attractiveness' in df else [])))
    return {a:g[cols].to_dict('records') for a,g in df.groupby('anchor',sort=False)}


def pair_examples(users, lists, catalog, part, chosen=None):
    rows=[]
    for u,d in users.items():
        if chosen is not None and u not in chosen:continue
        labels={i:r for i,r in d[part].items() if r in (0,1) and i not in d['history'] and (part!='validation' or i not in d['attraction'])}
        for a in anchors(u,d,catalog):
            for row in lists.get(a,[]):
                if row['item'] in labels:
                    rows.append(dict(user=u,anchor=a,**row,label=labels[row['item']]))
    return pd.DataFrame(rows)


def attraction_model(pairs,users,catalog):
    # Разные пользователи для обучения парной модели и финального ранкера.
    A={u for u in users if stable(('attraction',SEED,u))%2==0}
    B=set(users)-A
    examples=pair_examples(users,index_lists(pairs),catalog,'attraction',A)
    model=fit_binary(examples,ATTR,'label')
    pairs=pairs.copy()
    pairs['attractiveness']=model.predict_proba(pairs[ATTR])[:,1]
    return pairs,B,examples


def candidates(uid,d,lists,catalog,part,M=100):
    # Одинаковое правило отбора top-M до/после фильтра. Не используем labels.
    seen=set(d['history'])
    if part in ('validation','test'):seen.update(d['attraction'])
    if part=='test':seen.update(d['validation'])
    acc={}
    history=anchors(uid,d,catalog)
    for a in history:
        for row in lists.get(a,[]):
            i=row['item']
            if i in seen:continue
            if i not in acc:
                acc[i]=dict(item=i,relevance=row['relevance'],attractiveness=row.get('attractiveness',0.),generator=row['generator'],ppr=row['ppr'],log_pop=row['log_pop'],n_anchors=1,history_length=len(history))
            else:
                rec=acc[i]
                for col in ('relevance','attractiveness','generator','ppr','log_pop'):
                    rec[col]=max(rec[col],row.get(col,0.))
                rec['n_anchors']+=1
    return sorted(acc.values(),key=lambda x:(-x['generator'],x['item']))[:M]


def user_examples(users,lists,catalog,part,chosen=None,M=100):
    rows=[]
    for u,d in users.items():
        if chosen is not None and u not in chosen:continue
        labels=d[part]
        for row in candidates(u,d,lists,catalog,part,M):
            i=row['item']
            if i in labels and labels[i] in (0,1):
                rows.append(dict(user=u,**row,label=labels[i]))
    return pd.DataFrame(rows)


def fit_final(users,lists,catalog,B,M=100):
    ex=user_examples(users,lists,catalog,'attraction',B,M)
    return fit_binary(ex,FINAL,'label',depth=4),ex
