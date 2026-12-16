"""Техническая проверка на искусственных данных. Не метрики Дзена."""
import gzip,csv,tempfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from models.data import load_dataset
from models.i2i import build_pairs
from models.ranking import relevance_model,index_lists,attraction_model,pair_examples,fit_final
from models.metrics import cohort,candidate_recall,pair_ndcg,evaluate,scores


def main():
    rng=np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        with gzip.open(p/'item_meta.gz','wt',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['itemId','title','text']);w.writeheader()
            for i in range(120):
                topic=['спорт футбол хоккей','кулинария рецепт суп','музыка концерт песня','наука космос физика'][i//30]
                w.writerow({'itemId':str(i),'title':f'{topic} статья {i%10}','text':f'{topic} новости обзор {i%7}'})
        with gzip.open(p/'user_ratings.gz','wt',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['userId','trainRatings','testRatings']);w.writeheader()
            for u in range(180):
                items=rng.choice(120,size=65,replace=False)
                ratings={str(i):int(rng.random() < (.75 if i//30==u%4 else .35)) for i in items}
                tr=dict(list(ratings.items())[:50]);te=dict(list(ratings.items())[50:])
                w.writerow({'userId':str(u),'trainRatings':tr,'testRatings':te})
        with threadpool_limits(limits=2):
            users,catalog,texts,counts,ratings=load_dataset(p,max_users=150,max_items=100)
            assert len(users)==150 and len(catalog)==100
            catalog_set=set(catalog)
            pairs,pop=build_pairs(users,catalog,texts,k=15)
            pairs,report,threshold,cutoff=relevance_model(pairs)
            pairs,B,train=attraction_model(pairs,users,catalog_set)
            before=index_lists(pairs,False);after=index_lists(pairs,True)
            final,ex=fit_final(users,after,catalog_set,B)
            val,_=cohort(users,catalog_set,'validation')
            test,stats=cohort(users,catalog_set,'test')
            assert len(candidate_recall(users,catalog_set,val,before,after))==2
            assert len(pair_ndcg(pair_examples(users,after,catalog_set,'validation')))==2
            table=evaluate(users,catalog_set,test,after,before,pop,final)
            assert len(table)==5 and (table.users==len(test)).all()
            assert table[['NDCG@10','Recall@10']].ge(0).all().all() and table[['NDCG@10','Recall@10']].le(1).all().all()
            assert scores(['a','b'],{'a','z'})[1]==.5
            assert scores([],{'z'})==(0.,0.)
    print('OK: загрузка, разбиение, списки, 3 модели, метрики (искусственные данные).')

if __name__=='__main__':main()
