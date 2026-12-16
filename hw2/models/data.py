"""Чтение данных Дзена и воспроизводимое разбиение."""
import gzip
import csv
import ast
import json
import hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np
import pandas as pd

SEED = 42


def stable(value):
    return int.from_bytes(hashlib.blake2b(str(value).encode(), digest_size=8).digest(), 'big')


def records(path, kind):
    """Исходные файлы — CSV в gzip; ID читаются как строки."""
    csv.field_size_limit(100_000_000)
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def get_id(row, keys, fallback=None):
    for key in keys:
        if key in row and row[key] is not None:
            return str(row[key])
    if fallback is not None:
        return str(fallback)
    raise ValueError(f'Не найден ID в полях {list(row)[:15]}')


def parse_rating(value):
    if isinstance(value, dict):
        label = next((value[k] for k in ('rating','value','label','score') if k in value), None)
        stamp = next((value[k] for k in ('timestamp','time','ts','date') if k in value), None)
    else:
        label, stamp = value, None
    if label is None:
        raise ValueError('Не найдено поле оценки')
    label = float(label)
    if stamp is not None:
        try:
            stamp = float(stamp)
        except (ValueError, TypeError):
            stamp = pd.Timestamp(stamp).timestamp()
    return label, stamp


def rating_dict(row, key):
    vals = row[key]
    if isinstance(vals, str):
        try:
            vals = json.loads(vals.replace("'", '"'))
        except json.JSONDecodeError:
            vals = ast.literal_eval(vals)
    if not isinstance(vals, dict):
        raise ValueError(f'{key} должен быть словарём')
    return vals


def split_train(uid, tr):
    rows = list(tr.items())
    has_time = [v[1] is not None for _, v in rows]
    if any(has_time) and not all(has_time):
        raise ValueError('Часть временных меток отсутствует; проверьте формат дат')
    if all(has_time):
        rows.sort(key=lambda x: (x[1][1], x[0]))
    else:
        rows.sort(key=lambda x: stable((SEED, uid, x[0])))
    n = len(rows)
    a, b = max(1, int(n * .6)), min(n-1, max(2, int(n * .8)))
    chunks = [dict((i, r[0]) for i,r in part) for part in (rows[:a],rows[a:b],rows[b:])]
    return (*chunks, bool(all(has_time)))


def flatten_text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return ' '.join(flatten_text(x) for x in value)
    if isinstance(value, dict):
        return ' '.join(flatten_text(x) for x in value.values())
    return ''


def load_dataset(root, max_users=2500, max_items=5000, min_train=10):
    root = Path(root)
    up = next(iter(root.rglob('user_ratings.gz')), None)
    mp = next(iter(root.rglob('item_meta.gz')), None)
    if not up or not mp:
        raise FileNotFoundError('Нужны user_ratings.gz и item_meta.gz в data/ (см. DATA.md).')
    import heapq
    selected = []
    counts = Counter()
    ratings = Counter()
    full_items = set()
    full_users = set()
    for idx, row in enumerate(records(up, 'users')):
        uid = get_id(row, ('userId','user_id','uid','id','_key'), idx)
        if uid in full_users:
            raise ValueError(f'Повторный пользователь: {uid}')
        full_users.add(uid)
        if idx % 20000 == 0: print('Прочитано пользователей:', idx, flush=True)
        tr, te = rating_dict(row, 'trainRatings'), rating_dict(row, 'testRatings')
        counts['users'] += 1
        counts['train_events'] += len(tr)
        counts['test_events'] += len(te)
        counts['test_positives'] += sum(v == 1 for v in te.values())
        full_items.update(tr); full_items.update(te)
        for part, values in [('train', tr), ('test', te)]:
            for label, amount in Counter(values.values()).items():
                ratings[part,label] += amount
        if len(tr) < min_train:
            continue
        counts['eligible_train_users'] += 1
        priority = -stable((SEED,uid))
        if len(selected) >= max_users and priority <= selected[0][0]:
            continue
        h,a,v,temporal = split_train(uid,{i:parse_rating(r) for i,r in tr.items()})
        if not any(r == 1 for r in h.values()):
            continue
        entry = (priority,uid, h,a,v, te, temporal)
        if len(selected) < max_users:
            heapq.heappush(selected,entry)
        elif entry[0] > selected[0][0]:
            heapq.heapreplace(selected,entry)
    counts['items'] = len(full_items)
    if not selected:
        raise ValueError('После отбора нет пользователей')
    users = {u: dict(history=h, attraction=a, validation=v, test=t, temporal=ts)
             for _,u,h,a,v,t,ts in sorted(selected,key=lambda x:x[1])}
    pop = Counter(i for d in users.values() for i,r in d['history'].items() if r==1)
    candidates = set(pop)
    texts = {}
    fields = ('title','headline','name','text','body','content','description','summary','snippet','tags','keywords','category','categories')
    meta_count=0
    for row in records(mp,'items'):
        meta_count += 1
        iid = get_id(row, ('itemId','item_id','documentId','docId','id','_key'))
        if iid not in candidates:
            continue
        text = ' '.join(flatten_text(row.get(k)) for k in fields).strip()
        if text:
            texts[iid] = text[:4000]
    counts['metadata_rows'] = meta_count
    if not texts:
        raise ValueError('Нет текстовых метаданных для объектов из истории. Проверьте поля и ID item_meta.gz.')
    catalog = sorted(texts,key=lambda i:(-pop[i],i))[:max_items]
    texts = {i:texts[i] for i in catalog}
    return users, catalog, texts, counts, ratings
