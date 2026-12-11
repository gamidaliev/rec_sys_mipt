"""Reading Zen CSVs, sampling by user and splitting the training dictionaries."""

import csv
import gzip
import hashlib
import heapq
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 42
SAMPLE = 10000
CATALOG = 3500
ANCHORS = 10
M = 100
csv.field_size_limit(64 * 1024 * 1024)


def stable_key(value):
    return int.from_bytes(
        hashlib.blake2b(str(value).encode(), digest_size=8).digest(), "big"
    )


def ratings(value):
    # The archive uses Python dictionaries with quoted integer IDs.
    return json.loads(value.replace("'", '"'))


@dataclass
class User:
    uid: str
    history: dict
    fit: dict
    validation: dict


def split_user(uid, events):
    items = sorted(events)
    seed = stable_key(f"{SEED}/split/{uid}")
    np.random.default_rng(seed).shuffle(items)
    n = len(items) // 5

    def take(keys):
        return {key: events[key] for key in keys}

    return User(uid, take(items[2 * n :]), take(items[:n]), take(items[n : 2 * n]))


def load_train(folder):
    lengths, marks, freq = [], Counter(), Counter()
    reservoir = []
    with gzip.open(folder / "user_ratings.gz", "rt") as f:
        for row in csv.DictReader(f):
            uid = row["userId"]
            events = ratings(row["trainRatings"])
            lengths.append(len(events))
            marks.update(events.values())
            freq.update(events.keys())
            if len(events) < 15:
                continue
            priority = -stable_key(f"{SEED}/user/{uid}")
            if len(reservoir) < SAMPLE:
                heapq.heappush(reservoir, (priority, uid, events))
            elif priority > reservoir[0][0]:
                heapq.heapreplace(reservoir, (priority, uid, events))
    users = [split_user(uid, events) for _, uid, events in sorted(reservoir)]
    positives = Counter(k for u in users for k, v in u.history.items() if v == 1)
    ids = sorted(positives, key=lambda k: (-positives[k], k))[:CATALOG]
    texts = {}
    with gzip.open(folder / "item_meta.gz", "rt") as f:
        wanted = set(ids)
        for row in csv.DictReader(f):
            if row["itemId"] in wanted:
                texts[row["itemId"]] = (row["title"].strip(), row["content"].strip())
    catalog = pd.DataFrame(
        [
            {"id": k, "title": texts[k][0], "body": texts[k][1][:6000]}
            for k in ids
            if k in texts and all(texts[k])
        ]
    )
    return users, catalog, np.array(lengths), marks, freq


def index_users(users, ids):
    index = {k: i for i, k in enumerate(ids)}

    def convert(events):
        return {index[k]: v for k, v in events.items() if k in index}

    return [
        User(u.uid, convert(u.history), convert(u.fit), convert(u.validation))
        for u in users
    ]


def anchors(known):
    # Deterministic cap, independent of targets and candidate scores.
    return sorted(
        (i for i, v in known.items() if v == 1),
        key=lambda i: stable_key(f"{SEED}/anchor/{i}"),
    )[:ANCHORS]


def final_targets(folder, selected_ids, train_items):
    """Only invoked after predictions are frozen. Also audit full-archive dimensions."""
    test = {}
    all_items = set(train_items)
    n_events = positives = 0
    with gzip.open(folder / "user_ratings.gz", "rt") as f:
        for row in csv.DictReader(f):
            events = ratings(row["testRatings"])
            n_events += len(events)
            positives += sum(v == 1 for v in events.values())
            all_items.update(events)
            if row["userId"] in selected_ids:
                test[row["userId"]] = events
    return test, n_events, len(all_items), positives
