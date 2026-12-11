"""Fit pair models and aggregate offline i2i scores for user ranking."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import fbeta_score

from .data import SEED, M, anchors, stable_key

REL_FEATURES = ["graph", "title", "both"]
ATTR_FEATURES = REL_FEATURES + ["rel", "log_likes", "ctr"]
POOL_FEATURES = [
    "rel_max",
    "attr_max",
    "rel_mean",
    "attr_mean",
    "support",
    "anchor_fraction",
    "log_likes",
    "ctr",
]


def booster():
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.075,
        max_leaf_nodes=15,
        min_samples_leaf=35,
        l2_regularization=1,
        early_stopping=False,
        random_state=SEED,
    )


def fit_relevance(pairs, labels):
    # Both orientations of an unordered pair must always fall in the same fold.
    fold = np.fromiter(
        (
            stable_key(f"{SEED}/pair/{min(a, b)}/{max(a, b)}") % 10
            for a, b in pairs[["anchor", "item"]].itertuples(index=False, name=None)
        ),
        int,
    )
    train, calibration, audit = fold < 6, (fold >= 6) & (fold < 8), fold >= 8
    model = booster().fit(pairs.loc[train, REL_FEATURES], labels[train])
    pairs["rel"] = model.predict_proba(pairs[REL_FEATURES])[:, 1]
    y = labels[calibration]
    p = pairs.loc[calibration, "rel"].to_numpy()
    trials = [
        (fbeta_score(y, p >= t, beta=0.5), t)
        for t in np.arange(0, 1, 0.01)
        if (p >= t).mean() >= 0.60
    ]
    threshold = max(trials)[1]
    pairs["keep"] = pairs.rel >= threshold
    return audit, threshold, (train.sum(), calibration.sum(), audit.sum())


class Lists:
    def __init__(self, pairs, n):
        self.rows = [g.index.to_numpy() for _, g in pairs.groupby("anchor", sort=True)]
        self.item = pairs["item"].to_numpy()
        self.keep = pairs.keep.to_numpy()
        self.rel = pairs.rel.to_numpy()
        self.attr = None
        self.log_likes = np.zeros(n)
        self.ctr = np.zeros(n)
        self.log_likes[self.item] = pairs.log_likes
        self.ctr[self.item] = pairs.ctr

    def rows_for(self, anchor, known, filtered=True):
        rows = self.rows[anchor]
        if filtered:
            rows = rows[self.keep[rows]]
        return (
            rows[[int(j) not in known for j in self.item[rows]]] if rows.size else rows
        )

    def pool(self, known, filtered=True):
        seed_items = anchors(known)
        rows = [self.rows_for(a, known, filtered) for a in seed_items]
        if not rows or not any(len(r) for r in rows):
            return np.empty(0, dtype=int), np.empty((0, len(POOL_FEATURES)))
        rows = np.concatenate(rows)
        items, inv, counts = np.unique(
            self.item[rows], return_inverse=True, return_counts=True
        )
        rel = self.rel[rows]
        attr = self.attr[rows] if self.attr is not None else np.zeros(len(rows))
        rel_max = np.zeros(len(items))
        attr_max = np.zeros(len(items))
        np.maximum.at(rel_max, inv, rel)
        np.maximum.at(attr_max, inv, attr)
        features = np.column_stack(
            [
                rel_max,
                attr_max,
                np.bincount(inv, rel) / counts,
                np.bincount(inv, attr) / counts,
                counts,
                counts / len(seed_items),
                self.log_likes[items],
                self.ctr[items],
            ]
        )
        return items, features


def order(items, scores, k):
    return items[np.lexsort((items, -scores))[:k]]


def pair_observations(lists, users, part):
    rows, labels, groups = [], [], []
    for u in users:
        observed = getattr(u, part)
        for anchor in anchors(u.history):
            rr = lists.rows[anchor]
            judged = [
                r for r in rr if lists.keep[r] and observed.get(lists.item[r]) in (0, 1)
            ]
            if judged:
                rows.extend(judged)
                labels.extend(observed[lists.item[r]] for r in judged)
                groups.append(len(judged))
    return np.asarray(rows, int), np.asarray(labels, int), groups


def attractiveness(pairs, lists, users):
    # Disjoint users provide the pair training labels and the stacking labels.
    left = [u for u in users if stable_key(f"{SEED}/stack/{u.uid}") % 2 == 0]
    right = [u for u in users if stable_key(f"{SEED}/stack/{u.uid}") % 2 == 1]
    rows, y, _ = pair_observations(lists, left, "fit")
    pair_model = booster().fit(pairs.iloc[rows][ATTR_FEATURES], y)
    pairs["attr"] = pair_model.predict_proba(pairs[ATTR_FEATURES])[:, 1]
    lists.attr = pairs.attr.to_numpy()
    features, targets = [], []
    for u in right:
        items, x = lists.pool(u.history)
        idx = [j for j, i in enumerate(items) if u.fit.get(i) in (0, 1)]
        if idx:
            features.append(x[idx])
            targets.extend(u.fit[items[j]] for j in idx)
    ranker = booster().fit(np.vstack(features), targets)
    counts = pd.DataFrame(
        [np.bincount(y, minlength=2), np.bincount(targets, minlength=2)],
        index=["Пара объектов", "Пользователь и кандидат"],
        columns=["0", "1"],
    )
    return ranker, counts


def metrics(ranking, targets, k):
    hits = np.isin(ranking[:k], list(targets))
    discount = 1 / np.log2(np.arange(2, 2 + k))
    idcg = discount[: min(len(targets), k)].sum()
    return (hits @ discount[: len(hits)] / idcg, hits.sum() / len(targets))


def validation_recall(lists, users):
    rows = []
    for u in users:
        target = {i for i, v in u.validation.items() if v == 1}
        if not target or not anchors(u.history):
            continue
        row = []
        for filtered in (False, True):
            items, x = lists.pool(u.history, filtered)
            row.append(metrics(order(items, x[:, 0], M), target, M)[1])
        rows.append(row)
    return np.mean(rows, axis=0), len(rows)


def group_validation(lists, users):
    rows, y, groups = pair_observations(lists, users, "validation")
    result = []
    offset = 0
    for length in groups:
        r = rows[offset : offset + length]
        target = set(r[y[offset : offset + length] == 1])
        offset += length
        if not target:
            continue
        rel = r[np.lexsort((lists.item[r], -lists.rel[r]))[:10]]
        att = r[np.lexsort((lists.item[r], -lists.attr[r]))[:10]]
        result.append(
            (
                metrics(rel, target, 10)[0],
                metrics(att, target, 10)[0],
                len(target) < length,
            )
        )
    scores = pd.DataFrame(result, columns=["Релевантность", "Аттрактивность", "mixed"])

    def summary(frame):
        return [len(frame), *frame.iloc[:, :2].mean()]

    return (
        pd.DataFrame(
            [summary(scores), summary(scores[scores.mixed])],
            columns=["Групп", "NDCG@10 · рел.", "NDCG@10 · аттр."],
            index=["Есть единица", "Есть и 0, и 1"],
        ),
        len(groups),
        len(rows),
    )


METHODS = [
    "Популярность",
    "i2i · релевантность без фильтра",
    "i2i · релевантность",
    "i2i · аттрактивность",
    "i2i · финальный бустинг",
]


def recommend(users, lists, likes, ranker):
    pop = order(np.arange(len(likes)), likes, len(likes))
    out = {}
    # Batch user pools to avoid thousands of single-user booster calls.
    for start in range(0, len(users), 128):
        chunk = users[start : start + 128]
        pools = []
        for u in chunk:
            known = u.history | u.fit | u.validation
            pop10 = []
            for item in pop:
                if item not in known:
                    pop10.append(item)
                    if len(pop10) == 10:
                        break
            raw, xx = lists.pool(known, False)
            items, x = lists.pool(known)
            out[u.uid] = [
                np.array(pop10),
                order(raw, xx[:, 0], 10),
                order(items, x[:, 0], 10),
                order(items, x[:, 1], 10),
            ]
            pools.append((items, x))
        xx = np.vstack([x for _, x in pools])
        pred = ranker.predict_proba(xx)[:, 1] if len(xx) else []
        pos = 0
        for u, (items, x) in zip(chunk, pools):
            out[u.uid].append(order(items, np.asarray(pred[pos : pos + len(x)]), 10))
            pos += len(x)
    return out


def evaluate(users, ids, predictions, test):
    idx = {item: i for i, item in enumerate(ids)}
    user_counts = np.zeros(4, int)
    target_counts = np.zeros(4, int)
    scores = []
    for u in users:
        known = u.history | u.fit | u.validation
        positive = {k for k, v in test[u.uid].items() if v == 1}
        in_catalog = {idx[k] for k in positive if k in idx}
        novel = in_catalog - known.keys()
        eligible = novel if anchors(known) else set()
        for j, s in enumerate([positive, in_catalog, novel, eligible]):
            user_counts[j] += bool(s)
            target_counts[j] += len(s)
        if eligible:
            ranks = predictions[u.uid]
            scores.append([[*metrics(r, eligible, 10), len(r)] for r in ranks])
    audit = pd.DataFrame(
        {"Пользователи с целью": user_counts, "Цели (user,item)": target_counts},
        index=["В подвыборке", "В каталоге", "После удаления известных", "Есть опора"],
    )
    final = pd.DataFrame(
        np.mean(scores, axis=0),
        columns=["NDCG@10", "Recall@10", "Длина"],
        index=METHODS,
    )
    return audit, final
