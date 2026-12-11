"""LightGCN with BPR and a title-based retrieval channel."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import SEED

NEIGHBORS = 35
DIM = 32
EPOCHS = 100
BATCH = 16000
LR = 0.035
REG = 0.0001


def lightgcn(users, n):
    """One graph layer. Backpropagate BPR gradients through the same linear operator."""
    edges = [
        (u, i) for u, row in enumerate(users) for i, v in row.history.items() if v == 1
    ]
    u, i = np.array(edges).T
    offset = len(users)
    user_deg = np.bincount(u, minlength=offset)
    likes = np.bincount(i, minlength=n)
    weight = (user_deg[u] * likes[i]) ** -0.5
    norm = sparse.csr_matrix((weight.astype("f"), (u, i)), shape=(offset, n))
    graph = sparse.bmat([[None, norm], [norm.T, None]], format="csr")
    rng = np.random.default_rng(SEED)
    initial = rng.normal(0, 0.07, (offset + n, DIM)).astype("f")
    first = np.zeros_like(initial)
    second = np.zeros_like(initial)
    dislikes = [
        np.array([j for j, v in row.history.items() if v == 0], dtype=int)
        for row in users
    ]
    eligible = np.flatnonzero([len(dislikes[a]) > 0 for a in u])
    neg_start = np.cumsum([0] + [len(z) for z in dislikes[:-1]])
    neg_len = np.array([len(z) for z in dislikes])
    negative_ids = np.concatenate(dislikes)
    for step in range(1, EPOCHS + 1):
        chosen = rng.choice(eligible, BATCH)
        a, p = u[chosen], i[chosen] + offset
        j = negative_ids[neg_start[a] + rng.integers(neg_len[a])] + offset
        emb = (initial + graph @ initial) / 2
        diff = emb[p] - emb[j]
        margin = np.einsum("ij,ij->i", emb[a], diff)
        scale = (1 / (1 + np.exp(np.clip(margin, -30, 30))) / BATCH)[:, None]
        grad = np.zeros_like(initial)
        np.add.at(grad, a, -scale * diff)
        np.add.at(grad, p, -scale * emb[a])
        np.add.at(grad, j, scale * emb[a])
        grad = (grad + graph @ grad) / 2 + REG * initial / len(initial)
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        initial -= (
            LR
            * (first / (1 - 0.9**step))
            / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        )
    return normalize(((initial + graph @ initial) / 2)[offset:]), likes


def top_indices(scores):
    # Stable tie-break by catalogue index.
    return np.argsort(-scores, kind="stable")[:NEIGHBORS]


def candidates(users, catalog):
    n = len(catalog)
    graph, likes = lightgcn(users, n)
    impressions = np.bincount([i for u in users for i in u.history], minlength=n)
    title = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, dtype=np.float32
    ).fit_transform(catalog.title)
    graph_sim = graph @ graph.T
    title_sim = (title @ title.T).toarray()
    np.fill_diagonal(graph_sim, -np.inf)
    np.fill_diagonal(title_sim, -np.inf)
    frames = []
    for i in range(n):
        g, t = top_indices(graph_sim[i]), top_indices(title_sim[i])
        j = np.union1d(g, t)
        frames.append(
            pd.DataFrame(
                {
                    "anchor": i,
                    "item": j,
                    "graph": graph_sim[i, j],
                    "title": title_sim[i, j],
                    "both": np.isin(j, g) & np.isin(j, t),
                    "log_likes": np.log1p(likes[j]),
                    "ctr": (likes[j] + 1) / (impressions[j] + 2),
                }
            )
        )
    return pd.concat(frames, ignore_index=True), likes


def weak_labels(pairs, catalog):
    """An independent teacher uses article bodies, never ratings or model scores."""
    body = TfidfVectorizer(
        sublinear_tf=True, min_df=2, max_df=0.8, max_features=40000, dtype=np.float32
    ).fit_transform(catalog.body)
    latent = normalize(TruncatedSVD(64, random_state=SEED).fit_transform(body))
    lex, sem = [], []
    for start in range(0, len(pairs), 3000):
        batch = pairs.iloc[start : start + 3000]
        a, b = batch.anchor.to_numpy(), batch["item"].to_numpy()
        lex.extend(np.asarray(body[a].multiply(body[b]).sum(axis=1)).ravel())
        sem.extend(np.einsum("ij,ij->i", latent[a], latent[b]))
    return (np.asarray(lex) >= 0.06) & (np.asarray(sem) >= 0.35)
