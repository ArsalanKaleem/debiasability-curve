"""exp38 (E9): wall-clock cost of each dictionary on the same unlabelled token pool.
Usage: python experiments/exp38_basis_timing.py --config configs/qwen05.yaml --set ..."""
import sys
import time

import numpy as np
import pandas as pd

sys.path[:0] = ["experiments", "src"]
from _common import setup  # noqa: E402
from sklearn.cluster import MiniBatchKMeans  # noqa: E402
from sklearn.decomposition import FastICA, PCA, MiniBatchDictionaryLearning  # noqa: E402

from p12.activations import build_token_cache  # noqa: E402
from p12.sae import SAE, SAEConfig, training_corpus_rho  # noqa: E402

cfg, _, _ = setup("exp38_basis_timing")
T = np.load(build_token_cache(cfg, rho=training_corpus_rho(cfg))).astype(np.float32)
d = T.shape[1]
mu, sd = T.mean(0), float(T.std())
rows = []
tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}"


def timed(name, device, fn):
    t = time.time()
    fn()
    rows.append(dict(basis=name, device=device, seconds=time.time() - t, vectors=len(T), d=d))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"results/exp38/{tag}_timing.csv", index=False)


import os  # noqa: E402
os.makedirs("results/exp38", exist_ok=True)
c = cfg.sae
timed("sae_topk", c.get("device", "cpu"), lambda: SAE(SAEConfig(
    d_in=d, width=c["width"], arch=c["arch"], k=c["k"], l1=c["l1"], lr=c["lr"], batch_size=c["batch_size"],
    epochs=c["epochs"], seed=0, normalize_decoder=c["normalize_decoder"], device=c.get("device", "cpu"))).fit(T))
timed("pca", "cpu", lambda: PCA(n_components=min(d, len(T) - 1), random_state=0).fit(T))
timed("kmeans512", "cpu", lambda: MiniBatchKMeans(512, random_state=0, n_init=3, batch_size=1024).fit(T - mu))
timed("kmeans4096", "cpu", lambda: MiniBatchKMeans(4096, random_state=0, n_init=1, batch_size=4096).fit(T - mu))
timed("ica256", "cpu", lambda: FastICA(256, whiten="unit-variance", max_iter=400, tol=1e-3, random_state=0).fit(T))


def dl():
    m = MiniBatchDictionaryLearning(n_components=1024, alpha=1.0, batch_size=256, random_state=0)
    for i in range(0, len(T), 4096):
        m.partial_fit((T[i:i + 4096] - mu) / sd)


timed("dictlearn1024_1epoch", "cpu", dl)
