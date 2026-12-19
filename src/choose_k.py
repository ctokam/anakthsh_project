"""
choose_k.py
Συγκρίνει διάφορες τιμές του K για το k-means στον χώρο LSI.
Τρέχει σε δείγμα 30.000 ουσιαστικών ομιλιών.
"""
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

DIR = "data/lsi"
KS = [10, 15, 20, 30, 40, 60]

D = np.load(f"{DIR}/doc_vectors.npy", mmap_mode="r")
content = np.load(f"{DIR}/is_content.npy")
n = D.shape[0]

has_vec = np.zeros(n, dtype=bool)
for s in range(0, n, 200_000):
    has_vec[s:s + 200_000] = np.asarray(D[s:s + 200_000]).any(axis=1)
ids = np.nonzero(content & has_vec)[0]
print(f"Ουσιαστικές ομιλίες με διάνυσμα: {len(ids):,}")

rng = np.random.default_rng(42)
sample = np.sort(rng.choice(ids, size=min(30_000, len(ids)), replace=False))
X = np.asarray(D[sample], dtype=np.float32)

print(f"\n{'K':>4} {'inertia':>10} {'silhouette':>11} {'μικρότερη ομάδα':>16} {'μεγαλύτερη ομάδα':>17} {'sec':>6}")
for k in KS:
    t0 = time.time()
    km = MiniBatchKMeans(n_clusters=k, n_init=3, batch_size=4096, random_state=42).fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=10_000, random_state=42)
    sizes = np.bincount(km.labels_, minlength=k)
    print(f"{k:>4} {km.inertia_:>10.0f} {sil:>11.3f} {sizes.min():>16,} {sizes.max():>17,} {time.time() - t0:>6.0f}")