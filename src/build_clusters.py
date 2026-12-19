"""
build_clusters.py
Βήμα 8: ομαδοποίηση (MiniBatchKMeans) των ομιλιών στον χώρο LSI.

  - Το k-means εκπαιδεύεται στις ουσιαστικές ομιλίες (>= 100 λέξεις, χωρίς προεδρείο).
  - ΟΛΕΣ οι ομιλίες με μη μηδενικό διάνυσμα ανατίθενται στην πλησιέστερη ομάδα
    (οι υπόλοιπες παίρνουν -1).
  - Κάθε ομάδα ονομάζεται από τις λέξεις που ξεχωρίζουν το κέντρο της από το γενικό κέντρο.
Αποτελέσματα στον φάκελο data/lsi:
  cluster_labels.npy, clusters.csv, cluster_year_share.csv
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from search_engine import get_speech

DIR = "data/lsi"
K_CLUSTERS = 30      # αριθμός ομάδων
N_TERMS = 12         # λέξεις που περιγράφουν κάθε ομάδα
start = time.time()


def minutes():
    return (time.time() - start) / 60


D = np.load(f"{DIR}/doc_vectors.npy", mmap_mode="r")
content = np.load(f"{DIR}/is_content.npy")
meta = pd.read_parquet("data/index/meta.parquet")
n = len(meta)
year = meta["year"].fillna(0).astype(int).to_numpy()
party = meta["political_party"].astype(str).to_numpy()

# ποιες ομιλίες έχουν μη μηδενικό διάνυσμα
has_vec = np.zeros(n, dtype=bool)
for s in range(0, n, 200_000):
    has_vec[s:s + 200_000] = np.asarray(D[s:s + 200_000]).any(axis=1)

train_ids = np.nonzero(content & has_vec)[0]
print(f"Ομιλίες εκπαίδευσης (ουσιαστικές): {len(train_ids):,} | με μη μηδενικό διάνυσμα συνολικά: {int(has_vec.sum()):,}")
Xtr = np.asarray(D[train_ids], dtype=np.float32)

# ------------------------------------------------------------------ k-means
print(f"k-means με K={K_CLUSTERS}...")
km = MiniBatchKMeans(n_clusters=K_CLUSTERS, n_init=5, batch_size=8192,
                     max_iter=200, random_state=42).fit(Xtr)
print(f"    έτοιμο | inertia: {km.inertia_:,.0f} | {minutes():.1f} λεπτά")

# ανάθεση ΟΛΩΝ των ομιλιών (-1 = μηδενικό διάνυσμα)
labels = np.full(n, -1, dtype=np.int16)
for s in range(0, n, 100_000):
    block = np.asarray(D[s:s + 100_000], dtype=np.float32)
    nz = block.any(axis=1)
    if nz.any():
        pred = km.predict(block[nz])
        view = labels[s:s + len(block)]
        view[nz] = pred
np.save(f"{DIR}/cluster_labels.npy", labels)
print(f"ανάθεση ολοκληρώθηκε | χωρίς ομάδα (μηδενικό διάνυσμα): {int((labels == -1).sum()):,}")

# ------------------------------------------------------------------ ονομασία ομάδων
model = joblib.load(f"{DIR}/lsi_model.pkl")
comps = model["svd"].components_.astype(np.float32)      # K_lsi x λέξεις
terms = np.asarray(model["terms"], dtype=object)
gmean = Xtr.mean(axis=0)
tr_labels = labels[train_ids]

rows = []
for c in range(K_CLUSTERS):
    sel = tr_labels == c
    members = train_ids[sel]
    centroid = km.cluster_centers_[c]
    score = (centroid - gmean) @ comps                    # ποιες λέξεις ξεχωρίζουν την ομάδα
    top_terms = terms[np.argsort(-score)[:N_TERMS]]
    shares = pd.Series(party[members]).value_counts(normalize=True).head(3)
    dist = np.linalg.norm(Xtr[sel] - centroid, axis=1)
    rows.append({
        "cluster": c,
        "n_content": int(len(members)),
        "n_all": int((labels == c).sum()),
        "terms": " ".join(top_terms),
        "top_parties": "; ".join(f"{k} {v:.0%}" for k, v in shares.items()),
        "median_year": int(np.median(year[members])),
        "example_id": int(members[np.argmin(dist)]),      # η πιο αντιπροσωπευτική ομιλία
    })
info = pd.DataFrame(rows)
info.to_csv(f"{DIR}/clusters.csv", index=False, encoding="utf-8-sig")

# μερίδιο κάθε ομάδας ανά έτος (ανάμεσα στις ουσιαστικές ομιλίες)
share = pd.crosstab(year[train_ids], tr_labels, normalize="index")
share.columns = [str(c) for c in share.columns]
share.to_csv(f"{DIR}/cluster_year_share.csv", encoding="utf-8-sig")

# ------------------------------------------------------------------ σύνοψη
print("\n=== ΟΜΑΔΕΣ (από τη μεγαλύτερη) ===")
for _, r in info.sort_values("n_content", ascending=False).iterrows():
    text = " ".join(get_speech(int(r["example_id"])).split())
    print(f"\n[{r['cluster']:>2}] {r['n_content']:,} ουσιαστικές ({r['n_all']:,} συνολικά) | διάμεσο έτος {r['median_year']}")
    print(f"     λέξεις: {r['terms']}")
    print(f"     κόμματα: {r['top_parties']}")
    print(f"     παράδειγμα: {text[:180]}...")

print(f"\nΤΕΛΟΣ. Συνολικός χρόνος: {minutes():.1f} λεπτά")