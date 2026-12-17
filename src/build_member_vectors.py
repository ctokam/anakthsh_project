"""
build_member_vectors.py
Βήμα 6: διάνυσμα χαρακτηριστικών (TF-IDF) για κάθε βουλευτή και ομοιότητα
συνημιτόνου ανά ζεύγη. Βρίσκει τα top-k ζεύγη και τους κοντινότερους γείτονες
κάθε βουλευτή.
"""
import glob
import os
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from keyword_stopwords import KEYWORD_STOPWORDS
from text_utils import strip_accents

CLEAN_FILES = sorted(glob.glob("data/clean/part_*.parquet"))
OUT_DIR = "data/members"
MIN_TOKENS = 5000            # ελάχιστος όγκος λέξεων για να μετρήσει ένας βουλευτής
MIN_MEMBERS_PER_TERM = 5     # η λέξη πρέπει να υπάρχει σε τουλάχιστον 5 βουλευτές
TOP_PAIRS = 2000             # πόσα ζεύγη αποθηκεύουμε στο CSV
NEIGHBORS = 10               # κοντινότεροι γείτονες ανά βουλευτή
EXCLUDED_PARTIES = {"unknown", "βουλη", "εξωκοινοβουλευτικοσ"}

os.makedirs(OUT_DIR, exist_ok=True)
start = time.time()

# --------------------------------------------------------------- λεξιλόγιο
vocab = {t: int(i) for t, i in joblib.load("data/index/vocab.pkl").items()}
V = len(vocab)
inv_vocab = np.empty(V, dtype=object)
for term, idx in vocab.items():
    inv_vocab[idx] = term

# --------------------------------------------------------------- ποιες ομιλίες μετράνε
meta = pd.read_parquet("data/index/meta.parquet")
party_s = meta["political_party"].astype(str)
member_s = meta["member_name"].astype(str)
year = meta["year"].fillna(0).astype(int).to_numpy()

bad_parties = {p for p in party_s.unique() if strip_accents(p.lower()) in EXCLUDED_PARTIES}
valid = (meta["is_long"].to_numpy()
         & (member_s != "unknown").to_numpy()
         & ~party_s.isin(bad_parties).to_numpy()
         & (year > 0))
print(f"Ομιλίες που μετράνε: {int(valid.sum()):,} από {len(meta):,}")

# κάθε ομιλία παίρνει τον αριθμό του βουλευτή της (-1 αν δεν μετράει)
code_member, labels_member = pd.factorize(member_s.where(valid), sort=True)
labels_member = list(labels_member)
n_all = len(labels_member)

# --------------------------------------------------------------- μέτρηση λέξεων ανά βουλευτή
vec = CountVectorizer(vocabulary=vocab, token_pattern=r"\S+",
                      lowercase=False, dtype=np.float64)
M = sp.csr_matrix((n_all, V), dtype=np.float64)
for n, f in enumerate(CLEAN_FILES, 1):
    part = pd.read_parquet(f, columns=["speech_id", "text_clean"])
    ids = part["speech_id"].to_numpy()
    X = vec.transform(part["text_clean"]).tocsr()
    sel = code_member[ids]
    rows = np.nonzero(sel >= 0)[0]
    if len(rows) == 0:
        continue
    G = sp.csr_matrix((np.ones(len(rows)), (sel[rows], rows)),
                      shape=(n_all, len(ids)))        # βουλευτές x ομιλίες
    M = M + G @ X                                       # ενώνουμε τα κείμενα κάθε βουλευτή
    print(f"αρχείο {n}/{len(CLEAN_FILES)} | {(time.time() - start) / 60:.1f} λεπτά")

M = M.tocsr()
tokens = np.asarray(M.sum(axis=1)).ravel()

# --------------------------------------------------------------- φίλτρα βουλευτών και λέξεων
keep_m = np.nonzero(tokens >= MIN_TOKENS)[0]
names = [labels_member[i] for i in keep_m]
M = M[keep_m].tocsr()
n_m = M.shape[0]
print(f"Βουλευτές με τουλάχιστον {MIN_TOKENS:,} λέξεις: {n_m:,} από {n_all:,}")

df_m = np.bincount(M.indices, minlength=V)             # σε πόσους βουλευτές υπάρχει κάθε λέξη
ok_term = df_m >= MIN_MEMBERS_PER_TERM
for w in KEYWORD_STOPWORDS:                             # διαδικαστικές λέξεις και ονόματα
    if w in vocab:
        ok_term[vocab[w]] = False
cols = np.nonzero(ok_term)[0]
M = M[:, cols].tocsr()
terms = inv_vocab[cols]
df_m = df_m[cols]
print(f"Λέξεις στο διάνυσμα: {len(cols):,} από {V:,}")

# --------------------------------------------------------------- TF-IDF και κανονικοποίηση
idf = np.log((1 + n_m) / (1 + df_m)) + 1
M.data = (1 + np.log(M.data)) * idf[M.indices]
X = normalize(M)                                        # μήκος 1 για κάθε βουλευτή (L2)

# --------------------------------------------------------------- πληροφορίες βουλευτών
vm = pd.DataFrame({"m": member_s[valid].to_numpy(),
                   "party": party_s[valid].to_numpy(),
                   "year": year[valid]})
grp = vm.groupby("m")
info = pd.DataFrame({
    "party": grp["party"].agg(lambda s: s.value_counts().index[0]),   # το κόμμα με τις περισσότερες ομιλίες
    "first_year": grp["year"].min(),
    "last_year": grp["year"].max(),
    "n_speeches": grp.size(),
})
info = info.loc[names].reset_index().rename(columns={"m": "member"})
info["n_tokens"] = tokens[keep_m].astype(int)

# --------------------------------------------------------------- ομοιότητα ανά ζεύγη
S = (X @ X.T).toarray()                                 # cosine για ΟΛΑ τα ζεύγη
np.fill_diagonal(S, -1.0)                               # ένας βουλευτής δεν συγκρίνεται με τον εαυτό του
iu = np.triu_indices(n_m, k=1)                          # κάθε ζεύγος μία φορά
vals = S[iu]
print(f"Ζεύγη: {len(vals):,} | {(time.time() - start) / 60:.1f} λεπτά")

top = np.argpartition(-vals, TOP_PAIRS - 1)[:TOP_PAIRS]
top = top[np.argsort(-vals[top])]


def shared_terms(i, j, n=6):
    """Οι λέξεις που συνεισφέρουν περισσότερο στην ομοιότητα δύο βουλευτών."""
    p = X[i].multiply(X[j]).tocoo()
    order = np.argsort(-p.data)[:n]
    return " ".join(terms[p.col[order]])


rows = []
for rank, idx in enumerate(top, 1):
    i, j = int(iu[0][idx]), int(iu[1][idx])
    rows.append({
        "rank": rank,
        "member_a": names[i], "party_a": info["party"][i],
        "member_b": names[j], "party_b": info["party"][j],
        "similarity": round(float(S[i, j]), 4),
        "shared_terms": shared_terms(i, j),
    })
pairs = pd.DataFrame(rows)
pairs.to_csv(f"{OUT_DIR}/top_pairs.csv", index=False, encoding="utf-8-sig")

# --------------------------------------------------------------- κοντινότεροι γείτονες
nb_rows = []
for i in range(n_m):
    best = np.argsort(-S[i])[:NEIGHBORS]
    for rank, j in enumerate(best, 1):
        nb_rows.append({"member": names[i], "rank": rank,
                        "neighbor": names[int(j)], "similarity": round(float(S[i, j]), 4)})
pd.DataFrame(nb_rows).to_csv(f"{OUT_DIR}/neighbors.csv", index=False, encoding="utf-8-sig")

# --------------------------------------------------------------- αποθήκευση
sp.save_npz(f"{OUT_DIR}/member_tfidf.npz", X.tocsr())
joblib.dump(terms, f"{OUT_DIR}/terms.pkl")
info.to_csv(f"{OUT_DIR}/member_info.csv", index=False, encoding="utf-8-sig")

# --------------------------------------------------------------- σύνοψη
print("\n=== TOP 15 ΖΕΥΓΗ ===")
for _, r in pairs.head(15).iterrows():
    print(f"{r['similarity']:.3f} | {r['member_a']} ({r['party_a']}) <-> "
          f"{r['member_b']} ({r['party_b']}) | {r['shared_terms']}")

same_party = (pairs["party_a"] == pairs["party_b"]).head(200).mean()
print(f"\nΠοσοστό των top-200 ζευγών που ανήκουν στο ίδιο κόμμα: {same_party:.0%}")
print(f"Μέση ομοιότητα όλων των ζευγών: {vals.mean():.3f}")
print(f"ΤΕΛΟΣ. Συνολικός χρόνος: {(time.time() - start) / 60:.1f} λεπτά")