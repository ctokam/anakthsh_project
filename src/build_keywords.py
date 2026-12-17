"""
build_keywords.py
Υπολογίζει λέξεις-κλειδιά ανά κόμμα, βουλευτή, έτος και κόμμα+έτος
με τη μέθοδο της λογαριθμικής πιθανοφάνειας (G2, Dunning 1993).
Αποθηκεύει επίσης τον πίνακα συχνοτήτων ανά έτος (για τα γραφήματα τάσης)
και το idf κάθε λέξης (για τις λέξεις-κλειδιά ανά ομιλία).
"""
import glob
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import xlogy
from sklearn.feature_extraction.text import CountVectorizer

from text_utils import strip_accents

CLEAN_FILES = sorted(glob.glob("data/clean/part_*.parquet"))
OUT_DIR = "data/keywords"
TOP_N = 15
EXCLUDED_PARTIES = {"unknown", "βουλη", "εξωκοινοβουλευτικοσ"}

os.makedirs(OUT_DIR, exist_ok=True)
start = time.time()

# --------------------------------------------------------------- λεξιλόγιο
# Χρησιμοποιούμε το ίδιο λεξιλόγιο με το ευρετήριο αναζήτησης.
vocab = {t: int(i) for t, i in joblib.load("data/index/vocab.pkl").items()}
V = len(vocab)
inv_vocab = np.empty(V, dtype=object)
for term, idx in vocab.items():
    inv_vocab[idx] = term
print(f"Λεξιλόγιο: {V:,} λέξεις")
from keyword_stopwords import KEYWORD_STOPWORDS
excluded = np.zeros(V, dtype=bool)          # True για τις λέξεις που αποκλείονται
for w in KEYWORD_STOPWORDS:
    if w in vocab:
        excluded[vocab[w]] = True

# --------------------------------------------------------------- ομάδες
meta = pd.read_parquet("data/index/meta.parquet")
n_docs = len(meta)
party_s = meta["political_party"].astype(str)
member_s = meta["member_name"].astype(str)
year = meta["year"].fillna(0).astype(int).to_numpy()

bad_parties = {p for p in party_s.unique() if strip_accents(p.lower()) in EXCLUDED_PARTIES}
valid = (meta["is_long"].to_numpy()
         & (member_s != "unknown").to_numpy()
         & ~party_s.isin(bad_parties).to_numpy()
         & (year > 0))
print(f"Ομιλίες που μετράνε στις ομάδες: {int(valid.sum()):,} από {n_docs:,}")

# Κάθε ομιλία παίρνει έναν αριθμό ομάδας (ή -1 αν δεν μετράει)
code_member, labels_member = pd.factorize(member_s.where(valid), sort=True)
code_party, labels_party = pd.factorize(party_s.where(valid), sort=True)
code_year, labels_year = pd.factorize(pd.Series(year).where(valid), sort=True)
labels_year = [int(y) for y in labels_year]
key_py = (party_s + "|" + pd.Series(year).astype(str)).where(valid)
code_py, labels_py = pd.factorize(key_py, sort=True)

groupings = {
    "member": (code_member, list(labels_member)),
    "party": (code_party, list(labels_party)),
    "year": (code_year, labels_year),
    "party_year": (code_py, list(labels_py)),
}
n_speeches = {name: np.bincount(codes[codes >= 0], minlength=len(labels))
              for name, (codes, labels) in groupings.items()}

# --------------------------------------------------------------- μέτρηση
vec = CountVectorizer(vocabulary=vocab, token_pattern=r"\S+",
                      lowercase=False, dtype=np.float64)
acc = {name: sp.csr_matrix((len(labels), V), dtype=np.float64)
       for name, (codes, labels) in groupings.items()}
doc_freq = np.zeros(V, dtype=np.int64)

for n, f in enumerate(CLEAN_FILES, 1):
    part = pd.read_parquet(f, columns=["speech_id", "text_clean"])
    ids = part["speech_id"].to_numpy()
    X = vec.transform(part["text_clean"]).tocsr()          # ομιλίες x λέξεις
    doc_freq += np.bincount(X.indices, minlength=V)         # σε πόσες ομιλίες υπάρχει κάθε λέξη

    for name, (codes, labels) in groupings.items():
        sel = codes[ids]
        rows = np.nonzero(sel >= 0)[0]
        if len(rows) == 0:
            continue
        G = sp.csr_matrix((np.ones(len(rows)), (sel[rows], rows)),
                          shape=(len(labels), len(ids)))    # ομάδες x ομιλίες
        acc[name] = acc[name] + G @ X                       # ενώνουμε τα κείμενα κάθε ομάδας
    print(f"αρχείο {n}/{len(CLEAN_FILES)} | {(time.time() - start) / 60:.1f} λεπτά")

# idf για τις λέξεις-κλειδιά ανά ομιλία
idf = np.log(n_docs / np.maximum(doc_freq, 1)).astype(np.float32)
np.save(f"{OUT_DIR}/idf.npy", idf)

# πίνακας ανά έτος για τα γραφήματα τάσης
sp.save_npz(f"{OUT_DIR}/year_counts.npz", acc["year"].tocsr())
with open(f"{OUT_DIR}/year_labels.json", "w") as fh:
    json.dump(labels_year, fh)


# --------------------------------------------------------------- G2
def top_keywords(C, labels, n_sp, min_count, min_tokens):
    """Για κάθε γραμμή (ομάδα) του πίνακα C βρίσκει τις TOP_N πιο χαρακτηριστικές λέξεις."""
    C = C.tocsr()
    C.eliminate_zeros()
    row_tot = np.asarray(C.sum(axis=1)).ravel()
    col_tot = np.asarray(C.sum(axis=0)).ravel()
    N = row_tot.sum()
    rows = []
    for g in range(C.shape[0]):
        R = row_tot[g]
        if R == 0 or R < min_tokens:
            continue
        s, e = C.indptr[g], C.indptr[g + 1]
        terms, a = C.indices[s:e], C.data[s:e]   # a = εμφανίσεις της λέξης μέσα στην ομάδα
        T = col_tot[terms]                       # εμφανίσεις σε όλο το corpus
        b, c = R - a, T - a                      # b: άλλες λέξεις της ομάδας, c: η λέξη εκτός ομάδας
        d = N - R - c
        Ea, Eb = R * T / N, R * (N - T) / N      # αναμενόμενες τιμές αν δεν υπήρχε σχέση
        Ec, Ed = (N - R) * T / N, (N - R) * (N - T) / N
        with np.errstate(divide="ignore", invalid="ignore"):
            g2 = 2 * (xlogy(a, a / Ea) + xlogy(b, b / Eb)
                      + xlogy(c, c / Ec) + xlogy(d, d / Ed))
        keep = np.nonzero((a > Ea) & (a >= min_count)& ~excluded[terms])[0]  # μόνο υπερ-αντιπροσωπευμένες
        best = keep[np.argsort(-g2[keep])[:TOP_N]]
        for rank, j in enumerate(best, 1):
            rows.append({"group": str(labels[g]), "n_speeches": int(n_sp[g]),
                         "n_tokens": int(R), "rank": rank, "term": inv_vocab[terms[j]],
                         "count": int(a[j]), "score": round(float(g2[j]), 1)})
    return pd.DataFrame(rows)


SETTINGS = {  # (ελάχιστες εμφανίσεις λέξης, ελάχιστες λέξεις ομάδας)
    "member": (5, 5000),
    "party": (20, 0),
    "year": (20, 0),
    "party_year": (10, 5000),
}
results = {}
for name, (min_count, min_tokens) in SETTINGS.items():
    codes, labels = groupings[name]
    df = top_keywords(acc[name], labels, n_speeches[name], min_count, min_tokens)
    df.to_csv(f"{OUT_DIR}/keywords_{name}.csv", index=False, encoding="utf-8-sig")
    results[name] = df
    print(f"keywords_{name}.csv: {df['group'].nunique():,} ομάδες")


def preview(df, groups, n=8):
    for g in groups:
        part = df[df["group"] == str(g)].sort_values("rank").head(n)
        if len(part):
            print(f"  {g}: " + ", ".join(part["term"]))


print("\n=== ΔΕΙΓΜΑ: ΚΟΜΜΑΤΑ ===")
top_parties = results["party"].drop_duplicates("group").sort_values("n_tokens", ascending=False)["group"].head(8)
preview(results["party"], top_parties)
print("\n=== ΔΕΙΓΜΑ: ΕΤΗ ===")
preview(results["year"], [1990, 2000, 2010, 2012, 2015, 2019])
print(f"\nΤΕΛΟΣ. Συνολικός χρόνος: {(time.time() - start) / 60:.1f} λεπτά")