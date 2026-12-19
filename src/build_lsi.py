"""
build_lsi.py
Βήμα 7: LSI (Latent Semantic Indexing) με TruncatedSVD πάνω σε TF-IDF.

  1. Φτιάχνουμε τον πίνακα (ομιλίες x λέξεις) για τις ομιλίες εκπαίδευσης:
     >= 100 λέξεις και χωρίς ρόλο προεδρείου (οι υπόλοιπες δεν έχουν θεματικό περιεχόμενο).
  2. Φιλτράρουμε το λεξιλόγιο (συχνότητα, μόνο ελληνικές, χωρίς διαδικαστικές λέξεις,
     χωρίς κολλημένες λέξεις από καταλόγους ψηφοφοριών).
  3. TF-IDF (sublinear tf, L2) και SVD με K συνιστώσες.
  4. Προβάλλουμε ΟΛΕΣ τις ομιλίες στον χώρο K διαστάσεων (και τις μικρές).
  5. Αποθηκεύουμε το μοντέλο, τα διανύσματα και τα θέματα (χαρακτηριστικές λέξεις ανά συνιστώσα).
"""
import glob
import os
import re
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from keyword_stopwords import KEYWORD_STOPWORDS
from text_utils import strip_accents

CLEAN_FILES = sorted(glob.glob("data/clean/part_*.parquet"))
OUT_DIR = "data/lsi"
K = 100                  # αριθμός συνιστωσών (διαστάσεις του χώρου LSI)
MIN_WORDS_TRAIN = 100    # ελάχιστο μήκος ομιλίας για την εκπαίδευση του μοντέλου
MIN_DF = 20              # η λέξη πρέπει να υπάρχει σε τουλάχιστον 20 ομιλίες
MAX_DF_RATIO = 0.4       # ...και σε το πολύ 40% των ομιλιών εκπαίδευσης
MAX_TERM_LEN = 16        # λέξεις μεγαλύτερες από 16 γράμματα είναι κολλημένες (περιφέρεια+επώνυμο)
GREEK_ONLY = re.compile(r"[α-ω]+")
CHAIR_RE = re.compile(r"προεδρ\w*\s+(?:της\s+)?βουλης|αντιπροεδρος\s*(?:\(|'|\"|\])")

# Διαδικαστικές λέξεις του κοινοβουλευτικού λόγου (μόνο για το LSI)
LSI_STOPWORDS = {strip_accents(w) for w in """
δεκτο δεκτη αρθρο ερωταται συνεπως πλειοψηφια σωμα τροποποιω τροπολογια οπως τμημα
ακροτελευτιος λογος συνεδριαση λεπτο θεωρειο καλωσοριζω παρακολουθουν ξεναγω δυτικος
αριθμος ειδικος γενικος συζητηση εντασσεται επι συνολο αρχη διαταξη ψηφιση προεδρειο
εξουσιοδοτω επικυρωση πρακτικη πρακτικο επικυρωνω κανονισμος κοινοβουλευτικος εκπροσωπος
οριζω μιλαω δινω παιρνω λυνω δεχομαι απανταω ζηταω εγκρινω αδειος απουσια εξωτερικος
περαιωμενη κηρυσσω ενοτητα παραγραφος επιτροπη συζηταω ψηφοφορια σημειο ωρα νομοσχεδιο
ερωτηση επικαιρος βουλευτης σχεδιο υπουργειο κυρωση αφορω αποφαση προσωπικος δυο πεντε
τρεις βουλη προεδρος
""".split()}

os.makedirs(OUT_DIR, exist_ok=True)
start = time.time()


def minutes():
    return (time.time() - start) / 60


# ------------------------------------------------------------------ 1. πίνακας λέξεων (ομιλίες εκπαίδευσης)
vocab = {t: int(i) for t, i in joblib.load("data/index/vocab.pkl").items()}
V = len(vocab)
inv = np.empty(V, dtype=object)
for term, idx in vocab.items():
    inv[idx] = term

vec = CountVectorizer(vocabulary=vocab, token_pattern=r"\S+",
                      lowercase=False, dtype=np.float32)
blocks = []
for n, f in enumerate(CLEAN_FILES, 1):
    part = pd.read_parquet(f, columns=["text_clean", "n_words", "roles"])
    chair = part["roles"].fillna("").str.contains(CHAIR_RE)
    train = (part["n_words"] >= MIN_WORDS_TRAIN) & ~chair
    blocks.append(vec.transform(part.loc[train, "text_clean"]).tocsr())
    print(f"1/5 μέτρηση λέξεων: αρχείο {n}/{len(CLEAN_FILES)} | {minutes():.1f} λεπτά")
Xl = sp.vstack(blocks, format="csr")
del blocks
n_train = Xl.shape[0]
print(f"    ομιλίες εκπαίδευσης: {n_train:,} | μη μηδενικές τιμές: {Xl.nnz:,}")

# ------------------------------------------------------------------ 2. φίλτρο λεξιλογίου
df = np.bincount(Xl.indices, minlength=V)
ok = (df >= MIN_DF) & (df <= MAX_DF_RATIO * n_train)
n_df = int(ok.sum())
ok &= np.array([bool(GREEK_ONLY.fullmatch(t)) for t in inv])
n_greek = int(ok.sum())
ok &= np.array([len(t) <= MAX_TERM_LEN for t in inv])
n_len = int(ok.sum())
for w in KEYWORD_STOPWORDS | LSI_STOPWORDS:
    if w in vocab:
        ok[vocab[w]] = False
cols = np.nonzero(ok)[0]
terms = inv[cols]
Xl = Xl[:, cols].tocsr()
print(f"2/5 λεξιλόγιο: {V:,} -> {n_df:,} (συχνότητα) -> {n_greek:,} (ελληνικές) -> {n_len:,} (όχι κολλημένες) "
      f"-> {len(cols):,} (χωρίς διαδικαστικές/ονόματα) | {minutes():.1f} λεπτά")

# ------------------------------------------------------------------ 3. TF-IDF και SVD
tfidf = TfidfTransformer(sublinear_tf=True)    # (1 + ln tf) * idf, κανονικοποίηση L2
Xt = tfidf.fit_transform(Xl)
del Xl
print(f"3/5 TF-IDF έτοιμο | SVD με K={K} (θέλει αρκετή ώρα)... | {minutes():.1f} λεπτά")
svd = TruncatedSVD(n_components=K, algorithm="randomized", n_iter=5, random_state=42)
svd.fit(Xt)
del Xt
explained = float(svd.explained_variance_ratio_.sum())
print(f"    SVD έτοιμο | ποσοστό διασποράς που εξηγείται: {explained:.1%} | {minutes():.1f} λεπτά")

# ------------------------------------------------------------------ 4. προβολή ΟΛΩΝ των ομιλιών
vocab_new = {t: i for i, t in enumerate(terms)}
vec2 = CountVectorizer(vocabulary=vocab_new, token_pattern=r"\S+",
                       lowercase=False, dtype=np.float32)
n_docs = len(pd.read_parquet("data/index/meta.parquet", columns=["speech_id"]))
D = np.zeros((n_docs, K), dtype=np.float32)
for n, f in enumerate(CLEAN_FILES, 1):
    part = pd.read_parquet(f, columns=["speech_id", "text_clean"])
    Z = svd.transform(tfidf.transform(vec2.transform(part["text_clean"])))
    D[part["speech_id"].to_numpy()] = normalize(Z)       # μήκος 1: cosine = εσωτερικό γινόμενο
    print(f"4/5 προβολή: αρχείο {n}/{len(CLEAN_FILES)} | {minutes():.1f} λεπτά")

np.save(f"{OUT_DIR}/doc_vectors.npy", D)
joblib.dump({"terms": terms, "svd": svd, "tfidf": tfidf}, f"{OUT_DIR}/lsi_model.pkl")

# ------------------------------------------------------------------ 5. θέματα (λέξεις ανά συνιστώσα)
comp = svd.components_
rows = []
for k in range(K):
    order = np.argsort(comp[k])
    neg = " ".join(terms[order[:10]])
    pos = " ".join(terms[order[::-1][:10]])
    rows.append({"component": k, "variance": round(float(svd.explained_variance_ratio_[k]), 4),
                 "positive_terms": pos, "negative_terms": neg})
topics = pd.DataFrame(rows)
topics.to_csv(f"{OUT_DIR}/topics.csv", index=False, encoding="utf-8-sig")

print("\n=== ΠΡΩΤΕΣ 25 ΣΥΝΙΣΤΩΣΕΣ (θετικές λέξεις | αρνητικές λέξεις) ===")
for _, r in topics.head(25).iterrows():
    print(f"[{r['component']:>3}] +  {r['positive_terms']}")
    print(f"      -  {r['negative_terms']}")

nz = int((np.abs(D).sum(axis=1) == 0).sum())
print(f"\nΟμιλίες με μηδενικό διάνυσμα (καμία γνωστή λέξη): {nz:,} από {n_docs:,}")
print(f"ΤΕΛΟΣ. Συνολικός χρόνος: {minutes():.1f} λεπτά")