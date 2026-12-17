"""
build_index.py
Χτίζει το ευρετήριο αναζήτησης (BM25) πάνω σε όλες τις ομιλίες.

Βήματα:
  1. Μετράμε πόσες φορές εμφανίζεται κάθε λέξη σε κάθε ομιλία (πίνακας tf).
  2. Μετατρέπουμε τις μετρήσεις σε βάρη BM25 (υπολογίζονται μία φορά εδώ).
  3. Αποθηκεύουμε τον πίνακα ανά στήλη (CSC): κάθε στήλη = λίστα ομιλιών μιας λέξης,
     δηλαδή αντεστραμμένο ευρετήριο.
  4. Αποθηκεύουμε μεταδεδομένα (βουλευτής, κόμμα, έτος..) για φίλτρα και εμφάνιση.
"""
import glob
import os
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

CLEAN_FILES = sorted(glob.glob("data/clean/part_*.parquet"))
OUT_DIR = "data/index"
K1 = 1.5     # κορεσμός συχνότητας όρου
B = 0.75     # κανονικοποίηση με το μήκος της ομιλίας

os.makedirs(OUT_DIR, exist_ok=True)
start = time.time()


def minutes():
    return (time.time() - start) / 60


def text_stream():
    """Δίνει ένα-ένα τα καθαρισμένα κείμενα, διαβάζοντας ένα αρχείο τη φορά."""
    for f in CLEAN_FILES:
        col = pd.read_parquet(f, columns=["text_clean"])["text_clean"]
        yield from col


print(f"Βρέθηκαν {len(CLEAN_FILES)} αρχεία στο data/clean")

# ---------------------------------------------------------------- 1. μέτρηση
print("1/4 Μέτρηση λέξεων ανά ομιλία (θέλει λίγη υπομονή)...")
vectorizer = CountVectorizer(
    token_pattern=r"\S+",   # οι λέξεις είναι ήδη χωρισμένες με κενό
    lowercase=False,        # έχουν ήδη γίνει πεζά
    min_df=2,               # πετάμε λέξεις που εμφανίζονται σε μία μόνο ομιλία
    dtype=np.float32,
)
tf = vectorizer.fit_transform(text_stream()).tocsr()
n_docs, n_terms = tf.shape
print(f"    ομιλίες: {n_docs:,} | λέξεις στο λεξιλόγιο: {n_terms:,} | "
      f"μη μηδενικές τιμές: {tf.nnz:,} | {minutes():.1f} λεπτά")

# ---------------------------------------------------------------- 2. BM25
print("2/4 Υπολογισμός βαρών BM25...")
df = np.bincount(tf.indices, minlength=n_terms)             # σε πόσες ομιλίες υπάρχει κάθε λέξη
idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
doc_len = np.asarray(tf.sum(axis=1), dtype=np.float32).ravel()   # λέξεις ανά ομιλία
avg_len = float(doc_len.mean())

# Για κάθε μη μηδενική τιμή του πίνακα χρειαζόμαστε το μήκος της ομιλίας της
len_per_entry = np.repeat(doc_len, np.diff(tf.indptr))
freq = tf.data
tf.data = (idf[tf.indices] * freq * (K1 + 1)
           / (freq + K1 * (1 - B + B * len_per_entry / avg_len))).astype(np.float32)
del len_per_entry, freq
print(f"    μέσο μήκος ομιλίας: {avg_len:.1f} λέξεις | {minutes():.1f} λεπτά")

# ---------------------------------------------------------------- 3. αποθήκευση
print("3/4 Αποθήκευση ευρετηρίου...")
W = tf.tocsc()                                   # αποθήκευση ανά στήλη = αντεστραμμένο ευρετήριο
sp.save_npz(f"{OUT_DIR}/bm25_csc.npz", W, compressed=False)
joblib.dump(vectorizer.vocabulary_, f"{OUT_DIR}/vocab.pkl")

# ---------------------------------------------------------------- 4. μεταδεδομένα
print("4/4 Αποθήκευση μεταδεδομένων...")
meta_cols = ["speech_id", "member_name", "political_party", "date",
             "year", "n_words", "is_long"]
meta = pd.concat([pd.read_parquet(f, columns=meta_cols) for f in CLEAN_FILES],
                 ignore_index=True)
# Η γραμμή i του πίνακα πρέπει να αντιστοιχεί στην ομιλία με speech_id = i
assert len(meta) == n_docs
assert (meta["speech_id"].to_numpy() == np.arange(n_docs)).all()
meta.to_parquet(f"{OUT_DIR}/meta.parquet", index=False)

print("\n=== ΤΕΛΟΣ ===")
for name in ["bm25_csc.npz", "vocab.pkl", "meta.parquet"]:
    size = os.path.getsize(f"{OUT_DIR}/{name}") / 1e6
    print(f"{name}: {size:,.0f} MB")
print(f"Συνολικός χρόνος: {minutes():.1f} λεπτά")