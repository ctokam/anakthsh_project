"""
test_lsi.py
Δοκιμή του χώρου LSI:
  - γράφεις ένα ερώτημα και βρίσκουμε τις ομιλίες που βρίσκονται πιο κοντά στον χώρο LSI
  - γράφεις #123 (δηλαδή το id μιας ομιλίας) και βρίσκουμε τις πιο όμοιες ομιλίες
"""
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from search_engine import get_speech
from text_utils import clean_text

model = joblib.load("data/lsi/lsi_model.pkl")
svd, tfidf, terms = model["svd"], model["tfidf"], model["terms"]
vocab_new = {t: i for i, t in enumerate(terms)}
vec = CountVectorizer(vocabulary=vocab_new, token_pattern=r"\S+", lowercase=False, dtype=np.float32)

D = np.load("data/lsi/doc_vectors.npy", mmap_mode="r")      # ομιλίες x K
meta = pd.read_parquet("data/index/meta.parquet")
is_long = np.load("data/lsi/is_content.npy")      # μόνο ουσιαστικές ομιλίες (>= 100 λέξεις, χωρίς προεδρείο)

def show(scores, top_k=5, skip=None):
    scores = np.array(scores, dtype=np.float32)
    scores[~is_long] = -1.0
    if skip is not None:
        scores[skip] = -1.0
    best = np.argpartition(-scores, top_k - 1)[:top_k]
    best = best[np.argsort(-scores[best])]
    for i in best:
        r = meta.iloc[int(i)]
        text = " ".join(get_speech(int(i)).split())
        print(f"\n  [{scores[i]:.3f}] #{int(i)} {r['member_name']} | {r['political_party']} | {r['date']}")
        print(f"      {text[:220]}...")


while True:
    q = input("\nΕρώτημα ή #id ομιλίας (Enter για έξοδο): ").strip()
    if not q:
        break
    if q.startswith("#") and q[1:].isdigit():
        i = int(q[1:])
        if not np.any(D[i]):
            print("Η ομιλία αυτή έχει μηδενικό διάνυσμα (πολύ σύντομη ή χωρίς γνωστές λέξεις). Δοκίμασε μια μεγαλύτερη.")
            continue
        print("Πιο όμοιες ομιλίες με την", i)
        show(D @ D[i], skip=i)
    else:
        X = vec.transform([clean_text(q)])
        print("Όροι του ερωτήματος που υπάρχουν στο λεξιλόγιο LSI:",
            [t for t in clean_text(q).split() if t in vocab_new])
        if X.nnz == 0:
            print("Καμία από τις λέξεις δεν υπάρχει στο λεξιλόγιο του LSI.")
            continue
        z = normalize(svd.transform(tfidf.transform(X)))[0]
        print("Ομιλίες πιο κοντά στο ερώτημα στον χώρο LSI:")
        show(D @ z)