"""
report_numbers.py
Συγκεντρώνει τους αριθμούς και τους πίνακες που χρειάζονται για την τεχνική έκθεση.
Γράφει τα αποτελέσματα στον φάκελο report/ (numbers.txt και αρχεία CSV).
"""
import glob
import os
import shutil

import joblib
import numpy as np
import pandas as pd

from cluster_names import NAMES
from topic_stats import lift_z, load_stats

OUT = "report"
os.makedirs(OUT, exist_ok=True)
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def size_mb(path):
    return os.path.getsize(path) / 1e6


def dir_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e9


# ------------------------------------------------------------------ 1. δεδομένα
meta = pd.read_parquet("data/index/meta.parquet")
n = len(meta)
known = meta["member_name"] != "unknown"
say("=== 1. ΔΕΔΟΜΕΝΑ ===")
say(f"Ομιλίες: {n:,}")
say(f"Περίοδος: {meta['date'].min()} έως {meta['date'].max()}")
say(f"Μέσο μήκος ομιλίας: {meta['n_words'].mean():.1f} λέξεις | διάμεσος: {meta['n_words'].median():.0f} | "
    f"μέγιστο: {int(meta['n_words'].max()):,}")
say(f"Ομιλίες με λιγότερες από 20 λέξεις: {int((~meta['is_long']).sum()):,} ({(~meta['is_long']).mean():.0%})")
say(f"Ομιλίες χωρίς όνομα βουλευτή: {int((~known).sum()):,} ({(~known).mean():.1%})")
say(f"Μοναδικοί βουλευτές: {meta.loc[known, 'member_name'].nunique():,}")
say(f"Μοναδικές τιμές κόμματος: {meta['political_party'].nunique():,}")
meta.groupby("year").size().rename("speeches").to_csv(f"{OUT}/speeches_per_year.csv", encoding="utf-8-sig")

# ------------------------------------------------------------------ 2. προεπεξεργασία και ευρετήριο
tokens = 0
for f in sorted(glob.glob("data/clean/part_*.parquet")):
    tokens += int(pd.read_parquet(f, columns=["n_tokens"])["n_tokens"].sum())
vocab = joblib.load("data/index/vocab.pkl")
say("\n=== 2. ΠΡΟΕΠΕΞΕΡΓΑΣΙΑ ΚΑΙ ΕΥΡΕΤΗΡΙΟ ===")
say(f"Λέξεις (tokens) μετά την προεπεξεργασία: {tokens:,}")
say(f"Λεξιλόγιο ευρετηρίου (λέξεις σε τουλάχιστον 2 ομιλίες): {len(vocab):,}")
say(f"Μέγεθος ευρετηρίου BM25: {size_mb('data/index/bm25_csc.npz'):,.0f} MB | "
    f"βάση κειμένων SQLite: {size_mb('data/index/speeches.db') / 1000:.2f} GB")

# ------------------------------------------------------------------ 3. λέξεις-κλειδιά
for name in ["party", "year"]:
    shutil.copy(f"data/keywords/keywords_{name}.csv", f"{OUT}/keywords_{name}.csv")
say("\n=== 3. ΛΕΞΕΙΣ-ΚΛΕΙΔΙΑ ===")
say("Αντιγράφηκαν τα keywords_party.csv και keywords_year.csv στον φάκελο report.")

# ------------------------------------------------------------------ 4. ομοιότητα βουλευτών
info = pd.read_csv("data/members/member_info.csv", encoding="utf-8-sig")
pairs = pd.read_csv("data/members/top_pairs.csv", encoding="utf-8-sig")
m = len(info)
say("\n=== 4. ΟΜΟΙΟΤΗΤΑ ΒΟΥΛΕΥΤΩΝ ===")
say(f"Βουλευτές στη σύγκριση: {m:,} | ζεύγη: {m * (m - 1) // 2:,}")
for top in (20, 50, 200):
    same = (pairs["party_a"] == pairs["party_b"]).head(top).mean()
    say(f"Top-{top} ζεύγη του ίδιου κόμματος: {same:.0%}")
pairs.head(20).to_csv(f"{OUT}/top20_member_pairs.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 5. LSI
model = joblib.load("data/lsi/lsi_model.pkl")
svd = model["svd"]
D = np.load("data/lsi/doc_vectors.npy", mmap_mode="r")
content = np.load("data/lsi/is_content.npy")
zero = 0
for s in range(0, D.shape[0], 200_000):
    zero += int((~np.asarray(D[s:s + 200_000]).any(axis=1)).sum())
say("\n=== 5. LSI ===")
say(f"Συνιστώσες (K): {svd.n_components} | διασπορά που εξηγείται: {svd.explained_variance_ratio_.sum():.1%}")
say(f"Λεξιλόγιο LSI: {len(model['terms']):,} λέξεις")
say(f"Ουσιαστικές ομιλίες: {int(content.sum()):,} ({content.mean():.0%}) | "
    f"ομιλίες με μηδενικό διάνυσμα: {zero:,} ({zero / D.shape[0]:.0%})")
pd.read_csv("data/lsi/topics.csv", encoding="utf-8-sig").head(25).to_csv(
    f"{OUT}/lsi_components_25.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 6. ομάδες
cl = pd.read_csv("data/lsi/clusters.csv", encoding="utf-8-sig")
cl["name"] = cl["cluster"].map(lambda c: NAMES.get(int(c), ""))
cl = cl.sort_values("n_content", ascending=False)
cl[["cluster", "name", "n_content", "n_all", "median_year", "top_parties", "terms"]].to_csv(
    f"{OUT}/clusters_table.csv", index=False, encoding="utf-8-sig")
say("\n=== 6. ΟΜΑΔΕΣ (k-means) ===")
say(f"Ομάδες: {len(cl)} | μέγεθος μεγαλύτερης: {int(cl['n_content'].max()):,} | "
    f"μικρότερης: {int(cl['n_content'].min()):,} (ουσιαστικές ομιλίες)")

# ------------------------------------------------------------------ 7. θέματα ανά κόμμα
st = load_stats()
C_all = st["counts"].sum(axis=0)
lift, z, n_p = lift_z(C_all)
rows = []
for i, party in enumerate(st["parties"]):
    for k in range(st["k"]):
        rows.append({"party": party, "topic": NAMES.get(k, f"Ομάδα {k}"),
                     "speeches": int(C_all[i, k]),
                     "share_pct": round(100 * C_all[i, k] / max(n_p[i], 1), 2),
                     "lift": round(float(lift[i, k]), 2), "z": round(float(z[i, k]), 1)})
pd.DataFrame(rows).to_csv(f"{OUT}/topic_party_table.csv", index=False, encoding="utf-8-sig")
say("\n=== 7. ΘΕΜΑΤΑ ΑΝΑ ΚΟΜΜΑ ===")
say(f"Ουσιαστικές ομιλίες: {int(C_all.sum()):,} | κόμματα: {len(st['parties'])} | "
    f"έτη: {int(st['years'][0])}-{int(st['years'][-1])}")

# ------------------------------------------------------------------ 8. χώρος στον δίσκο
say("\n=== 8. ΜΕΓΕΘΗ ΑΡΧΕΙΩΝ ΣΤΟΝ ΔΙΣΚΟ ===")
for d in ["data/clean", "data/index", "data/keywords", "data/members", "data/lsi", "data/topics"]:
    if os.path.isdir(d):
        say(f"{d}: {dir_gb(d):.2f} GB")

with open(f"{OUT}/numbers.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print(f"\nΤα αποτελέσματα αποθηκεύτηκαν στον φάκελο {OUT}/")