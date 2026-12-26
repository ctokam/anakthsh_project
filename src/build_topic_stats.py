"""
build_topic_stats.py
Βήμα 9: μετράει πόσες ουσιαστικές ομιλίες έχει κάθε κόμμα σε κάθε θεματική ομάδα και κάθε έτος.
Αποθηκεύει data/topics/counts.npy (έτος x κόμμα x θέμα) και data/topics/meta.json.
Εκτυπώνει τα πιο χαρακτηριστικά θέματα κάθε κόμματος (για την έκθεση).
"""
import json
import os

import numpy as np
import pandas as pd

from cluster_names import NAMES, NON_TOPIC
from text_utils import strip_accents
from topic_stats import lift_z
import unicodedata

OUT = "data/topics"
MIN_PARTY_TOTAL = 500          # ελάχιστες ουσιαστικές ομιλίες για να συμμετέχει ένα κόμμα
EXCLUDE = {"unknown", "βουλη", "εξωκοινοβουλευτικοσ"}

# Σύντομα ονόματα κομμάτων. Τα κλειδιά κανονικοποιούνται (χωρίς τόνους, ς -> σ).
_SHORT = {
    "νεα δημοκρατια": "ΝΔ",
    "πανελληνιο σοσιαλιστικο κινημα": "ΠΑΣΟΚ",
    "συνασπισμος ριζοσπαστικης αριστερας": "ΣΥΡΙΖΑ",
    "κομμουνιστικο κομμα ελλαδας": "ΚΚΕ",
    "συνασπισμος της αριστερας των κινηματων και της οικολογιας": "ΣΥΝ",
    "δημοκρατικη συμπαραταξη (πανελληνιο σοσιαλιστικο κινημα - δημοκρατικη αριστερα)": "Δημοκρατική Συμπαράταξη",
    "λαικος ορθοδοξος συναγερμος": "ΛΑΟΣ",
    "ανεξαρτητοι ελληνες - πανος καμμενος": "ΑΝΕΛ",
    "ανεξαρτητοι ελληνες εθνικη πατριωτικη δημοκρατικη συμμαχια": "ΑΝΕΛ",
    "λαικος συνδεσμος - χρυση αυγη": "Χρυσή Αυγή",
    "το ποταμι": "Ποτάμι",
    "ενωση κεντρωων": "Ένωση Κεντρώων",
    "δημοκρατικο κοινωνικο κινημα": "ΔΗΚΚΙ",
    "μετωπο ευρωπαικης ρεαλιστικης ανυπακοης (μερα25)": "ΜέΡΑ25",
    "ελληνικη λυση - κυριακος βελοπουλος": "Ελληνική Λύση", "δημοκρατικη αριστερα": "ΔΗΜΑΡ",
    "κινημα αλλαγης": "ΚΙΝΑΛ",
    "πολιτικη ανοιξη": "Πολιτική Άνοιξη",
}
SHORT = {strip_accents(k.lower()): v for k, v in _SHORT.items()}

# Λατινικά γράμματα που μοιάζουν με ελληνικά (προβλήματα κωδικοποίησης στα δεδομένα)
_LOOKALIKE = str.maketrans("aoeikmnptxyvuh", "αοεικμνρτχυνυη")


def _letters_only(name):
    """Μόνο τα γράμματα, πεζά, χωρίς τόνους, με τα λατινικά ομοιώματα μετατραμμένα σε ελληνικά."""
    text = strip_accents(str(name).lower()).translate(_LOOKALIKE)
    return "".join(ch for ch in text if unicodedata.category(ch).startswith("L"))


def party_group(name):
    """Επιστρέφει το σύντομο όνομα του κόμματος, ή None αν δεν πρέπει να μετρηθεί."""
    letters = _letters_only(name)
    if letters in {_letters_only(e) for e in EXCLUDE} or "εκτοσκομματοσ" in letters:
        return None
    if letters.startswith("ανεξαρτητοι") and "ελληνεσ" not in letters:   # ανεξάρτητοι (εκτός κόμματος)
        return None
    norm = " ".join(strip_accents(str(name).lower()).split())
    return SHORT.get(norm, str(name))


os.makedirs(OUT, exist_ok=True)

labels = np.load("data/lsi/cluster_labels.npy")
content = np.load("data/lsi/is_content.npy")
meta = pd.read_parquet("data/index/meta.parquet", columns=["political_party", "year"])
year = meta["year"].fillna(0).astype(int).to_numpy()
party_s = meta["political_party"].astype(str)
K = int(labels.max()) + 1

mapping = {u: party_group(u) for u in party_s.unique()}
print("Αποκλείστηκαν:", sorted(u for u, g in mapping.items() if g is None))
for u in party_s.unique():
    odd = [(c, hex(ord(c))) for c in u if not (0x370 <= ord(c) <= 0x3ff or 0x1f00 <= ord(c) <= 0x1fff or c in " -()")]
    if odd:
        print("Ασυνήθιστοι χαρακτήρες:", repr(u), odd)
grp = party_s.map(mapping)

sel = content & (labels >= 0) & (year > 0) & grp.notna().to_numpy()
totals = grp[sel].value_counts()
parties = [p for p in totals.index if totals[p] >= MIN_PARTY_TOTAL]
sel &= grp.isin(parties).to_numpy()

years = sorted(set(year[sel].tolist()))
yi = np.searchsorted(years, year[sel])
pidx = {p: i for i, p in enumerate(parties)}
pi = grp[sel].map(pidx).to_numpy().astype(int)
ti = labels[sel].astype(int)

counts = np.zeros((len(years), len(parties), K), dtype=np.int32)
np.add.at(counts, (yi, pi, ti), 1)

np.save(f"{OUT}/counts.npy", counts)
with open(f"{OUT}/meta.json", "w", encoding="utf-8") as fh:
    json.dump({"years": years, "parties": parties, "k": K}, fh, ensure_ascii=False)

print(f"Ουσιαστικές ομιλίες που μετράνε: {int(counts.sum()):,}")
print(f"Έτη: {years[0]}-{years[-1]} ({len(years)} έτη με δεδομένα)")
print("Κόμματα (ουσιαστικές ομιλίες):")
for i, p in enumerate(parties):
    print(f"   {p}: {int(counts[:, i, :].sum()):,}")


def topic_name(k):
    return NAMES.get(k, f"Ομάδα {k}")


def top_topics(C, i, n_top=3):
    lift, z, n_p = lift_z(C)
    ok = [(lift[i, k], k) for k in range(K)
        if k not in NON_TOPIC and C[i, k] >= 30 and z[i, k] >= 3 and n_p[i] >= 1000]
    ok.sort(reverse=True)
    return [f"{topic_name(k)} (x{l:.1f})" for l, k in ok[:n_top]], int(n_p[i])


eras = [(1989, 2000), (2001, 2009), (2010, 2020)]
ya = np.array(years)
print("\n=== ΤΑ ΠΙΟ ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ ΘΕΜΑΤΑ ΚΑΘΕ ΚΟΜΜΑΤΟΣ ===")
print("(x = πόσες φορές μεγαλύτερο το ποσοστό του κόμματος στο θέμα σε σχέση με τα υπόλοιπα)")
for i, p in enumerate(parties):
    if counts[:, i, :].sum() < 2000:
        continue
    print(f"\n{p}")
    topics, n = top_topics(counts.sum(axis=0), i)
    print(f"   όλη η περίοδος ({n:,} ομιλίες): " + "; ".join(topics))
    for a, b in eras:
        C = counts[(ya >= a) & (ya <= b)].sum(axis=0)
        topics, n = top_topics(C, i)
        if topics:
            print(f"   {a}-{b} ({n:,} ομιλίες): " + "; ".join(topics))