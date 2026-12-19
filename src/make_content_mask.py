"""
make_content_mask.py
Φτιάχνει τη μάσκα "ουσιαστικές ομιλίες": >= 100 λέξεις και ΧΩΡΙΣ ρόλο προεδρείου.
Χρησιμοποιείται στην αναζήτηση LSI και στο clustering (Βήμα 8).
"""
import glob
import re

import numpy as np
import pandas as pd

MIN_WORDS = 100
CHAIR_RE = re.compile(r"προεδρ\w*\s+(?:της\s+)?βουλης|αντιπροεδρος\s*(?:\(|'|\"|\])")

files = sorted(glob.glob("data/clean/part_*.parquet"))
n_docs = len(pd.read_parquet("data/index/meta.parquet", columns=["speech_id"]))
mask = np.zeros(n_docs, dtype=bool)

for f in files:
    part = pd.read_parquet(f, columns=["speech_id", "n_words", "roles"])
    chair = part["roles"].fillna("").str.contains(CHAIR_RE)
    ok = (part["n_words"] >= MIN_WORDS) & ~chair
    mask[part.loc[ok, "speech_id"].to_numpy()] = True

np.save("data/lsi/is_content.npy", mask)
print(f"Ουσιαστικές ομιλίες: {int(mask.sum()):,} από {n_docs:,} ({mask.mean():.0%})")