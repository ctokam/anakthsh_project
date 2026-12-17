"""
preprocess.py
Διαβάζει το αρχικό CSV σε κομμάτια, το καθαρίζει και αποθηκεύει
το αποτέλεσμα σε αρχεία Parquet στον φάκελο data/clean/.
Προσθέτει τις στήλες: speech_id, date, year, n_words, is_long,
text_clean (επεξεργασμένο κείμενο), n_tokens.
"""
import os
import time

import pandas as pd

from text_utils import clean_text, normalize_token

FILE = "data/Greek_Parliament_Proceedings_1989_2020.csv"
OUT_DIR = "data/clean"
CHUNK = 50_000      # γραμμές ανά κομμάτι
MIN_WORDS = 20      # κάτω από αυτό το όριο η ομιλία θεωρείται "μικρή"

KEEP_COLS = [
    "speech_id", "member_name", "political_party", "member_gender",
    "member_region", "government", "roles",
    "date", "year", "parliamentary_period", "parliamentary_session",
    "parliamentary_sitting", "n_words", "is_long", "n_tokens",
    "speech", "text_clean",
]

os.makedirs(OUT_DIR, exist_ok=True)

start = time.time()
next_id = 0
total_long = 0
total_tokens = 0
bad_dates = 0

reader = pd.read_csv(FILE, chunksize=CHUNK, encoding="utf-8")
for i, chunk in enumerate(reader):
    # 1. Μοναδικό id για κάθε ομιλία
    chunk["speech_id"] = range(next_id, next_id + len(chunk))
    next_id += len(chunk)

    # 2. Κενά: τα γεμίζουμε με σταθερές τιμές
    for col in ["member_name", "political_party", "member_gender"]:
        chunk[col] = chunk[col].fillna("unknown")
    for col in ["member_region", "government", "roles"]:
        chunk[col] = chunk[col].fillna("")
    chunk["speech"] = chunk["speech"].fillna("")

    # 3. Ημερομηνία (μορφή ηη/μμ/εεεε) και έτος
    dates = pd.to_datetime(chunk["sitting_date"], format="%d/%m/%Y", errors="coerce")
    bad_dates += int(dates.isna().sum())
    chunk["date"] = dates.dt.strftime("%Y-%m-%d")
    chunk["year"] = dates.dt.year.astype("Int16")

    # 4. Μήκος σε λέξεις (στο αρχικό κείμενο) και σήμανση μεγάλων ομιλιών
    chunk["n_words"] = chunk["speech"].str.split().str.len()
    chunk["is_long"] = chunk["n_words"] >= MIN_WORDS
    total_long += int(chunk["is_long"].sum())

    # 5. Καθαρισμός κειμένου (πεζά, λήμματα, χωρίς τόνους και stopwords)
    chunk["text_clean"] = chunk["speech"].map(clean_text)
    chunk["n_tokens"] = chunk["text_clean"].str.split().str.len()
    total_tokens += int(chunk["n_tokens"].sum())

    # 6. Αποθήκευση σε Parquet
    chunk[KEEP_COLS].to_parquet(f"{OUT_DIR}/part_{i:03d}.parquet", index=False)

    elapsed = (time.time() - start) / 60
    vocab = normalize_token.cache_info().currsize
    print(f"chunk {i:03d} | γραμμές: {next_id:,} | {elapsed:.1f} λεπτά | "
          f"διαφορετικές λέξεις στην cache: {vocab:,}")

print("\n=== ΤΕΛΟΣ ===")
print("Σύνολο ομιλιών:", f"{next_id:,}")
print(f"Μεγάλες ομιλίες (>= {MIN_WORDS} λέξεις):", f"{total_long:,}")
print("Σύνολο λέξεων μετά τον καθαρισμό:", f"{total_tokens:,}")
print("Ημερομηνίες που δεν διαβάστηκαν:", bad_dates)
print(f"Συνολικός χρόνος: {(time.time() - start) / 60:.1f} λεπτά")