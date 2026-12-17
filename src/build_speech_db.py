"""
build_speech_db.py
Αποθηκεύει τα αρχικά κείμενα των ομιλιών σε βάση SQLite,
ώστε να διαβάζουμε οποιαδήποτε ομιλία αμέσως από το id της.
"""
import glob
import os
import sqlite3
import time

import pandas as pd

FILES = sorted(glob.glob("data/clean/part_*.parquet"))
DB = "data/index/speeches.db"

os.makedirs("data/index", exist_ok=True)
if os.path.exists(DB):
    os.remove(DB)

start = time.time()
con = sqlite3.connect(DB)
con.execute("CREATE TABLE speeches (speech_id INTEGER PRIMARY KEY, speech TEXT)")

for n, f in enumerate(FILES, 1):
    df = pd.read_parquet(f, columns=["speech_id", "speech"])
    con.executemany(
        "INSERT INTO speeches VALUES (?, ?)",
        zip(df["speech_id"].astype(int).tolist(), df["speech"].tolist()),
    )
    con.commit()
    print(f"{n}/{len(FILES)} αρχεία | {(time.time() - start) / 60:.1f} λεπτά")

con.close()
print(f"\nΤΕΛΟΣ. Μέγεθος βάσης: {os.path.getsize(DB) / 1e9:.2f} GB")