"""
inspect_roles.py
Δείχνει ποιοι ρόλοι (στήλη roles) εμφανίζονται στις μεγάλες ομιλίες
και ποιοι ρόλοι έχουν τρεις συγκεκριμένοι βουλευτές.
"""
import glob
import re
from collections import Counter

import pandas as pd

FILES = sorted(glob.glob("data/clean/part_*.parquet"))
MEMBERS = [
    "βαρεμενος βασιλειου γεωργιος",
    "χριστοδουλοπουλου ζαχαρια αναστασια",
    "κακλαμανης χρηστου αποστολος",
]


def split_roles(text):
    """Από το κείμενο ['ρόλος(ημ/νίες)', ...] βγάζει τη λίστα ρόλων χωρίς τις ημερομηνίες."""
    roles = []
    for r in re.findall(r"'([^']+)'", text or ""):
        roles.append(re.sub(r"\s*\([^)]*\)\s*$", "", r).strip())
    return roles


overall = Counter()
by_member = {m: Counter() for m in MEMBERS}
n_speeches = {m: 0 for m in MEMBERS}
total = 0

for f in FILES:
    df = pd.read_parquet(f, columns=["member_name", "roles", "is_long"])
    df = df[df["is_long"]]
    total += len(df)
    for name, roles in zip(df["member_name"], df["roles"]):
        rs = split_roles(roles)
        overall.update(set(rs))                  # κάθε ομιλία μετράει μία φορά ανά ρόλο
        if name in by_member:
            n_speeches[name] += 1
            by_member[name].update(set(rs) if rs else {"(χωρίς ρόλο)"})

print(f"Μεγάλες ομιλίες: {total:,}\n")
print("=== ΟΙ 40 ΣΥΧΝΟΤΕΡΟΙ ΡΟΛΟΙ (πόσες ομιλίες) ===")
for role, c in overall.most_common(40):
    print(f"{c:>8,}  {role}")

for m in MEMBERS:
    print(f"\n=== {m} ({n_speeches[m]:,} μεγάλες ομιλίες) ===")
    for role, c in by_member[m].most_common(8):
        print(f"{c:>8,}  {role}")