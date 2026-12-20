# Ανάκτηση Πληροφορίας: Ομιλίες Ελληνικού Κοινοβουλίου 1989-2020

Εργασία μαθήματος Ανάκτησης Πληροφορίας, χειμερινό εξάμηνο 2026-2027.
Μηχανή αναζήτησης, λέξεις-κλειδιά, ομοιότητα βουλευτών, LSI, ομαδοποίηση
και ανάλυση θεμάτων ανά κόμμα και έτος πάνω σε 1.280.918 ομιλίες.

## Εγκατάσταση

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Δεδομένα

Το dataset (Zenodo, iMEdD) δεν περιλαμβάνεται στο repo.
Κατεβάστε το CSV από https://zenodo.org/record/4311577
και τοποθετήστε το στον φάκελο `data/` (όνομα: `Greek_Parliament_Proceedings_1989_2020.csv`).

## Σειρά εκτέλεσης (από τον ριζικό φάκελο του project)

| # | Εντολή | Τι κάνει |
|---|--------|----------|
| 1 | `python src\explore.py` | Στατιστικά και δείγμα δεδομένων (προαιρετικό) |
| 2 | `python src\preprocess.py` | Καθαρισμός κειμένου, αρχεία Parquet στο `data/clean` |
| 3 | `python src\build_index.py` | Ευρετήριο BM25 στο `data/index` |
| 4 | `python src\build_speech_db.py` | Βάση SQLite με τα κείμενα |
| 5 | `python src\build_keywords.py` | Λέξεις-κλειδιά και συχνότητες ανά έτος |
| 6 | `python src\build_member_vectors.py` | Διανύσματα βουλευτών και ομοιότητες |
| 7 | `python src\build_lsi.py` | Μοντέλο LSI (SVD) και διανύσματα ομιλιών |
| 8 | `python src\make_content_mask.py` | Μάσκα ουσιαστικών ομιλιών |
| 9 | `python src\choose_k.py` | Σύγκριση τιμών K για το k-means (προαιρετικό) |
| 10 | `python src\build_clusters.py` | Ομαδοποίηση ομιλιών |
| 11 | `python src\build_topic_stats.py` | Θέματα ανά κόμμα και έτος |
| 12 | `python src\report_numbers.py` | Αριθμοί και πίνακες για την έκθεση (προαιρετικό) |
| 13 | `python src\app.py` | Web εφαρμογή στη διεύθυνση http://127.0.0.1:5000 |

## Δομή του κώδικα (φάκελος `src`)

- `text_utils.py`, `keyword_stopwords.py`, `cluster_names.py`, `topic_stats.py`: κοινές συναρτήσεις και ρυθμίσεις
- `search_engine.py`: μηχανή αναζήτησης BM25
- `app.py`: web εφαρμογή Flask, και οι σελίδες `keywords_views.py`, `similarity_views.py`, `clusters_views.py`, `topics_views.py` (πρότυπα HTML στον φάκελο `templates`)
- `test_search.py`, `test_lsi.py`, `inspect_*.py`, `check_clean.py`: έλεγχοι και διαγνωστικά