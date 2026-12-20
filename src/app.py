"""
app.py
Web εφαρμογή αναζήτησης (Flask) για τις ομιλίες της Βουλής.
Τρέχει με:  python src\\app.py   (από τον φάκελο του project)
"""
import math
import re
import time

from flask import Flask, abort, render_template, request
from markupsafe import Markup, escape

from search_engine import SearchEngine, get_speech
from text_utils import clean_text, normalize_token

# Τα templates βρίσκονται στον φάκελο templates/ της ρίζας του project
app = Flask(__name__, template_folder="../templates")

print("Φόρτωση ευρετηρίου, περίμενε λίγα δευτερόλεπτα...")
engine = SearchEngine()
print(f"Έτοιμο: {engine.n_docs:,} ομιλίες.")

PARTIES = sorted(c for c in engine.party_cats if c != "unknown")
_years = engine.year[engine.year > 0]
YEAR_MIN, YEAR_MAX = int(_years.min()), int(_years.max())

PER_PAGE = 10
MAX_PAGES = 50      # δείχνουμε μέχρι τα top 500 αποτελέσματα

# Λέξη στο αρχικό κείμενο (ελληνικά ή λατινικά γράμματα, με τόνους)
WORD_RE = re.compile(r"[A-Za-z\u0390-\u03ce]+")


def highlight(text, terms):
    """Επιστρέφει το κείμενο με <mark> γύρω από τις λέξεις που ταιριάζουν με τους όρους."""
    out, last = [], 0
    for m in WORD_RE.finditer(text):
        out.append(escape(text[last:m.start()]))
        word = m.group(0)
        if normalize_token(word.lower()) in terms:
            out.append(Markup("<mark>") + escape(word) + Markup("</mark>"))
        else:
            out.append(escape(word))
        last = m.end()
    out.append(escape(text[last:]))
    return Markup("").join(out)


def make_snippet(text, terms, width=320):
    """Αποσπάσμα γύρω από την πρώτη λέξη που ταιριάζει, με επισήμανση."""
    text = " ".join(text.split())
    first = None
    for m in WORD_RE.finditer(text):
        if normalize_token(m.group(0).lower()) in terms:
            first = m.start()
            break
    start = 0 if first is None else max(0, first - 120)
    piece = text[start:start + width]
    prefix = Markup("… ") if start > 0 else Markup("")
    suffix = Markup(" …") if start + width < len(text) else Markup("")
    return prefix + highlight(piece, terms) + suffix


def display_name(name):
    return "(χωρίς όνομα βουλευτή)" if name == "unknown" else str(name).title()


@app.route("/")
def index():
    args = request.args

    def to_int(name):
        value = args.get(name, "").strip()
        return int(value) if value.isdigit() else None

    q = args.get("q", "").strip()
    year_from, year_to = to_int("year_from"), to_int("year_to")
    party = args.get("party", "").strip()
    member = args.get("member", "").strip()
    # Στην πρώτη επίσκεψη (χωρίς αναζήτηση) το φίλτρο "μόνο μεγάλες" είναι τσεκαρισμένο
    only_long = (args.get("only_long") == "1") if "q" in args else True
    page = min(max(1, to_int("page") or 1), MAX_PAGES)

    base_args = {"q": q}
    if year_from: base_args["year_from"] = year_from
    if year_to: base_args["year_to"] = year_to
    if party: base_args["party"] = party
    if member: base_args["member"] = member
    if only_long: base_args["only_long"] = "1"

    out, elapsed_ms, total_pages = None, 0.0, 0
    if q:
        t0 = time.time()
        out = engine.search(q, top_k=PER_PAGE, page=page, year_from=year_from,
                            year_to=year_to, party=party or None,
                            member=member or None, only_long=only_long)
        terms = set(out["terms"])
        for r in out["results"]:
            r["snippet_html"] = make_snippet(r["text"], terms)
            r["member_display"] = display_name(r["member"])
        elapsed_ms = (time.time() - t0) * 1000
        total_pages = min(MAX_PAGES, math.ceil(out["total"] / PER_PAGE))

    return render_template(
        "index.html", q=q, out=out, elapsed_ms=elapsed_ms, page=page,
        total_pages=total_pages, base_args=base_args, parties=PARTIES,
        year_min=YEAR_MIN, year_max=YEAR_MAX, year_from=year_from, year_to=year_to,
        party=party, member=member, only_long=only_long,
    )


@app.route("/speech/<int:speech_id>")
def speech(speech_id):
    if speech_id < 0 or speech_id >= engine.n_docs:
        abort(404)
    row = engine.meta.iloc[speech_id]
    terms = set(clean_text(request.args.get("q", "")).split())
    text = get_speech(speech_id).strip()
    return render_template(
        "speech.html", speech_id=speech_id, member_display=display_name(row["member_name"]),
        party=row["political_party"], date=row["date"], n_words=int(row["n_words"]),
        period=row.get("parliamentary_period", ""), session=row.get("parliamentary_session", ""),
        sitting=row.get("parliamentary_sitting", ""), text_html=highlight(text, terms),
    )
# Σελίδες λέξεων-κλειδιών (Βήμα 5)
from keywords_views import register_keywords
register_keywords(app, engine)
# Σελίδες τάσεων (Βήμα 6)
from similarity_views import register_similarity
register_similarity(app)
# Θεματικές ομάδες (Βήμα 8)
from clusters_views import register_clusters
register_clusters(app, engine)
# Θέματα ανά κόμμα και έτος (Βήμα 9)
from topics_views import register_topics
register_topics(app)

if __name__ == "__main__":
    # use_reloader=False: αλλιώς το Flask θα φόρτωνε το ευρετήριο 2 φορές (διπλή μνήμη)
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)