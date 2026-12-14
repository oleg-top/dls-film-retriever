import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"
SEED = 20260605
TOP_K = 100
FILENAME = "wiki_movie_plots_deduped.csv"
CSV_SHA256 = "e5450142ff22420ec2229ab1ee5a567e771f001fc04ac9d7960b533c88e5993c"
SEARCH_FIELDS = ("title", "cast", "director", "genre", "year", "origin", "plot")


@dataclass(frozen=True, slots=True)
class Movie:
    title: str
    cast: str
    director: str
    genre: str
    year: str
    origin: str
    plot: str
    url: str

    def text(self, field="all"):
        if field == "all":
            return " ".join(filter(None, (self.title, self.year, self.origin, self.genre,
                                          self.director, self.cast, self.plot)))
        return getattr(self, field)


def clean(value):
    value = value.strip()
    return "" if value.casefold() == "unknown" else value


def load_movies():
    candidates = [ROOT / "data" / FILENAME, ROOT.parent / FILENAME]
    if os.environ.get("MOVIE_CSV"):
        candidates = [Path(os.environ["MOVIE_CSV"])]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Extract {FILENAME} into {ROOT / 'data'} or set MOVIE_CSV.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CSV_SHA256:
            raise ValueError("CSV checksum differs from the judged corpus. Check the dataset version.")
    movies, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["Wiki Page"], row["Title"].casefold().strip(), row["Release Year"]
            if key in seen:
                continue
            seen.add(key)
            movies.append(Movie(clean(row["Title"]), clean(row["Cast"]), clean(row["Director"]),
                                clean(row["Genre"]), clean(row["Release Year"]),
                                clean(row["Origin/Ethnicity"]), re.sub(r"\[\d+\]", "", clean(row["Plot"])),
                                clean(row["Wiki Page"])))
    return movies


def load_queries():
    with (ROOT / "data/queries.tsv").open(encoding="utf-8", newline="") as stream:
        return {r["qid"]: r["query"] for r in csv.DictReader(stream, delimiter="\t")}


def load_qrels():
    qrels = {qid: {} for qid in load_queries()}
    with (ROOT / "data/qrels.tsv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            doc, grade = int(r["doc_id"]), int(r["grade"])
            rels = qrels[r["qid"]]
            if doc in rels or grade not in (0, 1, 2):
                raise ValueError(f"Invalid judgment: {r}")
            rels[doc] = grade
    return qrels


def save_runs(filename, runs):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / filename).write_text(json.dumps(runs, separators=(",", ":")), encoding="utf-8")


def load_runs(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))
