import argparse

from movie_search.ann import ANNIndex
from movie_search.bm25 import BM25
from movie_search.data import CACHE, SEARCH_FIELDS, TOP_K, load_movies
from movie_search.fusion import field_candidates, rrf
from movie_search.neural import Encoder, movie_vectors
from movie_search.rerank import rerank_all


def build_search(mode, movies):
    if mode == 'bm25':
        index = BM25(m.text() for m in movies)
        return lambda text: list(index.search(text))

    fields = {f: BM25(m.text(f) for m in movies) for f in SEARCH_FIELDS}
    bi = Encoder()
    ce = Encoder(cross=True)
    path = CACHE / 'ann.npz'
    if path.is_file():
        ann = ANNIndex.load(path)
    else:
        ann = ANNIndex.build(movie_vectors(movies, bi))
        ann.save(path)

    def search(text):
        lexical = field_candidates(fields, text)['BM25 fields weighted']
        semantic, _ = ann.search('IVF-PQ', bi.encode([text])[0], nprobe=8)
        return rerank_all(ce, text, rrf([lexical, semantic]), movies)

    return search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', nargs='?')
    parser.add_argument('--mode', choices=['bm25', 'final'], default='final')
    parser.add_argument('-k', type=int, default=5, choices=range(1, TOP_K + 1), metavar='1..100')
    args = parser.parse_args()

    movies = load_movies()
    search = build_search(args.mode, movies)

    def show(query):
        ids = search(query) if query.strip() else []
        if not ids:
            print('no matching films')
        for rank, doc in enumerate(ids[: args.k], 1):
            film = movies[doc]
            print(f'{rank:2}. {film.title} ({film.year})\t{film.director}\tdoc {doc}\n    {film.url}')

    if args.query is not None:
        show(args.query)
    else:
        while True:
            try:
                query = input('enter query (press Enter to exit) > ').strip()
            except EOFError:
                break

            if not query:
                break
            show(query)


if __name__ == '__main__':
    main()
