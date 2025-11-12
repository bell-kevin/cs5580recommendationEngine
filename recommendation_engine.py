"""Command-line movie recommendation engine using KNN similarity.

This script satisfies the assignment requirements described in ``README.md``.
It loads movie metadata from ``movies.csv`` and ``movies_description.csv`` and
offers an interactive console application that supports:

* Displaying 10 random movies when the program starts.
* Searching for movies by title keywords or release year.
* Allowing the user to select movies and showing the running list of
  selections.
* Recommending movies after each selection using a simple K-nearest-neighbour
  (KNN) approach that uses title words, release year, genres and description
  tokens to compute similarity.
* Displaying the IMDB rating and poster URL alongside every movie listing in
  the interface (extra credit requirement).

Usage::

    python recommendation_engine.py

The interface supports the following commands::

    help                     Show available commands.
    search <text>            Search movies whose title contains ``text``.
    search year <year>       Search movies released in ``year``.
    select <movie id>        Add a movie to the selection list.
    selected                 Show currently selected movies.
    clear                    Clear search results and show recommendations.
    recommend                Show current recommendations again.
    exit                     Quit the program.

The application never writes to disk and operates entirely in memory, which
keeps it compatible with sandboxed execution environments.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Data structures


@dataclass(frozen=True)
class Movie:
    """Container for movie metadata used by the recommender."""

    movie_id: int
    title: str
    year: Optional[int]
    genres: Tuple[str, ...]
    imdb_id: Optional[str]
    overview: str


@dataclass(frozen=True)
class ImdbMetadata:
    """Metadata fetched from OMDb/IMDB for display purposes."""

    rating: Optional[str]
    poster_url: Optional[str]


class ImdbClient:
    """Fetch IMDB details such as rating and poster with basic caching."""

    API_URL = "https://www.omdbapi.com/"

    def __init__(self, api_key: Optional[str] = None):
        # ``trilogy`` is a commonly available demo key for the OMDb API. Users
        # can override it via the ``OMDB_API_KEY`` environment variable.
        self._api_key = api_key or os.environ.get("OMDB_API_KEY", "trilogy")
        self._cache: Dict[str, ImdbMetadata] = {}

    def fetch(self, imdb_id: Optional[str]) -> ImdbMetadata:
        if not imdb_id:
            return ImdbMetadata(rating=None, poster_url=None)
        if imdb_id in self._cache:
            return self._cache[imdb_id]

        query = urllib.parse.urlencode({"i": imdb_id, "apikey": self._api_key})
        url = f"{self.API_URL}?{query}"

        rating_value: Optional[str] = None
        poster_value: Optional[str] = None
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                payload = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            payload = None

        if isinstance(payload, dict) and payload.get("Response") == "True":
            rating = payload.get("imdbRating")
            if rating and rating.upper() != "N/A":
                rating_value = rating
            poster = payload.get("Poster")
            if poster and poster.upper() != "N/A":
                poster_value = poster

        metadata = ImdbMetadata(rating=rating_value, poster_url=poster_value)
        self._cache[imdb_id] = metadata
        return metadata


# ---------------------------------------------------------------------------
# Utility functions


TITLE_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")


def parse_year_from_title(title: str) -> Optional[int]:
    """Extract the release year from a movie title."""

    match = re.search(r"\((\d{4})\)$", title.strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:  # Should not happen but keeps the helper robust.
        return None


def tokenize(text: str) -> List[str]:
    """Tokenise ``text`` into lowercase alphanumeric words."""

    return [token.lower() for token in TITLE_TOKEN_PATTERN.findall(text)]


def normalise_imdb_id(raw_id: str) -> str:
    """Convert the numeric IMDB id stored in ``movies.csv`` to the tt-prefixed form."""

    raw_id = raw_id.strip()
    if not raw_id:
        return ""
    # The CSV stores values such as ``114709`` whereas the description file uses
    # ``tt0114709``. The numeric portion is zero-padded to seven digits.
    if raw_id.startswith("tt"):
        return raw_id
    numeric = re.sub(r"\D", "", raw_id)
    if not numeric:
        return ""
    return f"tt{int(numeric):07d}"


# ---------------------------------------------------------------------------
# Feature extraction and vector utilities


FeatureVector = Dict[str, float]


def cosine_similarity(vec_a: FeatureVector, vec_b: FeatureVector) -> float:
    """Compute cosine similarity between two sparse vectors."""

    if not vec_a or not vec_b:
        return 0.0
    dot_product = 0.0
    for key, value in vec_a.items():
        dot_product += value * vec_b.get(key, 0.0)
    if dot_product == 0.0:
        return 0.0
    norm_a = sqrt(sum(value * value for value in vec_a.values()))
    norm_b = sqrt(sum(value * value for value in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class FeatureBuilder:
    """Create TF-IDF style feature vectors for the movie metadata."""

    def __init__(self, movies: Sequence[Movie]):
        self._movies = movies
        self._idf: Dict[str, float] = {}
        self._vectors: Dict[int, FeatureVector] = {}
        self._build()

    def _collect_feature_counts(self) -> List[Counter[str]]:
        counts: List[Counter[str]] = []
        for movie in self._movies:
            feature_counter: Counter[str] = Counter()

            for genre in movie.genres:
                feature_counter[f"genre:{genre}"] += 1

            if movie.year is not None:
                feature_counter[f"year:{movie.year}"] += 1
                feature_counter[f"decade:{movie.year // 10 * 10}"] += 1

            for token in tokenize(movie.title):
                feature_counter[f"title:{token}"] += 1

            if movie.overview:
                for token in tokenize(movie.overview):
                    feature_counter[f"overview:{token}"] += 1

            counts.append(feature_counter)
        return counts

    def _build(self) -> None:
        counts = self._collect_feature_counts()
        document_frequency: Counter[str] = Counter()
        for feature_counter in counts:
            document_frequency.update(feature_counter.keys())

        total_documents = len(counts)
        for feature, df in document_frequency.items():
            self._idf[feature] = 1.0 + max(0.0, (total_documents / (1 + df)))

        for movie, feature_counter in zip(self._movies, counts):
            vector: FeatureVector = {}
            if not feature_counter:
                self._vectors[movie.movie_id] = vector
                continue
            length = sum(feature_counter.values())
            for feature, raw_count in feature_counter.items():
                tf = raw_count / length
                vector[feature] = tf * self._idf[feature]
            self._vectors[movie.movie_id] = vector

    def vector_for(self, movie_id: int) -> FeatureVector:
        return self._vectors.get(movie_id, {})


# ---------------------------------------------------------------------------
# Recommender core


class MovieRecommender:
    """Interactive recommendation engine using KNN similarity."""

    K_NEIGHBOURS = 10

    def __init__(self, movies: Sequence[Movie], imdb_client: Optional[ImdbClient] = None):
        if not movies:
            raise ValueError("The movie catalogue is empty.")
        self._movies: Dict[int, Movie] = {movie.movie_id: movie for movie in movies}
        self._feature_builder = FeatureBuilder(movies)

        self._selected_movie_ids: List[int] = []
        self._current_display: List[int] = []
        self._last_recommendations: List[int] = []
        self._imdb_client = imdb_client or ImdbClient()

    # ------------------------------------------------------------------
    # Public API used by the CLI

    @property
    def selected_movies(self) -> Sequence[Movie]:
        return [self._movies[mid] for mid in self._selected_movie_ids]

    def random_recommendations(self) -> List[int]:
        population = [movie_id for movie_id in self._movies if movie_id not in self._selected_movie_ids]
        sample_size = min(self.K_NEIGHBOURS, len(population))
        return random.sample(population, sample_size)

    def knn_recommendations(self) -> List[int]:
        if not self._selected_movie_ids:
            return self.random_recommendations()

        aggregate_vector = self._aggregate_selected_vector()
        scored: List[Tuple[float, int]] = []
        for movie_id in self._movies:
            if movie_id in self._selected_movie_ids:
                continue
            vector = self._feature_builder.vector_for(movie_id)
            score = cosine_similarity(aggregate_vector, vector)
            if score <= 0.0:
                continue
            scored.append((score, movie_id))

        scored.sort(key=lambda item: (-item[0], self._movies[item[1]].title))
        return [movie_id for _, movie_id in scored[: self.K_NEIGHBOURS]]

    def _aggregate_selected_vector(self) -> FeatureVector:
        aggregate: defaultdict[str, float] = defaultdict(float)
        for movie_id in self._selected_movie_ids:
            vector = self._feature_builder.vector_for(movie_id)
            for feature, value in vector.items():
                aggregate[feature] += value

        count = len(self._selected_movie_ids)
        if count:
            for feature in list(aggregate.keys()):
                aggregate[feature] /= count
        return dict(aggregate)

    def set_current_display(self, movie_ids: Iterable[int]) -> None:
        self._current_display = list(movie_ids)

    def current_display(self) -> List[int]:
        return list(self._current_display)

    def set_last_recommendations(self, movie_ids: Iterable[int]) -> None:
        self._last_recommendations = list(movie_ids)

    def last_recommendations(self) -> List[int]:
        return list(self._last_recommendations)

    def add_selection(self, movie_id: int) -> bool:
        if movie_id not in self._movies or movie_id in self._selected_movie_ids:
            return False
        self._selected_movie_ids.append(movie_id)
        return True

    def get_movie(self, movie_id: int) -> Optional[Movie]:
        return self._movies.get(movie_id)

    @property
    def imdb_client(self) -> ImdbClient:
        return self._imdb_client

    def search_by_title(self, query: str) -> List[int]:
        query_lower = query.lower()
        matches = [movie_id for movie_id, movie in self._movies.items() if query_lower in movie.title.lower()]
        matches.sort(key=lambda mid: self._movies[mid].title)
        return matches

    def search_by_year(self, year: int) -> List[int]:
        matches = [movie_id for movie_id, movie in self._movies.items() if movie.year == year]
        matches.sort(key=lambda mid: self._movies[mid].title)
        return matches


# ---------------------------------------------------------------------------
# Loading helpers


def load_movies(data_dir: Path) -> List[Movie]:
    movies_path = data_dir / "movies.csv"
    descriptions_path = data_dir / "movies_description.csv"

    descriptions: Dict[str, str] = {}
    if descriptions_path.exists():
        with descriptions_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                imdb_id = row.get("imdb_id", "").strip()
                overview = row.get("overview", "").strip()
                if imdb_id:
                    descriptions[imdb_id] = overview

    movies: List[Movie] = []
    with movies_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                movie_id = int(row["movieId"].strip())
            except (KeyError, ValueError):
                continue

            title = row.get("title", "").strip()
            genres = tuple(
                genre.strip() for genre in row.get("genres", "").split("|") if genre.strip() and genre.strip() != "(no genres listed)"
            )
            imdb_raw = row.get("imdbId", "")
            imdb_id = normalise_imdb_id(imdb_raw)
            overview = descriptions.get(imdb_id, "")
            movies.append(
                Movie(
                    movie_id=movie_id,
                    title=title,
                    year=parse_year_from_title(title),
                    genres=genres,
                    imdb_id=imdb_id or None,
                    overview=overview,
                )
            )
    return movies


# ---------------------------------------------------------------------------
# Command line interface


def print_movie_list(movies: Sequence[Movie], header: str, imdb_client: Optional[ImdbClient] = None) -> None:
    if header:
        print(f"\n{header}")
        print("-" * len(header))
    if not movies:
        print("(no movies to display)")
        return
    for movie in movies:
        genres_display = ", ".join(movie.genres) if movie.genres else "Unknown genres"
        year_display = movie.year if movie.year is not None else "Unknown year"
        rating_display = "Unavailable"
        poster_display = "Unavailable"
        if imdb_client is not None:
            metadata = imdb_client.fetch(movie.imdb_id)
            if metadata.rating:
                rating_display = metadata.rating
            if metadata.poster_url:
                poster_display = metadata.poster_url
        print(
            f"{movie.movie_id:>5} | {movie.title} | {year_display} | {genres_display} | "
            f"IMDB rating: {rating_display} | Poster: {poster_display}"
        )


def print_selected_movies(recommender: MovieRecommender) -> None:
    selections = list(recommender.selected_movies)
    header = "Selected movies" if selections else "No movies selected yet"
    print_movie_list(selections, header, recommender.imdb_client)


def display_movie_ids(recommender: MovieRecommender, movie_ids: Sequence[int], header: str) -> None:
    movies = [recommender.get_movie(movie_id) for movie_id in movie_ids if recommender.get_movie(movie_id) is not None]
    print_movie_list([movie for movie in movies if movie], header, recommender.imdb_client)


def show_initial_recommendations(recommender: MovieRecommender) -> None:
    initial = recommender.random_recommendations()
    recommender.set_last_recommendations(initial)
    recommender.set_current_display(initial)
    display_movie_ids(recommender, initial, "Initial random movie picks")


def handle_search(recommender: MovieRecommender, arguments: List[str]) -> None:
    if not arguments:
        print("Please provide a search term or 'year <year>'.")
        return

    if arguments[0].lower() == "year":
        if len(arguments) < 2:
            print("Please provide a year to search for.")
            return
        try:
            year = int(arguments[1])
        except ValueError:
            print("The year must be a number, e.g. 'search year 1999'.")
            return
        results = recommender.search_by_year(year)
        header = f"Movies released in {year}"
    else:
        query = " ".join(arguments)
        results = recommender.search_by_title(query)
        header = f"Search results for '{query}'"

    if not results:
        print(f"No results found for the given search.")
        return

    min_to_show = min(len(results), max(MovieRecommender.K_NEIGHBOURS, 1))
    shown_movie_ids = results[:min_to_show]
    recommender.set_current_display(shown_movie_ids)
    display_movie_ids(recommender, shown_movie_ids, header)


def handle_select(recommender: MovieRecommender, arguments: List[str]) -> None:
    if not arguments:
        print("Please provide the movie id to select.")
        return
    try:
        movie_id = int(arguments[0])
    except ValueError:
        print("Movie id must be a number. Use the id displayed in the lists.")
        return

    movie = recommender.get_movie(movie_id)
    if movie is None:
        print("Unknown movie id. Please try again.")
        return
    if movie_id in [m.movie_id for m in recommender.selected_movies]:
        print(f"'{movie.title}' is already in your selection list.")
        return

    recommender.add_selection(movie_id)
    print(f"Added '{movie.title}' to your selection list.")
    print_selected_movies(recommender)

    new_recommendations = recommender.knn_recommendations()
    recommender.set_last_recommendations(new_recommendations)
    recommender.set_current_display(new_recommendations)
    display_movie_ids(recommender, new_recommendations, "Recommendations based on your selections")


def handle_clear(recommender: MovieRecommender) -> None:
    previous = recommender.last_recommendations()
    if not previous:
        print("There are no previous recommendations to show.")
        return
    recommender.set_current_display(previous)
    display_movie_ids(recommender, previous, "Previous recommendations restored")


def handle_recommend(recommender: MovieRecommender) -> None:
    if recommender.selected_movies:
        recommendations = recommender.knn_recommendations()
        recommender.set_last_recommendations(recommendations)
        recommender.set_current_display(recommendations)
        header = "Updated recommendations"
    else:
        recommendations = recommender.random_recommendations()
        recommender.set_last_recommendations(recommendations)
        recommender.set_current_display(recommendations)
        header = "Random recommendations"
    display_movie_ids(recommender, recommendations, header)


def print_help() -> None:
    print(
        """
Commands:
  help                     Show this help message.
  search <text>            Search movies containing <text> in the title.
  search year <year>       Search movies released in <year>.
  select <movie id>        Add a movie to your selection list.
  selected                 Display the movies you have selected so far.
  clear                    Clear search results and show prior recommendations.
  recommend                Show recommendations again.
  exit                     Quit the program.
""".strip()
    )


def run_cli(recommender: MovieRecommender) -> None:
    show_initial_recommendations(recommender)
    print("\nType 'help' to see available commands.\n")

    while True:
        try:
            raw_input = input("command> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting. Goodbye!")
            break

        if not raw_input:
            continue

        command, *arguments = raw_input.split()
        command = command.lower()

        if command == "help":
            print_help()
        elif command == "search":
            handle_search(recommender, arguments)
        elif command == "select":
            handle_select(recommender, arguments)
        elif command == "selected":
            print_selected_movies(recommender)
        elif command == "clear":
            handle_clear(recommender)
        elif command == "recommend":
            handle_recommend(recommender)
        elif command in {"exit", "quit"}:
            print("Goodbye!")
            break
        else:
            print("Unknown command. Type 'help' to see the list of commands.")


def parse_arguments(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive movie recommendation engine")
    parser.add_argument(
        "--data-dir",
        default=Path(__file__).resolve().parent,
        type=Path,
        help="Directory containing movies.csv and movies_description.csv",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_arguments(argv)
    try:
        movies = load_movies(args.data_dir)
    except FileNotFoundError as exc:
        print(f"Failed to load data: {exc}", file=sys.stderr)
        return 1

    if not movies:
        print("No movies were loaded. Please check the dataset.", file=sys.stderr)
        return 1

    recommender = MovieRecommender(movies)
    run_cli(recommender)
    return 0


if __name__ == "__main__":  # pragma: no cover - direct execution entry point
    sys.exit(main())

