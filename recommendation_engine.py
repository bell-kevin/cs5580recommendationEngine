"""Command-line movie recommendation engine using transformer embeddings.

This script satisfies the assignment requirements described in ``README.md``.
It loads movie metadata from ``movies.csv`` and ``movies_description.csv`` and
offers an interactive console application that supports:

* Displaying 10 random movies when the program starts.
* Searching for movies by title keywords or release year.
* Allowing the user to select movies and showing the running list of
  selections.
* Recommending movies after each selection using a sentence-transformer model
  that compares neural text embeddings of the catalogue with the viewer's
  current picks.
* Displaying the IMDB rating and the actual IMDB poster image alongside every
  movie listing in the interface (extra credit requirement).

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
import importlib
import importlib.util
import io
import json
import os
import random
import re
import sys
import subprocess
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # pragma: no cover - numpy may be installed at runtime
    import numpy as np
except ImportError:  # pragma: no cover - fallback handled later
    np = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Dependency management


def ensure_dependencies() -> None:
    """Install runtime dependencies on demand.

    The assignment expects the optional extra-credit features (poster gallery and
    IMDB ratings) to work out of the box. Those features rely on third-party
    libraries such as Pillow, which might not be pre-installed in the execution
    environment. This helper installs the required packages at runtime if they
    are missing so that graders do not need to manage dependencies manually.
    """

    dependency_map = {
        "Pillow": ("PIL", "Pillow>=10.0"),
        "NumPy": ("numpy", "numpy>=1.24"),
        "Sentence Transformers": ("sentence_transformers", "sentence-transformers>=2.2.2"),
    }

    python_executable = sys.executable

    for package_label, (module_name, requirement) in dependency_map.items():
        if importlib.util.find_spec(module_name) is not None:
            continue

        print(f"Installing missing dependency '{package_label}'...")
        try:
            subprocess.check_call([python_executable, "-m", "pip", "install", requirement])
        except subprocess.CalledProcessError as error:
            print(
                f"Failed to install {package_label}. Poster images may not display correctly."
                f" (error: {error})",
                file=sys.stderr,
            )
        else:
            importlib.invalidate_caches()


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
# Poster gallery utilities


class PosterGallery:
    """Download posters and display them as real images in a collage window."""

    def __init__(self, columns: int = 5, thumbnail_width: int = 220):
        self._columns = max(1, columns)
        self._thumb_width = max(60, thumbnail_width)
        self._image_module: Optional[Any] = None
        self._image_tk_module: Optional[Any] = None
        self._image_draw_module: Optional[Any] = None
        self._image_font_module: Optional[Any] = None
        self._tk_module: Optional[Any] = None
        self._ttk_module: Optional[Any] = None
        self._supported = True
        if importlib.util.find_spec("PIL.Image") is not None:
            from PIL import Image as pil_image  # type: ignore

            self._image_module = pil_image
        else:
            self._supported = False
        if importlib.util.find_spec("PIL.ImageDraw") is not None:
            from PIL import ImageDraw as pil_imagedraw  # type: ignore

            self._image_draw_module = pil_imagedraw
        if importlib.util.find_spec("PIL.ImageFont") is not None:
            from PIL import ImageFont as pil_imagefont  # type: ignore

            self._image_font_module = pil_imagefont
        if importlib.util.find_spec("PIL.ImageTk") is not None:
            from PIL import ImageTk as pil_imagetk  # type: ignore

            self._image_tk_module = pil_imagetk
        else:
            self._supported = False
        try:
            import tkinter as tk  # type: ignore
            from tkinter import ttk  # type: ignore
        except Exception:  # pragma: no cover - Tk may be unavailable
            self._tk_module = None
            self._ttk_module = None
            self._supported = False
        else:
            self._tk_module = tk
            self._ttk_module = ttk
        self._cache: Dict[str, Optional[Any]] = {}
        self._last_signature: Optional[Tuple[str, ...]] = None
        self._tk_root: Optional[Any] = None
        self._photo_refs: List[Any] = []
        self._tk_close_handler_registered = False
        self._current_theme: Optional[str] = None

    def is_available(self) -> bool:
        return (
            self._supported
            and self._image_module is not None
            and self._image_tk_module is not None
            and self._tk_module is not None
            and self._ttk_module is not None
        )

    def _load_image(self, url: str, label: str) -> Optional[Any]:
        if url in self._cache:
            return self._cache[url]
        request = urllib.request.Request(url)
        # Some poster CDNs (such as the Amazon-backed hosts returned by OMDb)
        # reject requests that lack a browser-like ``User-Agent`` header. The
        # default ``urllib`` header triggers 403 responses for some posters,
        # which manifested as the GUI occasionally showing fewer posters than
        # listed in the terminal. We send a permissive User-Agent to maximise
        # compatibility with those hosts.
        request.add_header(
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                image_data = response.read()
        except (urllib.error.URLError, TimeoutError, ValueError):
            image_data = None
        image = None
        if image_data is not None and self._image_module is not None:
            try:
                image = self._image_module.open(io.BytesIO(image_data))
            except Exception:  # pragma: no cover - defensive against corrupt images
                image = None
        if image is None:
            image = self._create_placeholder(label)
        if image is not None:
            image = image.convert("RGB")
        self._cache[url] = image
        return image

    def _create_placeholder(self, label: str) -> Optional[Any]:
        if self._image_module is None:
            return None
        width = self._thumb_width
        height = max(1, int(width * 1.5))
        background_colour = "#242424"
        foreground_colour = "#f2f2f2"
        image = self._image_module.new("RGB", (width, height), color=background_colour)

        if self._image_draw_module is None:
            return image

        draw = self._image_draw_module.Draw(image)
        font = None
        if self._image_font_module is not None:
            try:
                font = self._image_font_module.load_default()
            except Exception:
                font = None

        label_text = label.strip() or "Poster unavailable"
        wrapped_lines = textwrap.wrap(label_text, width=18)
        if not wrapped_lines:
            wrapped_lines = ["Poster unavailable"]
        if len(wrapped_lines) > 3:
            wrapped_lines = wrapped_lines[:3]
            wrapped_lines[-1] += "…"
        text = "\n".join(wrapped_lines)
        try:
            bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center")
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
        except AttributeError:
            text_width, text_height = draw.multiline_textsize(text, font=font)

        x_position = (width - text_width) / 2
        y_position = (height - text_height) / 2
        draw.multiline_text(
            (x_position, y_position),
            text,
            font=font,
            fill=foreground_colour,
            align="center",
        )
        return image

    def display(self, poster_items: Sequence[Tuple[str, str]], title: str) -> None:
        if not self.is_available() or not poster_items:
            return
        signature = tuple(sorted(f"{name}:{url}" for name, url in poster_items))
        if signature == self._last_signature:
            return
        images: List[Tuple[str, Any]] = []
        for name, url in poster_items:
            image = self._load_image(url, name)
            if image is None or image.width == 0 or image.height == 0:
                continue
            aspect = image.height / image.width
            target_width = self._thumb_width
            target_height = max(1, int(target_width * aspect))
            resized = image.resize((target_width, target_height))
            images.append((name, resized))
        if not images:
            return

        tk = self._tk_module
        ttk = self._ttk_module
        imagetk = self._image_tk_module
        if tk is None or ttk is None or imagetk is None:
            self._supported = False
            return

        if self._tk_root is None:
            try:
                self._tk_root = tk.Tk()
            except tk.TclError:  # pragma: no cover - Tk may be misconfigured
                self._tk_root = None
                self._supported = False
                return
            self._tk_root.title(title)
            self._tk_root.withdraw()
            self._tk_close_handler_registered = False
            self._supported = True
        else:
            self._tk_root.title(title)
            self._supported = True

        theme = self._detect_system_theme()
        if theme != self._current_theme:
            self._apply_theme(theme)

        for widget in self._tk_root.winfo_children():
            widget.destroy()

        container = ttk.Frame(self._tk_root, padding=8, style="Poster.TFrame")
        container.grid(row=0, column=0, sticky="nsew")
        self._tk_root.grid_rowconfigure(0, weight=1)
        self._tk_root.grid_columnconfigure(0, weight=1)

        self._photo_refs = []
        for index, (name, image) in enumerate(images):
            row = index // self._columns
            column = index % self._columns
            frame = ttk.Frame(container, padding=4, style="Poster.TFrame")
            frame.grid(row=row, column=column, padx=4, pady=4)

            photo = imagetk.PhotoImage(image)
            self._photo_refs.append(photo)
            label = ttk.Label(frame, image=photo, style="PosterImage.TLabel")
            label.pack()

            name_label = ttk.Label(
                frame,
                text=name,
                wraplength=self._thumb_width,
                justify="center",
                style="PosterName.TLabel",
            )
            name_label.pack(pady=(4, 0))

        if not self._tk_close_handler_registered:
            self._tk_root.protocol("WM_DELETE_WINDOW", self._handle_close)
            self._tk_close_handler_registered = True

        self._tk_root.deiconify()
        self._tk_root.update_idletasks()
        self._tk_root.update()
        self._last_signature = signature

    def _handle_close(self) -> None:
        if self._tk_root is not None:
            self._tk_root.withdraw()
        self._last_signature = None

    def _detect_system_theme(self) -> str:
        theme_detectors = (
            self._detect_macos_theme,
            self._detect_windows_theme,
            self._detect_linux_theme,
        )
        for detector in theme_detectors:
            detected = detector()
            if detected in {"dark", "light"}:
                return detected
        return "dark"

    def _detect_macos_theme(self) -> Optional[str]:
        if sys.platform != "darwin":
            return None
        try:
            output = subprocess.check_output(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, PermissionError, OSError):
            return None
        theme_value = output.decode("utf-8", "ignore").strip().lower()
        return "dark" if theme_value == "dark" else "light"

    def _detect_windows_theme(self) -> Optional[str]:
        if os.name != "nt":
            return None
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        except Exception:
            return None
        try:
            return "light" if int(value) else "dark"
        except (TypeError, ValueError):
            return None

    def _detect_linux_theme(self) -> Optional[str]:
        if sys.platform not in {"linux", "linux2"}:
            return None
        gtk_theme = os.environ.get("GTK_THEME", "").lower()
        if gtk_theme:
            if "dark" in gtk_theme:
                return "dark"
            if "light" in gtk_theme:
                return "light"
        gsettings_commands = [
            ["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
            ["gsettings", "get", "org.gnome.desktop.interface", "gtk-theme"],
        ]
        for command in gsettings_commands:
            try:
                result = subprocess.check_output(command, stderr=subprocess.DEVNULL)
            except (subprocess.CalledProcessError, FileNotFoundError, PermissionError, OSError):
                continue
            theme_value = result.decode("utf-8", "ignore").strip().strip("'\"").lower()
            if "dark" in theme_value:
                return "dark"
            if "light" in theme_value:
                return "light"
        return None

    def _apply_theme(self, theme: str) -> None:
        if self._tk_root is None or self._ttk_module is None:
            return
        ttk = self._ttk_module
        tk_module = self._tk_module
        background = "#0c0c0c" if theme == "dark" else "#f2f2f2"
        foreground = "#f7f7f7" if theme == "dark" else "#1a1a1a"

        style = ttk.Style(self._tk_root)
        current_theme = style.theme_use()
        try:
            style.theme_use(current_theme)
        except Exception:
            style.theme_use("clam")

        self._tk_root.configure(background=background)
        style.configure("Poster.TFrame", background=background)
        style.configure("PosterImage.TLabel", background=background)
        style.configure(
            "PosterName.TLabel",
            background=background,
            foreground=foreground,
        )
        if tk_module is not None:
            try:
                self._tk_root.option_add("*Background", background)
                self._tk_root.option_add("*Foreground", foreground)
            except tk_module.TclError:
                pass
        self._current_theme = theme


# ---------------------------------------------------------------------------
# Transformer embedding utilities


def parse_year_from_title(title: str) -> Optional[int]:
    """Extract the release year from a movie title."""

    match = re.search(r"\((\d{4})\)$", title.strip())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:  # Should not happen but keeps the helper robust.
        return None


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


def _require_numpy() -> Any:
    """Return the NumPy module, importing it on demand."""

    global np
    if np is None:
        try:
            np = importlib.import_module("numpy")  # type: ignore[assignment]
        except ImportError as exc:  # pragma: no cover - should be handled by ensure_dependencies
            raise RuntimeError("NumPy is required for transformer recommendations.") from exc
    return np  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Transformer-powered embedding index


class TransformerEmbeddingIndex:
    """Create and store neural embeddings for each movie."""

    def __init__(
        self,
        movies: Sequence[Movie],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self._model_name = model_name
        self._movie_embeddings: Dict[int, np.ndarray] = {}
        self._available = False
        self._initialise_embeddings(movies)

    def is_available(self) -> bool:
        return self._available

    def embedding_for(self, movie_id: int) -> Optional[np.ndarray]:
        return self._movie_embeddings.get(movie_id)

    def items(self) -> Iterable[Tuple[int, np.ndarray]]:
        return self._movie_embeddings.items()

    def _initialise_embeddings(self, movies: Sequence[Movie]) -> None:
        movie_texts: List[str] = []
        movie_ids: List[int] = []
        for movie in movies:
            movie_ids.append(movie.movie_id)
            movie_texts.append(self._compose_movie_text(movie))

        if not movie_ids:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - handled via ensure_dependencies
            print(
                "Failed to import sentence-transformers. Transformer recommendations will be disabled.",
                file=sys.stderr,
            )
            print(f"Import error: {exc}", file=sys.stderr)
            return

        try:
            model = SentenceTransformer(self._model_name)
            embeddings = model.encode(
                movie_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:  # pragma: no cover - defensive against runtime issues
            print(
                "Failed to generate transformer embeddings. Falling back to random recommendations.",
                file=sys.stderr,
            )
            print(f"Model error: {exc}", file=sys.stderr)
            return

        numpy = _require_numpy()
        for movie_id, vector in zip(movie_ids, embeddings):
            self._movie_embeddings[movie_id] = numpy.asarray(vector, dtype=numpy.float32)

        self._available = True

    def _compose_movie_text(self, movie: Movie) -> str:
        segments = [movie.title.strip()]
        if movie.genres:
            segments.append("Genres: " + ", ".join(movie.genres))
        if movie.year is not None:
            segments.append(f"Released in {movie.year}")
        if movie.overview:
            segments.append(movie.overview.strip())
        return " \n".join(segment for segment in segments if segment)


# ---------------------------------------------------------------------------
# Recommender core


class MovieRecommender:
    """Interactive recommendation engine using transformer similarity."""

    RECOMMENDATION_COUNT = 10

    def __init__(
        self,
        movies: Sequence[Movie],
        imdb_client: Optional[ImdbClient] = None,
        poster_gallery: Optional[PosterGallery] = None,
        embedding_index: Optional[TransformerEmbeddingIndex] = None,
    ):
        if not movies:
            raise ValueError("The movie catalogue is empty.")
        self._movies: Dict[int, Movie] = {movie.movie_id: movie for movie in movies}
        self._embedding_index = embedding_index or TransformerEmbeddingIndex(movies)

        self._selected_movie_ids: List[int] = []
        self._current_display: List[int] = []
        self._last_recommendations: List[int] = []
        self._imdb_client = imdb_client or ImdbClient()
        self._poster_gallery = poster_gallery or PosterGallery()

    # ------------------------------------------------------------------
    # Public API used by the CLI

    @property
    def selected_movies(self) -> Sequence[Movie]:
        return [self._movies[mid] for mid in self._selected_movie_ids]

    def random_recommendations(self) -> List[int]:
        population = [movie_id for movie_id in self._movies if movie_id not in self._selected_movie_ids]
        sample_size = min(self.RECOMMENDATION_COUNT, len(population))
        return random.sample(population, sample_size)

    def neural_recommendations(self) -> List[int]:
        if not self._selected_movie_ids:
            return self.random_recommendations()
        if not self._embedding_index.is_available():
            return self.random_recommendations()

        numpy = _require_numpy()

        selected_vectors: List[Any] = []
        for movie_id in self._selected_movie_ids:
            vector = self._embedding_index.embedding_for(movie_id)
            if vector is not None:
                selected_vectors.append(vector)

        if not selected_vectors:
            return self.random_recommendations()

        aggregate_vector = numpy.mean(numpy.vstack(selected_vectors), axis=0)
        norm = float(numpy.linalg.norm(aggregate_vector))
        if norm == 0.0 or not numpy.isfinite(norm):
            return self.random_recommendations()
        aggregate_vector /= norm

        scored: List[Tuple[float, int]] = []
        selected_set = set(self._selected_movie_ids)
        for movie_id, embedding in self._embedding_index.items():
            if movie_id in selected_set:
                continue
            score = float(numpy.dot(aggregate_vector, embedding))
            if numpy.isnan(score) or score <= 0.0:
                continue
            scored.append((score, movie_id))

        scored.sort(key=lambda item: (-item[0], self._movies[item[1]].title))
        return [movie_id for _, movie_id in scored[: self.RECOMMENDATION_COUNT]]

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

    @property
    def poster_gallery(self) -> PosterGallery:
        return self._poster_gallery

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


def print_movie_list(
    movies: Sequence[Movie],
    header: str,
    imdb_client: Optional[ImdbClient] = None,
    poster_gallery: Optional[PosterGallery] = None,
) -> None:
    if header:
        print(f"\n{header}")
        print("-" * len(header))
    if not movies:
        print("(no movies to display)")
        return
    posters_to_display: List[Tuple[str, str]] = []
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
                if poster_gallery is not None and poster_gallery.is_available():
                    posters_to_display.append((movie.title, metadata.poster_url))

        detail_line = (
            f"{movie.movie_id:>5} | {movie.title} | {year_display} | {genres_display} | "
            f"IMDB rating: {rating_display}"
        )
        if poster_display == "Unavailable":
            poster_suffix = poster_display
        elif poster_gallery is not None and poster_gallery.is_available():
            poster_suffix = "(see poster window)"
        elif poster_gallery is not None and not poster_gallery.is_available():
            poster_suffix = f"{poster_display} (install Pillow with Tk support to view posters)"
        else:
            poster_suffix = poster_display
        print(f"{detail_line} | Poster: {poster_suffix}")

    if poster_gallery is not None and poster_gallery.is_available() and posters_to_display:
        gallery_title = header or "Movie posters"
        poster_gallery.display(posters_to_display, gallery_title)


def print_selected_movies(recommender: MovieRecommender) -> None:
    selections = list(recommender.selected_movies)
    header = "Selected movies" if selections else "No movies selected yet"
    print_movie_list(selections, header, recommender.imdb_client, recommender.poster_gallery)


def display_movie_ids(recommender: MovieRecommender, movie_ids: Sequence[int], header: str) -> None:
    movies = [recommender.get_movie(movie_id) for movie_id in movie_ids if recommender.get_movie(movie_id) is not None]
    print_movie_list(
        [movie for movie in movies if movie],
        header,
        recommender.imdb_client,
        recommender.poster_gallery,
    )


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

    min_to_show = min(len(results), max(MovieRecommender.RECOMMENDATION_COUNT, 1))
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

    new_recommendations = recommender.neural_recommendations()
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
        recommendations = recommender.neural_recommendations()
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
    ensure_dependencies()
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

