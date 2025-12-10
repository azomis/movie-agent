"""
Movie Agent Tools - Local Dataset Only
All tools operate on the local IMDB Top 1000 dataset.
No external API calls (OMDB removed for token efficiency).
"""

import os
import pandas as pd
from typing import Optional, List, Dict
from langchain.tools import tool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "imdb_top_1000.csv")


# ============================================================================
# DATA UTILITIES
# ============================================================================


def _load_df() -> Optional[pd.DataFrame]:
    """Load IMDB dataset. Return None if not found."""
    if not os.path.exists(DATA_PATH):
        return None
    try:
        return pd.read_csv(DATA_PATH)
    except Exception:
        return None


def _find_column(df: pd.DataFrame, variants: List[str]) -> Optional[str]:
    """Find first matching column by name variants (case-insensitive)."""
    for col in df.columns:
        if col.lower() in [v.lower() for v in variants]:
            return col
    return None


def _truncate(text: Optional[str], max_chars: int = 200) -> str:
    """Truncate text with ellipsis if too long."""
    if not text:
        return ""
    t = str(text).strip()
    if len(t) <= max_chars:
        return t
    return t[:max_chars - 3] + "..."


def _normalize_movie(row: pd.Series, df_cols: List[str]) -> Dict[str, str]:
    """Extract standard movie fields from a dataframe row."""
    def get(variants: List[str]):
        col = _find_column(pd.DataFrame([row]), variants)
        return str(row[col]).strip() if col and pd.notna(row[col]) else ""

    actors = ""
    if "Star1" in df_cols:
        stars = [str(row.get(f"Star{i}", "")).strip() for i in range(1, 5) if pd.notna(row.get(f"Star{i}"))]
        actors = ", ".join([s for s in stars if s])

    return {
        "title": get(["title", "name", "series_title"]),
        "year": get(["year", "released_year"]),
        "rating": get(["rating", "imdb_rating", "ratingvalue"]),
        "genre": get(["genre", "genres"]),
        "director": get(["director", "directors"]),
        "actors": actors,
    }


# ============================================================================
# CORE TOOLS
# ============================================================================


@tool("search_movie", description="🔍 Search a movie by title")
def search_movie(title: str, max_results: int = 5) -> str:
    """Search for movies by title. Returns top matches with ratings and genres."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    title_col = _find_column(df, ["title", "name", "series_title"])
    if not title_col:
        return "❌ Dataset missing title column."

    mask = df[title_col].astype(str).str.contains(str(title), case=False, na=False)
    results = df[mask].head(max_results)

    if results.empty:
        return f"❌ No movies found matching '{title}'."

    lines = [f"📍 Found {len(results)} result(s) for '{title}':"]
    for i, (_, row) in enumerate(results.iterrows(), 1):
        m = _normalize_movie(row, df.columns.tolist())
        lines.append(f"{i}. {m['title']} ({m['year']}) ⭐ {m['rating']} • {m['genre']}")

    return "\n".join(lines)


@tool("list_movies", description="📋 Search movie + recommend similar by genre")
def list_movies(title: str, max_recommendations: int = 3) -> str:
    """Find best match for title, then recommend similar movies by genre."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    title_col = _find_column(df, ["title", "name", "series_title"])
    if not title_col:
        return "❌ Dataset missing title column."

    # Find best match
    exact = df[df[title_col].astype(str).str.lower() == str(title).lower()]
    main = exact.iloc[0] if not exact.empty else None

    if main is None:
        partial = df[df[title_col].astype(str).str.contains(str(title), case=False, na=False)]
        main = partial.iloc[0] if not partial.empty else None

    if main is None:
        return f"❌ Movie '{title}' not found in dataset."

    main_norm = _normalize_movie(main, df.columns.tolist())
    out = [f"🎬 {main_norm['title']} ({main_norm['year']})"]
    out.append(f"   ⭐ Rating: {main_norm['rating']} • {main_norm['genre']}")

    # Find similar movies by genre
    rating_col = _find_column(df, ["rating", "imdb_rating", "ratingvalue"])
    genre_text = main_norm.get("genre", "").lower()

    if genre_text:
        genre_col = _find_column(df, ["genre", "genres"])
        if genre_col:
            similar = df[
                (df[title_col].astype(str).str.lower() != main_norm['title'].lower()) &
                (df[genre_col].astype(str).str.contains(
                    genre_text.split(",")[0].strip(), case=False, na=False
                ))
            ]
        else:
            similar = df[df[title_col].astype(str).str.lower() != main_norm['title'].lower()]
    else:
        similar = df[df[title_col].astype(str).str.lower() != main_norm['title'].lower()]

    if rating_col:
        similar = similar.copy()
        similar[rating_col] = pd.to_numeric(similar[rating_col], errors="coerce")
        similar = similar.sort_values(by=rating_col, ascending=False, na_position="last")

    recommendations = similar.head(max_recommendations)

    if not recommendations.empty:
        out.append("\n💡 Similar recommendations:")
        for i, (_, row) in enumerate(recommendations.iterrows(), 1):
            r = _normalize_movie(row, df.columns.tolist())
            out.append(f"   {i}. {r['title']} ({r['year']}) ⭐ {r['rating']}")

    return "\n".join(out)


@tool("compare_movies", description="⚖️ Compare 2 movies by genre, rating, year")
def compare_movies(title_a: str, title_b: str) -> str:
    """Compare two movies side-by-side with a recommendation."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    title_col = _find_column(df, ["title", "name", "series_title"])
    if not title_col:
        return "❌ Dataset missing title column."

    def find_movie(title: str):
        exact = df[df[title_col].astype(str).str.lower() == str(title).lower()]
        if not exact.empty:
            return exact.iloc[0]
        partial = df[df[title_col].astype(str).str.contains(str(title), case=False, na=False)]
        return partial.iloc[0] if not partial.empty else None

    movie_a = find_movie(title_a)
    movie_b = find_movie(title_b)

    if movie_a is None or movie_b is None:
        missing = []
        if movie_a is None:
            missing.append(f"'{title_a}'")
        if movie_b is None:
            missing.append(f"'{title_b}'")
        return f"❌ Not found: {', '.join(missing)}"

    a = _normalize_movie(movie_a, df.columns.tolist())
    b = _normalize_movie(movie_b, df.columns.tolist())

    out = ["⚖️ COMPARISON\n"]
    out.append(f"A: {a['title']} ({a['year']})")
    out.append(f"   ⭐ {a['rating']} • {a['genre']}")
    out.append(f"\nB: {b['title']} ({b['year']})")
    out.append(f"   ⭐ {b['rating']} • {b['genre']}")

    # Numeric comparison
    try:
        ra = float(a['rating']) if a['rating'] else 0
        rb = float(b['rating']) if b['rating'] else 0
        if ra > rb:
            out.append(f"\n✅ A is stronger (rating: {ra} vs {rb})")
        elif rb > ra:
            out.append(f"\n✅ B is stronger (rating: {rb} vs {ra})")
        else:
            out.append(f"\n➖ Equal ratings ({ra}). Choose by genre/year preference.")
    except ValueError:
        out.append("\n➖ Insufficient data for numeric comparison.")

    return "\n".join(out)


@tool("get_people", description="🎬 Get director and actors for a movie")
def get_people(title: str) -> str:
    """Return director and main actors for a movie."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    title_col = _find_column(df, ["title", "name", "series_title"])
    if not title_col:
        return "❌ Dataset missing title column."

    matches = df[df[title_col].astype(str).str.contains(str(title), case=False, na=False)]
    if matches.empty:
        return f"❌ Movie '{title}' not found."

    row = matches.iloc[0]
    m = _normalize_movie(row, df.columns.tolist())

    out = [f"🎬 {m['title']} ({m['year']})"]

    if m['director']:
        out.append(f"   Director: {m['director']}")

    if m['actors']:
        out.append(f"   Actors: {m['actors']}")

    if len(out) == 1:
        out.append("   (No director/actors info in dataset)")

    return "\n".join(out)


@tool("search_by_person", description="🎪 Find all movies by director or actor")
def search_by_person(person_name: str, max_results: int = 10) -> str:
    """Search for all movies featuring a director or actor."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    results = []
    title_col = _find_column(df, ["title", "name", "series_title"])
    rating_col = _find_column(df, ["rating", "imdb_rating", "ratingvalue"])

    # Search directors
    director_col = _find_column(df, ["director", "directors"])
    if director_col:
        dir_mask = df[director_col].astype(str).str.contains(str(person_name), case=False, na=False)
        for _, row in df[dir_mask].iterrows():
            m = _normalize_movie(row, df.columns.tolist())
            results.append((m['title'], m['year'], m['rating'], "Director"))

    # Search actors
    for col in ["Star1", "Star2", "Star3", "Star4"]:
        if col in df.columns:
            actor_mask = df[col].astype(str).str.contains(str(person_name), case=False, na=False)
            for _, row in df[actor_mask].iterrows():
                m = _normalize_movie(row, df.columns.tolist())
                # Avoid duplicates
                if not any(r[0] == m['title'] for r in results):
                    results.append((m['title'], m['year'], m['rating'], "Actor"))

    if not results:
        return f"❌ No movies found for '{person_name}'."

    # Sort by rating
    try:
        results = sorted(results, key=lambda x: float(x[2]) if x[2] else 0, reverse=True)
    except ValueError:
        pass

    results = results[:max_results]
    out = [f"🎪 Movies with {person_name}:"]
    for title, year, rating, role in results:
        out.append(f"   • {title} ({year}) [{role}] ⭐ {rating}")

    return "\n".join(out)


@tool("filter_by_genre", description="🎭 Find movies of a specific genre")
def filter_by_genre(genre: str, max_results: int = 10) -> str:
    """Find movies by genre (e.g., Action, Drama, Comedy)."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    genre_col = _find_column(df, ["genre", "genres"])
    if not genre_col:
        return "❌ Dataset missing genre column."

    mask = df[genre_col].astype(str).str.contains(str(genre), case=False, na=False)
    results = df[mask].head(max_results)

    if results.empty:
        return f"❌ No movies found for genre '{genre}'."

    out = [f"🎭 {genre.capitalize()} movies:"]
    for i, (_, row) in enumerate(results.iterrows(), 1):
        m = _normalize_movie(row, df.columns.tolist())
        out.append(f"   {i}. {m['title']} ({m['year']}) ⭐ {m['rating']}")

    return "\n".join(out)


@tool("filter_by_rating", description="⭐ Find movies with rating >= threshold")
def filter_by_rating(min_rating: float, max_results: int = 10) -> str:
    """Find top-rated movies above a minimum rating."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    rating_col = _find_column(df, ["rating", "imdb_rating", "ratingvalue"])
    if not rating_col:
        return "❌ Dataset missing rating column."

    df = df.copy()
    df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
    results = df[df[rating_col] >= float(min_rating)].sort_values(
        by=rating_col, ascending=False
    ).head(max_results)

    if results.empty:
        return f"❌ No movies found with rating >= {min_rating}."

    out = [f"⭐ Top movies (rating ≥ {min_rating}):"]
    for i, (_, row) in enumerate(results.iterrows(), 1):
        m = _normalize_movie(row, df.columns.tolist())
        out.append(f"   {i}. {m['title']} ({m['year']}) ⭐ {m['rating']}")

    return "\n".join(out)


@tool("filter_by_year", description="📅 Find movies from a specific year")
def filter_by_year(year: int, max_results: int = 10) -> str:
    """Find movies from a specific year."""
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    year_col = _find_column(df, ["year", "release_year", "released_year"])
    if not year_col:
        return "❌ Dataset missing year column."

    mask = df[year_col].astype(str).str.contains(str(year), case=False, na=False)
    results = df[mask].head(max_results)

    if results.empty:
        return f"❌ No movies found from year {year}."

    out = [f"📅 Movies from {year}:"]
    for i, (_, row) in enumerate(results.iterrows(), 1):
        m = _normalize_movie(row, df.columns.tolist())
        out.append(f"   {i}. {m['title']} ⭐ {m['rating']}")

    return "\n".join(out)


@tool("recommend_movies", description="🎯 Recommend movies based on user preferences")
def recommend_movies(preferences: str, max_results: int = 5) -> str:
    """Recommend movies given a free-form preferences string.

    The function heuristically extracts genre, min_rating, year, and person names
    from the `preferences` text and returns top matches from the local dataset.
    This is intentionally lightweight and deterministic (no external NLP calls).
    """
    df = _load_df()
    if df is None:
        return "❌ Local dataset not found."

    prefs = (preferences or "").lower()

    # Common genres to look for
    common_genres = [
        "action", "drama", "comedy", "crime", "thriller", "romance",
        "sci-fi", "sci fi", "science fiction", "adventure", "horror",
        "animation", "biography", "mystery", "fantasy", "family"
    ]

    genre_col = _find_column(df, ["genre", "genres"])
    rating_col = _find_column(df, ["rating", "imdb_rating", "ratingvalue"])
    title_col = _find_column(df, ["title", "name", "series_title"])

    # Heuristics
    chosen_genre = None
    for g in common_genres:
        if g in prefs:
            chosen_genre = g.replace("sci fi", "sci-fi").replace("science fiction", "sci-fi")
            break

    # Find min rating like '8.5' or '>=8' or 'above 8'
    min_rating = None
    import re
    m = re.search(r"(\d\.\d)", prefs)
    if m:
        try:
            min_rating = float(m.group(1))
        except Exception:
            min_rating = None
    else:
        m2 = re.search(r"(>=|>= |above |over )(\d+(?:\.\d)?)", prefs)
        if m2:
            try:
                min_rating = float(m2.group(2))
            except Exception:
                min_rating = None

    # Year preference
    year = None
    my = re.search(r"(19|20)\d{2}", prefs)
    if my:
        try:
            year = int(my.group(0))
        except Exception:
            year = None

    candidates = df.copy()

    # Filter by genre
    if chosen_genre and genre_col:
        candidates = candidates[candidates[genre_col].astype(str).str.contains(chosen_genre, case=False, na=False)]

    # Filter by year
    if year:
        year_col = _find_column(df, ["year", "release_year", "released_year"])
        if year_col:
            candidates = candidates[candidates[year_col].astype(str).str.contains(str(year), na=False)]

    # Filter by people names heuristically (director + stars)
    people_cols = []
    for c in ["director", "directors", "Star1", "Star2", "Star3", "Star4"]:
        if c in df.columns:
            people_cols.append(c)

    if people_cols:
        # If the user mentions a name (two capitalized tokens) try to match it
        name_matches = []
        # We'll check any token longer than 3 chars
        tokens = [t for t in re.split(r"[^a-zA-Z']+", preferences) if len(t) > 3]
        for tok in tokens:
            # match case-insensitive inside people cols
            mask = False
            for c in people_cols:
                mask = mask | candidates[c].astype(str).str.contains(tok, case=False, na=False)
            if mask.any():
                candidates = candidates[mask]
                break

    # Apply rating filter & sort
    if rating_col:
        candidates[rating_col] = pd.to_numeric(candidates[rating_col], errors="coerce")
        if min_rating is not None:
            candidates = candidates[candidates[rating_col] >= float(min_rating)]
        candidates = candidates.sort_values(by=rating_col, ascending=False, na_position="last")

    # Fallback: if no candidates after filtering, broaden search
    if candidates.empty:
        candidates = df.copy()
        if chosen_genre and genre_col:
            candidates = candidates[candidates[genre_col].astype(str).str.contains(chosen_genre, case=False, na=False)]
        if rating_col and min_rating is not None:
            candidates[rating_col] = pd.to_numeric(candidates[rating_col], errors="coerce")
            candidates = candidates[candidates[rating_col] >= float(min_rating)]
        if candidates.empty:
            # give top-rated overall
            if rating_col:
                df[rating_col] = pd.to_numeric(df[rating_col], errors="coerce")
                candidates = df.sort_values(by=rating_col, ascending=False, na_position="last")
            else:
                candidates = df

    results = candidates.head(max_results)

    if results.empty:
        return "❌ No recommendations found based on your preferences. Try broader preferences."

    out = [f"🎯 Recommendations for: {preferences}"]
    if chosen_genre:
        out.append(f"   • Genre hint: {chosen_genre.capitalize()}")
    if min_rating:
        out.append(f"   • Minimum rating: {min_rating}")
    if year:
        out.append(f"   • Year: {year}")

    for i, (_, row) in enumerate(results.iterrows(), 1):
        m = _normalize_movie(row, df.columns.tolist())
        out.append(f"   {i}. {m['title']} ({m['year']}) ⭐ {m['rating']} • {m['genre']}")

    out.append("\nUsed: recommend_movies tool because user asked for tailored recommendations.")
    return "\n".join(out)
