import base64
import html
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIRS = [BASE_DIR, BASE_DIR / "notebooks"]

API_KEY = ""
TMDB_API = "https://api.themoviedb.org/3"
IMG_POSTER = "https://image.tmdb.org/t/p/w500"
NUM_RECOMMENDATIONS = 5

DIAL = {
    "Closest": ("DIRECT SIMILARITY", 0),
    "Balanced": ("BALANCED EXPLORATION", 5),
    "Explorer": ("DEEP EXPLORATION", 15),
}

st.set_page_config(page_title="WatchNext", page_icon="🎬", layout="wide")

POSTER_PLACEHOLDER = "data:image/svg+xml;base64," + base64.b64encode(
    (
        '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="750">'
        '<rect width="100%" height="100%" fill="#14162a"/>'
        '<text x="50%" y="50%" fill="#4b5170" font-size="36" '
        'font-family="sans-serif" text-anchor="middle">No poster</text></svg>'
    ).encode()
).decode()

EMPTY_ICON = (
    '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#3a4560" '
    'stroke-width="1.5" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 17.5 L6.8 8.5 L17.2 8.5 Z"/></svg>'
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

.stApp {
    background: radial-gradient(ellipse 90% 45% at 50% 0%, #1b1038 0%, #0c0b19 50%, #06060b 100%);
    background-attachment: fixed;
    font-family: 'Space Grotesk', sans-serif;
}
header[data-testid="stHeader"] {background: transparent;}
footer {visibility: hidden;}
.block-container {max-width: 1260px; padding-top: 2.5rem; padding-bottom: 4rem;}

.wn-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.9rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.1;
    display: inline-block;
    background: linear-gradient(90deg, #1fd1d1 0%, #5b6ee1 50%, #8b2fc9 100%);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.wn-sub {
    font-family: 'Space Grotesk', sans-serif;
    text-transform: uppercase; letter-spacing: 0.18em; font-size: 0.72rem;
    color: #5f7bb5; margin-top: 1rem;
}
.wn-rule {height: 1px; background: rgba(255,255,255,0.08); margin: 1.6rem 0 2.2rem 0;}

[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(25,230,198,0.35) !important;
    border-radius: 14px !important; min-height: 3rem;
    backdrop-filter: blur(8px);
    transition: border-color .2s, box-shadow .2s;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
    border-color: #19e6c6 !important;
    box-shadow: 0 0 0 3px rgba(25,230,198,0.15), 0 0 24px rgba(25,230,198,0.18) !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #f4f4fb !important; font-family: 'Space Grotesk', sans-serif; font-size: 1rem;
}
[data-testid="stSelectbox"] input::placeholder {color: #5f7bb5 !important; opacity: 1;}
[data-testid="stSelectbox"] div[data-baseweb="select"] svg {fill: #19e6c6 !important;}
div[data-baseweb="popover"] ul[role="listbox"] {
    background: #0d0f1b !important; border: 1px solid rgba(25,230,198,0.25);
    border-radius: 14px; box-shadow: 0 16px 40px rgba(0,0,0,0.6);
}
div[data-baseweb="popover"] li[role="option"] {
    background: transparent !important; color: #c9cbe0 !important;
    font-family: 'Space Grotesk', sans-serif; border-radius: 8px;
}
div[data-baseweb="popover"] li[role="option"]:hover,
div[data-baseweb="popover"] li[role="option"][aria-selected="true"] {
    background: rgba(25,230,198,0.12) !important; color: #19e6c6 !important;
}
[data-testid="stSlider"] [data-testid="stWidgetLabel"] p,
[data-testid="stSlider"] label {color: #6f86b8 !important; font-size: 0.85rem;}
[data-testid="stSlider"] [role="slider"] {background-color: #e4572e !important; box-shadow: none !important;}
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {color: #e4572e !important;}

.wn-empty {text-align: center; margin-top: 5.5rem; padding-bottom: 4rem;}
.wn-empty p {color: #4a5a85; font-size: 0.95rem; margin-top: 1.1rem;}

.wn-section {
    display: flex; justify-content: space-between; align-items: baseline;
    margin: 2.8rem 0 1.2rem 0;
}
.wn-section-title {font-size: 1.25rem; font-weight: 700; color: #f4f4fb;}
.wn-section-title span {color: #19e6c6;}
.wn-mode {
    font-family: 'Space Mono', monospace; font-size: 0.68rem;
    letter-spacing: 0.08em; color: #6f86b8;
}

.wn-card {
    background: #0d0f1b; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px; padding: 12px 12px 16px 12px;
    transition: transform .2s, border-color .2s, box-shadow .2s;
}
.wn-card:hover {
    transform: translateY(-5px); border-color: rgba(25,230,198,0.45);
    box-shadow: 0 12px 28px rgba(0,0,0,0.5);
}
a.wn-link, a.wn-link:hover, a.wn-link:focus, a.wn-link:visited {
    display: block; text-decoration: none !important; color: inherit !important; outline: none;
}
.wn-poster {display: block; position: relative;}
.wn-poster img {
    width: 100%; aspect-ratio: 2 / 3; object-fit: cover;
    border-radius: 12px; display: block; margin: 0;
}
.wn-badge {
    position: absolute; top: 10px; right: 10px;
    font-family: 'Space Mono', monospace; font-size: 0.68rem; font-weight: 700;
    color: #19e6c6; background: rgba(6,10,20,0.82); border: 1px solid #19e6c6;
    border-radius: 8px; padding: 0.25rem 0.5rem; letter-spacing: 0.04em;
}
.wn-card-title {
    display: block; margin-top: 0.9rem; padding: 0 0.3rem; font-weight: 700;
    font-size: 1.02rem; color: #f4f4fb; white-space: nowrap;
    overflow: hidden; text-overflow: ellipsis;
}
.wn-card-genres {display: block; margin-top: 0.3rem; padding: 0 0.3rem; color: #6c7391; font-size: 0.8rem;}

a.wn-back {
    color: #19e6c6 !important; font-weight: 700; font-size: 0.9rem;
    text-decoration: none !important;
}
a.wn-back:hover {text-decoration: underline !important;}
.wn-poster-card {
    background: #0d0f1b; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 22px; padding: 10px; margin-top: 1.6rem;
}
.wn-poster-card img {
    width: 100%; aspect-ratio: 2 / 3; object-fit: cover;
    border-radius: 16px; display: block;
}
.wn-info {
    background: linear-gradient(135deg, #150f2b 0%, #0b0b16 100%);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 28px;
    padding: 2.2rem 2.4rem; margin-top: 1.6rem;
}
.wn-info-title {font-size: 3rem; font-weight: 700; color: #f6f6ff; line-height: 1.1;}
.wn-tagline {font-style: italic; color: #6c7391; margin: 0.6rem 0 1.2rem 0;}
.wn-chip {
    display: inline-block; padding: 0.3rem 0.8rem; margin: 0 0.5rem 0.5rem 0;
    border-radius: 8px; background: rgba(124,58,237,0.18);
    border: 1px solid rgba(124,58,237,0.55); color: #d8c8ff; font-size: 0.82rem;
}
.wn-meta {
    font-family: 'Space Mono', monospace; font-size: 0.8rem; font-weight: 700;
    color: #19e6c6; margin: 1rem 0 1.3rem 0;
}
.wn-sep {color: #4a5070; margin: 0 0.8rem;}
.wn-overview {color: #c9cbe0; line-height: 1.7; font-size: 1rem;}
.wn-director {margin-top: 1.5rem; font-size: 0.88rem; color: #8a90ad;}
.wn-director b {color: #ffffff;}
.wn-talent-label {
    font-family: 'Space Mono', monospace; font-size: 0.72rem; letter-spacing: 0.08em;
    color: #7b819d; margin: 1.4rem 0 0.5rem 0;
}
.wn-talent {
    background: #0e1019; border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px; padding: 0.7rem 0.5rem; text-align: center;
}
.wn-talent-name {font-weight: 700; color: #f4f4fb; font-size: 0.88rem;}
.wn-talent-role {color: #7b819d; font-size: 0.7rem; margin-top: 0.3rem;}
</style>
"""


def get_api_key():
    key = API_KEY
    if not key:
        try:
            key = st.secrets.get("TMDB_API_KEY", "")
        except Exception:
            key = ""
    return str(key or os.environ.get("TMDB_API_KEY", "")).strip()


def locate(name):
    for folder in DATA_DIRS:
        if (folder / name).exists():
            return folder / name
    return DATA_DIRS[0] / name


@st.cache_resource(show_spinner="Loading movie data...")
def load_data():
    with open(locate("movies_dict.pkl"), "rb") as f:
        movies = pd.DataFrame(pickle.load(f))
    with open(locate("similarity.pkl"), "rb") as f:
        similarity = np.asarray(pickle.load(f))
    return movies, similarity


def affinity(score, best):
    if best <= 0:
        return 0
    return int(min(98, max(0, round(score / best * 98))))


def recommend(movies, similarity, title, offset=0, count=NUM_RECOMMENDATIONS):
    ids = movies["id"].to_numpy()
    titles = movies["title"].to_numpy()
    matches = np.flatnonzero(titles == title)
    if len(matches) == 0:
        return []
    idx = int(matches[0])
    scores = similarity[idx]
    order = np.argsort(-scores, kind="stable")
    seen = {int(ids[idx])}
    ranked = []
    for j in order:
        movie_id = int(ids[j])
        if movie_id in seen:
            continue
        seen.add(movie_id)
        ranked.append((movie_id, str(titles[j]), float(scores[j])))
        if len(ranked) == offset + count:
            break
    if not ranked:
        return []
    best = ranked[0][2]
    return [(m, t, affinity(s, best)) for m, t, s in ranked[offset:offset + count]]


def empty_movie():
    return {
        "title": None,
        "tagline": None,
        "overview": None,
        "release_date": None,
        "runtime": None,
        "vote_average": None,
        "genres": [],
        "poster": POSTER_PLACEHOLDER,
        "cast": [],
        "directors": [],
    }


def parse_movie(data):
    credits = data.get("credits") or {}
    cast = [
        (c.get("name", ""), c.get("character", "") or "")
        for c in (credits.get("cast") or [])[:5]
        if c.get("name")
    ]
    directors = list(
        dict.fromkeys(
            c["name"]
            for c in (credits.get("crew") or [])
            if c.get("job") == "Director" and c.get("name")
        )
    )
    path = data.get("poster_path")
    return {
        "title": data.get("title") or None,
        "tagline": data.get("tagline") or None,
        "overview": data.get("overview") or None,
        "release_date": data.get("release_date") or None,
        "runtime": data.get("runtime") or None,
        "vote_average": data.get("vote_average") or None,
        "genres": [g["name"] for g in (data.get("genres") or []) if g.get("name")],
        "poster": IMG_POSTER + path if path else POSTER_PLACEHOLDER,
        "cast": cast,
        "directors": directors,
    }


def request_movie(movie_id, api_key):
    headers = {}
    params = {"language": "en-US", "append_to_response": "credits"}
    if api_key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        params["api_key"] = api_key
    for attempt in range(2):
        try:
            response = requests.get(
                f"{TMDB_API}/movie/{movie_id}", params=params, headers=headers, timeout=5
            )
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 1:
                raise
            continue
        if response.status_code == 404:
            return empty_movie()
        response.raise_for_status()
        return parse_movie(response.json())


@st.cache_resource(show_spinner=False)
def movie_cache():
    return {}


def cached_movie(movie_id, api_key, store):
    entry = store.get(movie_id)
    if entry and time.time() < entry[0]:
        return entry[1]
    try:
        data = request_movie(movie_id, api_key)
        store[movie_id] = (time.time() + 60 * 60 * 24, data)
    except (requests.RequestException, ValueError):
        data = empty_movie()
        store[movie_id] = (time.time() + 60, data)
    return data


def load_movies(ids, api_key):
    ids = [int(i) for i in ids]
    if not api_key:
        return [empty_movie() for _ in ids]
    store = movie_cache()
    with ThreadPoolExecutor(max_workers=len(ids) or 1) as pool:
        return list(pool.map(lambda i: cached_movie(i, api_key, store), ids))


def esc(value):
    return html.escape(str(value))


def render_header():
    st.markdown(
        '<div class="wn-brand">WatchNext</div>'
        '<div class="wn-sub">VECTOR SIMILARITY &amp; LATENT CLUSTER DISCOVERY</div>'
        '<div class="wn-rule"></div>',
        unsafe_allow_html=True,
    )


def card_html(movie_id, title, score, meta, query, dial):
    href = f"?movie={movie_id}&q={quote_plus(query)}&dial={quote_plus(dial)}"
    genres = " • ".join(meta["genres"][:2])
    return (
        '<div class="wn-card">'
        f'<a class="wn-link" href="{esc(href)}" target="_self">'
        f'<span class="wn-poster"><img src="{esc(meta["poster"])}" alt="{esc(title)}">'
        '</span>'
        f'<span class="wn-card-title">{esc(title)}</span>'
        f'<span class="wn-card-genres">{esc(genres) if genres else "&nbsp;"}</span></a></div>'
    )


def home_page(movies, similarity, api_key):
    titles = sorted(movies["title"].dropna().unique().tolist(), key=str.casefold)
    if "search" not in st.session_state:
        query = st.query_params.get("q")
        st.session_state["search"] = query if query in titles else None
    if "dial" not in st.session_state:
        dial_param = st.query_params.get("dial")
        st.session_state["dial"] = dial_param if dial_param in DIAL else "Closest"

    left, right = st.columns([3.3, 1], gap="large")
    with left:
        selected = st.selectbox(
            "Search for a movie",
            options=titles,
            index=None,
            key="search",
            placeholder="Search any film…",
            label_visibility="collapsed",
        )
    with right:
        dial = st.select_slider(
            "Discovery Dial",
            options=list(DIAL),
            key="dial",
            help="Slide right to move past the obvious matches and surface less similar films.",
        )

    st.query_params["dial"] = dial

    if not selected:
        st.query_params.pop("q", None)
        st.markdown(
            f'<div class="wn-empty">{EMPTY_ICON}'
            "<p>Input an anchor film to calculate cosine coordinates and affinity scores.</p></div>",
            unsafe_allow_html=True,
        )
        return

    st.query_params["q"] = selected

    mode_label, offset = DIAL[dial]
    recs = recommend(movies, similarity, selected, offset)
    metas = load_movies([m for m, _, _ in recs], api_key)

    st.markdown(
        '<div class="wn-section">'
        f'<div class="wn-section-title">Kinetic Orbit for <span>{esc(selected)}</span></div>'
        f'<div class="wn-mode">DISCOVERY MODE: {mode_label}</div></div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(NUM_RECOMMENDATIONS, gap="large")
    for col, (movie_id, title, score), meta in zip(cols, recs, metas):
        with col:
            st.markdown(
                card_html(movie_id, title, score, meta, selected, dial),
                unsafe_allow_html=True,
            )


def detail_page(movies, api_key, movie_id):
    back_query = st.query_params.get("q", "")
    back_dial = st.query_params.get("dial", "")
    params = []
    if back_query:
        params.append(f"q={quote_plus(back_query)}")
    if back_dial in DIAL:
        params.append(f"dial={quote_plus(back_dial)}")
    back_href = "?" + "&".join(params)

    st.markdown(
        f'<div><a class="wn-back" href="{esc(back_href)}" target="_self">← Return to Radar Matrix</a></div>',
        unsafe_allow_html=True,
    )

    local = movies[movies["id"] == movie_id]
    local_title = str(local.iloc[0]["title"]) if not local.empty else "Unknown movie"
    meta = load_movies([movie_id], api_key)[0]
    title = meta["title"] or local_title

    left, right = st.columns([1, 2.55], gap="large")

    with left:
        st.markdown(
            f'<div class="wn-poster-card"><img src="{esc(meta["poster"])}" alt="{esc(title)}"></div>',
            unsafe_allow_html=True,
        )

    with right:
        body = f'<div class="wn-info-title">{esc(title)}</div>'
        if meta["tagline"]:
            body += f'<div class="wn-tagline">{esc(meta["tagline"])}</div>'
        if meta["genres"]:
            body += "".join(f'<span class="wn-chip">{esc(g)}</span>' for g in meta["genres"])

        facts = []
        if meta["vote_average"]:
            facts.append(f"⭐ {float(meta['vote_average']):.1f}/10")
        if meta["runtime"]:
            facts.append(f"⏱ {float(meta['runtime']):.1f} MIN")
        if meta["release_date"]:
            facts.append(f"📆 {esc(str(meta['release_date'])[:4])}")
        if facts:
            body += '<div class="wn-meta">' + '<span class="wn-sep">|</span>'.join(facts) + "</div>"

        body += f'<div class="wn-overview">{esc(meta["overview"] or "No description available.")}</div>'
        if meta["directors"]:
            body += f'<div class="wn-director"><b>Directorial Command:</b> {esc(", ".join(meta["directors"]))}</div>'

        st.markdown(f'<div class="wn-info">{body}</div>', unsafe_allow_html=True)

        if meta["cast"]:
            st.markdown('<div class="wn-talent-label">KEY TALENT ORBIT:</div>', unsafe_allow_html=True)
            talent_cols = st.columns(5, gap="small")
            for col, (name, character) in zip(talent_cols, meta["cast"]):
                role = f'<div class="wn-talent-role">{esc(character)}</div>' if character else ""
                with col:
                    st.markdown(
                        f'<div class="wn-talent"><div class="wn-talent-name">{esc(name)}</div>{role}</div>',
                        unsafe_allow_html=True,
                    )


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    render_header()

    missing = [n for n in ("movies_dict.pkl", "similarity.pkl") if not locate(n).exists()]
    if missing:
        st.error(f"Missing recommendation data files: {', '.join(missing)}")
        st.stop()

    api_key = get_api_key()
    movies, similarity = load_data()

    movie_param = st.query_params.get("movie")
    if movie_param and str(movie_param).isdigit():
        detail_page(movies, api_key, int(movie_param))
    else:
        home_page(movies, similarity, api_key)


if __name__ == "__main__":
    main()
