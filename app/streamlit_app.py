import streamlit as st
import pandas as pd
import joblib
import requests
import time
import numpy as np
import html
import base64
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from scipy.sparse import load_npz
from rapidfuzz import process 
import streamlit.components.v1 as components

st.set_page_config(page_title="YANIME", page_icon="✦", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>           
    :root { color-scheme: dark; }
    [data-testid="stAppViewContainer"] { background: radial-gradient(circle at 65% -10%, #21113c 0%, #090a12 42%, #06070c 100%); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1540px; padding-top: 2.25rem; animation: page-enter .42s ease-out; }
    [data-testid="stTextInput"] input, [data-baseweb="select"] > div { border-radius: 10px !important; background: #11121b !important; border-color: #393746 !important; }
    [data-testid="stTextInput"] input { min-height: 48px; color: #f8f7ff !important; }
    [data-testid="stButton"] button { border-radius: 10px; min-height: 42px; font-weight: 700; }
    [data-testid="stButton"] button[kind="primary"] { border: 0; background: linear-gradient(120deg, #6c37f5, #9a55ff); color: white; }
    [data-testid="stVerticalBlockBorderWrapper"] { background: linear-gradient(115deg, rgba(28, 27, 41, .95), rgba(10, 11, 17, .88)); border-color: rgba(148, 112, 255, .26); border-radius: 16px; }
    [data-testid="stImage"] img { border-radius: 12px; transition: transform .3s ease, filter .3s ease; }
    [data-testid="stImage"] img:hover { transform: scale(1.025); filter: brightness(1.08); }
    .brand-name { font-size: 2rem; font-weight: 800; letter-spacing: -.08rem; margin: 0; color: #f4f2ff; }
    .brand-name span { color: #8c54ff; }
    /* Change 29 - hide retained landing widgets as soon as the results view starts rendering. */
    [data-testid="stMainBlockContainer"]:has(.yanime-results-active) .st-key-yanime_landing { display: none; }
    .brand-tagline { color: #a7a2b6; margin: .1rem 0 2rem; font-size: .9rem; }
    .rail-label { color: #a7a2b6; font-size: .72rem; font-weight: 700; letter-spacing: .05rem; text-transform: uppercase; margin: 1.6rem 0 .25rem; }
    .rail-about { color: #aaa7b7; font-size: .86rem; line-height: 1.55; }
    @keyframes page-enter { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
</style>
""", unsafe_allow_html=True)

# Change 1 - use paths relative to this file, so the app works after the project is moved.
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data" / "processed"

# Change 11 - cache shared models and local data, preventing reloads on Streamlit reruns.
@st.cache_resource(show_spinner="Loading recommendation resources...")
def load_resources():
    knn_model = joblib.load(MODELS_DIR / "knn_model.pkl")
    sparse_matrix = load_npz(MODELS_DIR / "sparse_matrix.npz")
    ani_to_index = joblib.load(MODELS_DIR / "ani_to_index.pkl")
    index_to_ani = joblib.load(MODELS_DIR / "index_to_ani.pkl")
    ind = joblib.load(MODELS_DIR / "ind.pkl")
    top_sim = joblib.load(MODELS_DIR / "top_sim.pkl")
    content_anime_index = joblib.load(MODELS_DIR / "content_anime_index.pkl")

    # Change 2 - prepare local metadata as a reliable fallback for ratings, episodes, and genres.
    anime_catalog = pd.read_csv(DATA_DIR / "Acleaned.csv")
    anime_catalog["name"] = anime_catalog["name"].str.lower()
    anime_catalog = anime_catalog.drop_duplicates(subset="name").set_index("name")

    # Change 22 - load the project-provided horizontal reference image once for the landing hero.
    # Change 31 - resolve the tracked JPEG from the checkout on Windows and Linux.
    landing_image_path = PROJECT_DIR / "screenshots" / "download.jpg"
    landing_image = base64.b64encode(landing_image_path.read_bytes()).decode("utf-8") if landing_image_path.exists() else None

    # Change 12 - rank broadly liked anime from local quality and user-rating volume.
    rating_counts = pd.Series(
        np.diff(sparse_matrix.indptr),
        index=[index_to_ani[row] for row in range(sparse_matrix.shape[0])],
        name="user_rating_count",
    )
    popular_anime = anime_catalog.join(rating_counts, how="left")
    popular_anime["user_rating_count"] = popular_anime["user_rating_count"].fillna(0)
    rating_score = (popular_anime["rating"] - popular_anime["rating"].min()) / (
        popular_anime["rating"].max() - popular_anime["rating"].min()
    )
    rating_volume = np.log1p(popular_anime["user_rating_count"])
    volume_score = (rating_volume - rating_volume.min()) / (rating_volume.max() - rating_volume.min())
    popular_anime["community_score"] = 0.5 * rating_score + 0.5 * volume_score
    popular_anime = popular_anime.sort_values("community_score", ascending=False)
    return {
        "knn_model": knn_model,
        "sparse_matrix": sparse_matrix,
        "ani_to_index": ani_to_index,
        "index_to_ani": index_to_ani,
        "ind": ind,
        "top_sim": top_sim,
        "content_anime_index": content_anime_index,
        "anime_catalog": anime_catalog,
        "popular_anime": popular_anime,
        "landing_image": landing_image,
    }


resources = load_resources()
knn_model = resources["knn_model"]
sparse_matrix = resources["sparse_matrix"]
ani_to_index = resources["ani_to_index"]
index_to_ani = resources["index_to_ani"]
ind = resources["ind"]
top_sim = resources["top_sim"]
content_anime_index = resources["content_anime_index"]
anime_catalog = resources["anime_catalog"]
popular_anime = resources["popular_anime"]
landing_image = resources["landing_image"]

# Change 3 - Jikan's discontinued public endpoint is replaced by Jikan-Edge.
ANIME_API_BASE_URL = "https://jikan.lucashdo.com/v1"
REQUEST_TIMEOUT_SECONDS = 10
MAX_API_RETRIES = 2
REQUEST_INTERVAL_SECONDS = 0.4

# Change 25 - reuse recommendation calculations for repeated titles/counts/weights.
@st.cache_data(ttl=86400, max_entries=256, show_spinner=False)
def content_based_recc(anime_name,no_reccom=50):
    index=ind[anime_name]
    sim_scores=top_sim[index][:no_reccom]
    recomm=[]
    for ani_index, score in sim_scores:
        recomm.append({"Name":content_anime_index[ani_index],"score":float(score)})
    return pd.DataFrame(recomm)

@st.cache_data(ttl=86400, max_entries=256, show_spinner=False)
def knn_recc(ani_name, no_recc=50):
    if ani_name not in ani_to_index:
        return None
    ani_index = ani_to_index[ani_name]
    distance, index = knn_model.kneighbors(sparse_matrix[ani_index],n_neighbors=no_recc + 1)
    recco = []
    for i in range(1, len(distance.flatten())):
        recommended_index = int(index.flatten()[i])
        recommended_anime = index_to_ani[recommended_index]
        distance_value = float(distance.flatten()[i])
        correct_distance_value=1-distance_value
        recco.append({"Name": recommended_anime,"Distance":correct_distance_value})
    return pd.DataFrame(recco)

@st.cache_data(ttl=86400, max_entries=256, show_spinner=False)
def hybrid(ani_name,no_recomm=10,collab_weight=0.75,content_weight=0.25):
    content_dataframe=content_based_recc(ani_name,no_reccom=50)
    collab_dataframe=knn_recc(ani_name,no_recc=50)
    hybrid_dataframe=pd.merge(content_dataframe,collab_dataframe,on="Name",how="outer")
    hybrid_dataframe["score"]=hybrid_dataframe["score"].fillna(0)
    hybrid_dataframe["Distance"]=hybrid_dataframe["Distance"].fillna(0)
    hybrid_dataframe["hybrid_score"]=(collab_weight*hybrid_dataframe["Distance"]+content_weight*hybrid_dataframe["score"])
    hybrid_dataframe=hybrid_dataframe.sort_values(by="hybrid_score",ascending=False)
    # hybrid_dataframe=hybrid_dataframe.drop_duplicates(subset="Name")
    return hybrid_dataframe.head(no_recomm)

# Change 13 - retain the candidate and its score so the UI can ask the user to confirm weak matches.
MATCH_THRESHOLD = 93
def fuzzy(input,anime_list):
    return process.extractOne(input, anime_list)

# Change 26 - persistent metadata cache with explicit expiry; Streamlit disk persistence
# does not enforce TTL. SQLite keeps this cache on the project drive across restarts.
API_CACHE_PATH = PROJECT_DIR / ".cache" / "anime_metadata.sqlite3"
# Change 28 - expire successful metadata one hour after fetching, including across restarts.
API_CACHE_TTL = 3600

def metadata_cache(ani_name, value=None):
    try:
        API_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(API_CACHE_PATH, timeout=5)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS metadata (provider TEXT, title TEXT, fetched REAL, payload TEXT, PRIMARY KEY (provider, title))")
            now = time.time()
            connection.execute("DELETE FROM metadata WHERE fetched <= ? OR fetched > ?", (now - API_CACHE_TTL, now))
            if value is not None:
                if value.get("api_error"):
                    return None
                connection.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?, ?, ?)",
                                   (ANIME_API_BASE_URL, ani_name, now, json.dumps(value, default=str)))
                return None
            row = connection.execute("SELECT payload FROM metadata WHERE provider = ? AND title = ?",
                                     (ANIME_API_BASE_URL, ani_name)).fetchone()
            if row:
                cached = json.loads(row[0])
                if isinstance(cached, dict) and not cached.get("api_error") and all(
                    field in cached for field in ("poster", "score", "episodes", "genre", "api_error")
                ):
                    return cached
    except (OSError, sqlite3.Error, ValueError, TypeError):
        # Cache failures must not prevent online requests or local fallback rendering.
        pass
    return None

# Change 27 - no decorator here: failed requests/fallbacks must never enter a cache.
def ani_data(ani_name):
    ani_name = ani_name.casefold().strip()
    cached = metadata_cache(ani_name)
    if cached is not None:
        return cached
    local_anime = anime_catalog.loc[ani_name] if ani_name in anime_catalog.index else None
    fallback = {
        "poster": None,
        "score": float(local_anime["rating"]) if local_anime is not None else "Not available",
        "episodes": local_anime["episodes"] if local_anime is not None else "Not available",
        "genre": local_anime["genre"] if local_anime is not None else "Not available",
        "api_error": None,
    }
    # Change 10 - search the provider by anime name instead of assuming local IDs match its IDs.
    url = f"{ANIME_API_BASE_URL}/anime"
    last_error = "Unknown API error"
    for attempt in range(MAX_API_RETRIES + 1):
        try:
            # Change 6 - pace uncached requests to avoid provider rate-limit bursts.
            time.sleep(REQUEST_INTERVAL_SECONDS)
            response = requests.get(url, params={"q": ani_name}, timeout=REQUEST_TIMEOUT_SECONDS)
            if response.status_code == 429:
                last_error = "The metadata provider is busy (HTTP 429)."
                retry_after = float(response.headers.get("Retry-After", REQUEST_INTERVAL_SECONDS))
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            search_results = response.json()["data"]
            # Prefer an exact title match so a similar title does not supply incorrect metadata.
            anime = next(
                (item for item in search_results if item.get("title", "").casefold() == ani_name.casefold()),
                search_results[0] if search_results else None,
            )
            if anime is None:
                raise KeyError("No matching anime was returned by the metadata provider.")
            images = anime.get("images") or {}
            fallback.update({
                "poster": anime.get("imageUrl") or images.get("medium") or images.get("large"),
                "score": anime.get("score") or fallback["score"],
                "episodes": anime.get("episodes") or fallback["episodes"],
                "genre": ", ".join(item["name"] for item in anime.get("genres", []) if item.get("name")) or fallback["genre"],
            })
            metadata_cache(ani_name, fallback)
            return fallback
        except (requests.exceptions.RequestException, ValueError, KeyError, TypeError) as error:
            last_error = str(error)
            if attempt < MAX_API_RETRIES:
                time.sleep(REQUEST_INTERVAL_SECONDS * (attempt + 1))

    # Change 5 - preserve local metadata and return a diagnostic instead of silently hiding it.
    fallback["api_error"] = f"Online metadata could not load: {last_error}"
    return fallback

def get_poster(anime_name):
    data=ani_data(anime_name)
    return data["poster"]

# Change 21 - restore the five-card animated carousel that was missing from the saved app file.
CARDS_PER_PAGE = 5
def render_recommendation_carousel(title, recommendations, carousel_key):
    total_recommendations = len(recommendations)
    if total_recommendations == 0:
        return

    card_markup = []
    for _, row in recommendations.iterrows():
        anime_name = str(row["Name"])
        poster = get_poster(anime_name)
        poster_markup = (
            f'<img src="{html.escape(str(poster), quote=True)}" alt="{html.escape(anime_name)} poster">'
            if poster else '<div class="missing-poster">Poster unavailable</div>'
        )
        card_markup.append(
            '<article class="anime-card">'
            f'{poster_markup}'
            f'<p>{html.escape(anime_name.upper())}</p>'
            '</article>'
        )

    component_id = html.escape(carousel_key, quote=True)
    components.html(
        f'''<style>
            * {{ box-sizing: border-box; }}
            body {{ margin: 0; background: transparent; color: #fafafa; font-family: sans-serif; }}
            .carousel-shell {{ width: 100%; }}
            .carousel-heading {{ display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }}
            .carousel-heading h3 {{ flex: 1; margin: 0; font-size: 1.2rem; }}
            .carousel-heading span {{ color: #a6a6b0; font-size: 0.8rem; white-space: nowrap; }}
            .carousel-layout {{ display: flex; align-items: center; gap: 8px; }}
            .arrow {{ width: 34px; height: 34px; border: 1px solid #51515d; border-radius: 50%; background: #20212a; color: white; cursor: pointer; font-size: 1rem; }}
            .arrow:disabled {{ opacity: 0.28; cursor: not-allowed; }}
            .viewport {{ flex: 1; overflow: hidden; }}
            .track {{ display: flex; transition: transform 420ms cubic-bezier(.22,.61,.36,1); will-change: transform; }}
            .anime-card {{ flex: 0 0 20%; min-width: 0; padding: 0 6px; }}
            .anime-card img, .missing-poster {{ width: 100%; height: 230px; object-fit: cover; border-radius: 9px; background: #252631; }}
            .missing-poster {{ display: grid; place-items: center; color: #aaa; font-size: 0.8rem; text-align: center; padding: 8px; }}
            .anime-card p {{ margin: 7px 0 0; font-size: 0.76rem; font-weight: 600; line-height: 1.35; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }}
        </style>
        <section class="carousel-shell" id="{component_id}">
            <div class="carousel-heading">
                <h3>{html.escape(title)}</h3>
                <span class="page-label"></span>
            </div>
            <div class="carousel-layout">
                <button class="arrow previous" aria-label="Previous recommendations">◀</button>
                <div class="viewport"><div class="track">{''.join(card_markup)}</div></div>
                <button class="arrow next" aria-label="Next recommendations">▶</button>
            </div>
        </section>
        <script>
            const shell = document.getElementById("{component_id}");
            const cardsPerPage = {CARDS_PER_PAGE};
            const totalCards = {total_recommendations};
            const totalPages = Math.ceil(totalCards / cardsPerPage);
            let currentPage = 0;
            const track = shell.querySelector('.track');
            const viewport = shell.querySelector('.viewport');
            const previous = shell.querySelector('.previous');
            const next = shell.querySelector('.next');
            const label = shell.querySelector('.page-label');
            function updateCarousel() {{
                track.style.transform = `translateX(-${{currentPage * viewport.clientWidth}}px)`;
                previous.disabled = currentPage === 0;
                next.disabled = currentPage === totalPages - 1;
                const first = currentPage * cardsPerPage + 1;
                const last = Math.min((currentPage + 1) * cardsPerPage, totalCards);
                label.textContent = totalPages > 1 ? `Recommendations ${{first}}-${{last}} of ${{totalCards}}` : '';
            }}
            previous.addEventListener('click', () => {{ if (currentPage > 0) {{ currentPage--; updateCarousel(); }} }});
            next.addEventListener('click', () => {{ if (currentPage < totalPages - 1) {{ currentPage++; updateCarousel(); }} }});
            window.addEventListener('resize', updateCarousel);
            updateCarousel();
        </script>''',
        height=350,
        scrolling=False,
    )

def render_recommendations(matched_ani, top_n):
    hero_banner=ani_data(matched_ani)
    column1,column2=st.columns([1,3])
    with column1:
        # Change 14 - avoid rendering an invalid image when online poster data is unavailable.
        if hero_banner["poster"]:
            st.image(hero_banner["poster"],width=250)
    with column2:
        st.title(matched_ani.title())
        st.write(f"⭐ {hero_banner['score']}")
        st.write(f"🎬 {hero_banner['episodes']} Episodes")
        st.write(f"🎭 {hero_banner['genre']}")
    st.divider()
    if hero_banner["api_error"]:
        st.warning(f"{hero_banner['api_error']} Showing locally stored anime details instead.")

    content_result=content_based_recc(matched_ani,top_n)
    knn_result=knn_recc(matched_ani,top_n)
    hybrid_result=hybrid(matched_ani,top_n)
    if content_result is None or knn_result is None or hybrid_result is None:
        st.error("Anime not found!")
        return

    render_recommendation_carousel(
        f"Anime similar to {matched_ani.title()}", content_result, "content_carousel"
    )
    render_recommendation_carousel("People also like", knn_result, "knn_carousel")
    render_recommendation_carousel("Top picks", hybrid_result, "hybrid_carousel")

def render_popular_anime():
    # Change 15 - show a local, general-purpose fallback when the user rejects a weak match.
    st.subheader("What most of the users like")
    # st.caption("Ranked equally by anime rating and the number of user ratings in this dataset.")
    top_ten = popular_anime.head(10)
    for row_number in range(0, len(top_ten), 5):
        cols=st.columns(5)
        for rank, (col, (anime_name, row)) in enumerate(
            zip(cols, top_ten.iloc[row_number:row_number + 5].iterrows()), start=row_number + 1
        ):
            with col:
                st.markdown(f"### {rank}")
                # Change 16 - enrich locally ranked titles with cached provider poster metadata.
                poster = get_poster(anime_name)
                if poster:
                    st.image(poster)
                st.caption(anime_name.upper())
                st.write(f"⭐ {row['rating']:.2f}")
                st.write(f"👥 {int(row['user_rating_count']):,} user ratings")

ani_list = list(ani_to_index.keys())

# Change 23 - use one search action for the landing page and the compact results rail.
def submit_search(ani_input):
    normalized_input = ani_input.casefold().strip()
    if not normalized_input:
        st.session_state.search_error = "Enter an anime name to receive recommendations."
        st.rerun()

    st.session_state.pop("pending_match", None)
    st.session_state.pop("selected_anime", None)
    st.session_state.pop("show_popular", None)
    st.session_state.pop("search_error", None)
    match = fuzzy(normalized_input, ani_list)
    if match is None:
        st.session_state.search_error = "No titles are available in the recommendation dataset."
    elif match[1] >= MATCH_THRESHOLD:
        st.session_state.selected_anime = match[0]
    else:
        st.session_state.pending_match = {"title": match[0], "score": match[1]}
    st.rerun()

def render_search_controls(button_key):
    ani_input = st.text_input(
        "Search anime", key="anime_query", placeholder="Try Death Note, Naruto, Steins;Gate…"
    )
    top_n = st.selectbox("Recommendation count", [5, 10, 15], key="recommendation_count")
    if st.button("Recommend", key=button_key, type="primary", use_container_width=True):
        submit_search(ani_input)
    return top_n

def render_landing_page():
    background = (
        f"url('data:image/jpeg;base64,{landing_image}')" if landing_image else
        "radial-gradient(circle at 70% 20%, #41236e, #0a0b13 65%)"
    )
    components.html(
        f'''<style>
            body {{ margin: 0; background: transparent; color: #fff; font-family: sans-serif; }}
            .landing {{ height: 355px; border: 1px solid rgba(154, 104, 255, .3); border-radius: 22px; overflow: hidden; position: relative; background-image: linear-gradient(90deg, rgba(7,8,14,.96) 0%, rgba(7,8,14,.72) 42%, rgba(7,8,14,.18) 100%), {background}; background-size: cover; background-position: center; animation: hero-fade .8s ease-out; }}
            .content {{ position: absolute; inset: 0; display: flex; flex-direction: column; justify-content: flex-end; padding: 38px; }}
            .eyebrow {{ color: #bfa8ff; font-weight: 700; letter-spacing: .12em; font-size: .72rem; text-transform: uppercase; }}
            h1 {{ max-width: 640px; font-size: clamp(2.2rem, 5vw, 4.3rem); letter-spacing: -.075em; line-height: .98; margin: 10px 0 12px; }}
            p {{ max-width: 520px; color: #cfccd9; line-height: 1.5; font-size: 1rem; margin: 0; }}
            @keyframes hero-fade {{ from {{ opacity: 0; transform: scale(1.02); }} to {{ opacity: 1; transform: scale(1); }} }}
        </style>
        <section class="landing"><div class="content"><span class="eyebrow">YANIME · Personal discovery</span><h1>Find your next favorite anime.</h1><p>Discover recommendations powered by content similarity and community viewing patterns.</p></div></section>''',
        height=355,
        scrolling=False,
    )
    _, search_column, _ = st.columns([1, 1.35, 1])
    with search_column:
        st.markdown("### Start with an anime you love")
        render_search_controls("landing_recommend")
        if st.session_state.get("search_error"):
            st.error(st.session_state.search_error)

def render_pending_match():
    suggestion = st.session_state.pending_match
    st.warning(
        f"A confident match couldn't be found for what you have entered. "
        f"Did you mean \"{suggestion['title'].title()}\"?"
    )
    yes_column, no_column = st.columns(2)
    if yes_column.button("YES", key="confirm_suggestion", type="primary"):
        st.session_state.selected_anime = suggestion["title"]
        st.session_state.pop("pending_match")
        st.rerun()
    if no_column.button("NO", key="reject_suggestion"):
        st.session_state.show_popular = True
        st.session_state.pop("pending_match")
        st.rerun()

# Change 24 - switch from the landing composition to a reference-inspired left rail after a search.
has_search_state = any(
    key in st.session_state for key in ("pending_match", "selected_anime", "show_popular")
)
if not has_search_state:
    with st.container(key="yanime_landing"):
        render_landing_page()
else:
    st.markdown('<span class="yanime-results-active" hidden></span>', unsafe_allow_html=True)
    rail, results = st.columns([1.05, 4.95], gap="large")
    with rail:
        # Change 30 - use the project name in the results wordmark.
        st.markdown('<p class="brand-name">YA<span>NIME</span>✦</p>', unsafe_allow_html=True)
        st.markdown('<p class="brand-tagline">Discover. Watch. Enjoy.</p>', unsafe_allow_html=True)
        st.markdown('<p class="rail-label">Search</p>', unsafe_allow_html=True)
        top_n = render_search_controls("rail_recommend")
        st.markdown('<p class="rail-label">About</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="rail-about">YANIME blends content similarity, community rating patterns, and a hybrid score to help you find your next show.</p>',
            unsafe_allow_html=True,
        )
    with results:
        if "pending_match" in st.session_state:
            render_pending_match()
        elif st.session_state.get("selected_anime"):
            with st.spinner("Curating your recommendations..."):
                render_recommendations(st.session_state.selected_anime, top_n)
        elif st.session_state.get("show_popular"):
            render_popular_anime()

