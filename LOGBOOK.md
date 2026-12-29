# Project Logbook

## 2026-12-11 — Metadata-provider reliability update

- Reviewed the project structure, notebooks, datasets, serialized models, Streamlit application, and UI screenshot.
- Diagnosed the missing anime details and posters: the `api.jikan.moe` public API was discontinued on 2026-10-01.
- Confirmed that the prior code hid request failures by returning `None`, so the interface showed no explanation.
- **Change 1:** Replaced absolute model paths with paths derived from the Streamlit file location.
- **Change 2:** Loaded `data/processed/Acleaned.csv` as a local metadata fallback and created a normalized title-to-MAL-ID lookup.
- **Change 3:** Replaced the discontinued Jikan public API base URL with Jikan-Edge (`https://jikan.lucashdo.com/v1`).
- **Change 4:** Changed remote metadata lookups from title search to stable anime-ID requests and cached results for 24 hours.
- **Change 5:** Added retries and preserved local rating, episode, and genre data when the remote provider fails.
- **Change 6:** Added a 0.4-second delay before uncached remote requests to reduce rate-limit bursts.
- **Change 7:** Added a visible validation error for an empty anime search.
- **Change 8:** Added a visible warning when online metadata cannot be loaded and local fallback data is being used.
- **Change 9:** Populated `requirements.txt` with the application dependencies.
- **Change 10:** Replaced provider lookups by local `anime_id` with name-based searches. The app now prefers an exact title match and falls back to the first search result only when necessary.

## Follow-up work

- Run the app with `streamlit run app/streamlit_app.py` after installing the dependencies.
- If Jikan-Edge is unavailable in the future, configure a self-hosted metadata provider and update `ANIME_API_BASE_URL` in `app/streamlit_app.py`.

## 2026-12-12 — Repetition audit

- Confirmed that `app/streamlit_app.py` does **not** train either model during a user request. Training (`fit` / `fit_transform`) exists only in the notebooks.
- Found that Streamlit reruns the module after every interaction, causing the KNN model, sparse matrix, lookup artifacts, and processed anime CSV to be reloaded because they are not wrapped in `st.cache_resource`.
- Found that one Recommend action calls content and KNN recommendation functions for their separate rows, then calls both again inside the hybrid function.
- Found that poster lookup is invoked once per rendered card. `ani_data` caches duplicate title requests, but the first appearance of each distinct title still causes one remote request.

## 2026-12-12 — Startup-resource caching (Problem 1)

- **Files created:** None.
- **Change 11:** Added `load_resources()` with `@st.cache_resource` in `app/streamlit_app.py`.
- Moved all startup artifact loads into that function: KNN model, sparse matrix, mappings, precomputed content similarities, and local anime catalog.
- The cached function returns these resources once; later Streamlit reruns reuse the same in-memory objects instead of rereading the files.
- The cache will refresh when the app server restarts, the cached function changes, or the cache is manually cleared.
- **Validation:** `python -m py_compile app/streamlit_app.py` and `git diff --check` passed.

## 2026-12-13 — Missing-title and incorrect-recommendation audit

- **Files created:** None. **Code changes:** None; diagnosis only.
- Confirmed that `demon slayer` is absent from the model title dictionary.
- Confirmed that `rapidfuzz.process.extractOne("demon slayer", ani_list)` returns `demon busters: ecchi na ecchi na demon taiji the animation` with a score of 85.5.
- Root cause: the app accepts every fuzzy-match score because `fuzzy()` has no minimum-score threshold or user confirmation.
- The app passes the fuzzy-match result, rather than the user input, to hero metadata, content recommendations, KNN recommendations, and hybrid recommendations.
- This explains why searching `demon slayer` and searching the matched Demon Busters title produce the same hero and recommendations.
- The notebook output `Anime not found!` uses an exact dictionary-membership check, so it is not the same input path used by the Streamlit app.

## 2026-12-13 — Device storage and runtime-memory audit

- **Files created:** None. **Code changes:** None; diagnosis only.
- The system drive `C:` has 0 B free. The project drive `D:` has 38.45 GB free. The browser warning is therefore caused primarily by the full system drive.
- The project occupies approximately 361 MB: `data/` 184.50 MB, `models/` 64.15 MB, and `.git/` 106.92 MB.
- Largest working files: raw ratings CSV 106.24 MB, cleaned ratings CSV 76.63 MB, KNN model 43.50 MB, sparse matrix file 11.80 MB, and cached content similarities 6.65 MB.
- The Streamlit app reads only the processed anime catalog at runtime; the two ratings CSVs are retained for notebook-based training/retraining rather than the current recommendation UI.
- Git history stores 106.88 MiB of additional objects, including historic copies of large datasets/models.
- Runtime RAM: the loaded sparse matrix consumes 43.49 MiB; the persisted KNN model contains a separate fitted copy of that matrix, adding another 43.49 MiB. They are distinct objects, for about 87 MiB before other artifacts and Python/Streamlit overhead.
- No active Python/Streamlit process was running during this audit.
- No application source file references `anilist.co`; the Chrome notice naming that site is browser/site storage on the full `C:` drive, not a file-writing operation in this app.

## 2026-12-14 — Fuzzy-threshold behavior audit

- **Files created:** None. **Code changes:** None by Codex; the user added lowercased input and a 93 fuzzy-match threshold.
- Confirmed the threshold is working correctly: `demon slayer` scores 85.5, which is below 93, so `fuzzy()` returns `None`.
- Root cause of the displayed exception: the UI calls `ani_data(matched_ani)` and then `st.image(hero_banner["poster"])` even when `matched_ani` is `None`. The fallback metadata then contains `poster=None`, which Streamlit cannot render as an image.
- A missing-match guard must run immediately after `fuzzy()` and before any hero, content, KNN, or hybrid call.

## 2026-12-17 — Weak-match confirmation and popular-title fallback

- **Files created:** None.
- **Change 12:** Added a cached local popularity ranking that uses equal-weight normalized anime rating and user-rating volume from the existing sparse matrix.
- **Change 13:** Changed fuzzy matching to retain the candidate and score so the UI can branch on the configured 93 threshold.
- **Change 14:** Prevented the hero section from rendering `None` as an image if online poster metadata is unavailable.
- **Change 15:** Added a confirmation flow for below-threshold matches. YES shows the suggested anime and its recommendations; NO displays the ten locally highest-ranked titles under “What most of the users like”.
- **Validation:** `py_compile` and `git diff --check` passed. A Streamlit app test confirmed that a below-threshold `demon slayer` search displays the confirmation message and that NO displays the popularity fallback without errors.

## 2026-12-17 — Confirmation cleanup and popular-title posters

- **Files created:** None.
- **Change 16:** Added poster rendering to all ten “What most of the users like” titles. Posters use the existing cached metadata helper and configured Jikan-Edge provider.
- **Change 17:** Added `st.rerun()` after YES or NO selection, so the confirmation text and buttons are removed immediately before the selected result is displayed.
- **Validation:** `python -m py_compile app/streamlit_app.py` and `git diff --check` passed.

## 2026-12-17 — Five-card recommendation carousels

- **Files created:** None.
- **Change 18:** Replaced the three fixed five-card display loops with independent carousels. Each displays five posters at a time, keeps remaining `top_n` results off-screen, and has disabled previous/next arrows at the first and last pages.
- **Change 19:** Reset all carousel pages when the user begins a new anime search.
- **Validation:** `python -m py_compile app/streamlit_app.py` and `git diff --check` passed. A 15-item page-slicing check produced three five-card pages.

## 2026-12-17 — Animated recommendation carousels

- **Files created:** None.
- **Change 20:** Replaced static Streamlit carousel page changes with an inline HTML/CSS/JavaScript sliding track. Cards now slide left when moving forward and slide right when moving back; the arrow controls disable at the first and last pages.
- Removed the now-unneeded server-side carousel page-state reset from Change 19. The client-side carousel starts on page one whenever Streamlit renders a new result set.
- **Validation:** `python -m py_compile app/streamlit_app.py` and `git diff --check` passed.

## 2026-12-17 — Saved-code recovery

- **Files created:** None.
- **Change 21:** Restored the missing animated five-card carousel implementation after verifying that the logbook changes existed but `streamlit_app.py` had reverted to static five-column loops.
- Restored the inline HTML/CSS/JavaScript sliding track, animated previous/next arrows, disabled end-state arrows, and all three recommendation carousel call sites.
- **Validation:** `python -m py_compile app/streamlit_app.py` and `git diff --check` passed.

## 2026-12-17 — Front-end composition redesign

- **Files created:** None.
- **Change 22:** Added the existing horizontal project image as a cached, fading landing-page hero background.
- **Change 23:** Centralized search submission so the landing and the left results rail share the same search, threshold, and state behavior.
- **Change 24:** Added two visual states: a centered landing page with a hero and search controls, and a reference-inspired results page with a persistent left control rail, hero details, animated carousels, and smooth loading feedback.
- **Changes 25–28 — caching follow-up:** Added bounded, 24-hour in-memory caches for content, KNN, and hybrid recommendation results, keyed by function arguments. These recommendation caches reset when the server restarts.
- Replaced the metadata decorator with a SQLite cache under `.cache/anime_metadata.sqlite3` on the project drive. Successful metadata survives restarts; failed requests and local fallback errors are never stored. Cache keys include the provider and normalized title.
- Per the user's follow-up, metadata expires after **one hour (3600 seconds)** from fetch time. Expired records are purged on cache access; cache hits do not extend their lifetime. Poster URLs/metadata are stored, not image files.
- Added `.cache/` to `.gitignore`. No new application source files were created; the database is created automatically at runtime. Temporary verification databases were removed.
- Validation covered persistent success reuse, expiration, failure exclusion, retry after failure, syntax, and explicit SQLite connection closure on Windows. Cache read/write failures fall through to online requests/local fallback.
- **Validation:** `python -m py_compile app/streamlit_app.py` and `git diff --check` passed. A Streamlit app test confirmed the landing renders without exceptions and a below-threshold search transitions into the left-rail confirmation state.

## Git merge resolution — commit `4b35947`

- The user resolved merge conflicts in `app/streamlit_app.py` and `requirements.txt` and completed the merge of remote `main` into local `main`.
- Verified merge commit: `4b35947` (`Merge branch 'main' of https://github.com/datta6788/PROJECT1`).
- Before this logbook update, the working tree was clean, no unmerged paths remained, and local `main` matched the recorded `origin/main` tracking reference with no ahead/behind commits. No fresh remote fetch was performed.
- This follow-up edits only `LOGBOOK.md`; no application code was changed or revalidated, and no commit or push was performed by Codex.

## Loading transition and YANIME branding

- **Change 29:** Wrapped the landing view in a keyed container and hide it as soon as the results view starts rendering. Streamlit can retain dimmed widgets from the previous run while recommendations load.
- **Change 30:** Updated the results wordmark from AniReco to YANIME.

## Landing banner on Streamlit Cloud

- **Change 31:** Replaced the Windows-only banner path with the repository-relative `screenshots/download.jpg` path and corrected the embedded image type to `image/jpeg`. The image was already tracked in Git. The gradient remains available when the image file is missing.
