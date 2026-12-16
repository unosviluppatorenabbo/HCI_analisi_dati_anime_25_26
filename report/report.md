# HCI 2025–2026 Project Report: Anime Data Cleaning, Analysis & Visualisation System

**Course:** Human–Computer Interaction (Dipartimento di Informatica, Università di Torino)  
**Repository:** `HCI_analisi_dati_anime_25_26`  
**Author:** Riccardo Mercando *(update with any additional group members before submission)*

---

## Introduction

This report documents the design, implementation, and validation of a Jupyter-based data analysis and visualisation system built on the 13 MyAnimeList (MAL) CSV datasets (~4.5 GB total, 124.3 M rating rows). Our goal is to serve two distinct user personas specified in the assignment: **anime fans**, who want approachable discovery tools, character/cast lookups, and title comparisons, and **journalists (domain experts)**, who need transparent data provenance, bias-aware trend analysis, and reproducible statistics.

To keep the notebooks readable and maintainable on standard consumer hardware, we separated reusable engineering logic into an installable Python package (`solution/anime_analysis/`) and organised the user-facing experience into six sequential Jupyter notebooks (`00_data_cleaning.ipynb` through `05_interactive_explorer.ipynb`). Every technical decision is evaluated honestly below, including known limitations and data-quality anomalies uncovered during exploration.

---

## 1. Scalable Data Cleaning, Validation & Storage Pipeline

### Solution
The pipeline (`anime_analysis/cleaning.py`, `aggregates.py`, `pipeline.py`, orchestrated by `00_data_cleaning.ipynb`) converts the 12 CSV files named in the assignment, plus the additional `person_voice_works.csv` input used for voice-actor analysis, into typed, Zstandard-compressed Apache Parquet tables [4] plus six pre-computed rating aggregates.

```
13 Raw CSVs (4.5 GB) ──► Reference tables first (details, characters, people, profiles)
                     ──► Fact tables validated against clean keys (stats, works, favs, recs)
                     ──► ratings.csv streamed in 4M-row chunks ──► clean Parquet (320 MB)
                                                               └──► 6 additive aggregates (18 MB)
```

Our design relies on three architectural motivations:

1. **Dimension-first referential integrity:** Reference tables (`details`, `characters`, `person_details`, `profiles`) are cleaned before fact tables so foreign keys are validated against *clean* primary keys. In dimension tables, invalid attributes (e.g., `end_date < start_date` or implausible birth years) are **nullified** rather than dropping the entity row, preventing cascading orphan records; in fact tables (`ratings`, `favs`, `recommendations`, `*_works`), broken rows are **dropped** and logged in a reproducible `CleaningLog`.
2. **Single-pass streaming & additive aggregation:** Because `ratings.csv` is 4.5 GB (124.3 M rows), loading it into RAM with default `pandas` dtypes requires >10 GB. We stream it in 4 M-row chunks, map usernames to integer `user_id` codes on distinct categories, encode `status` as `int8`, and accumulate additive sufficient statistics (`n_entries`, `n_scored`, `score_sum`, `score_sq_sum`, completion/drop counts) per anime, per user, per gender, and per age group in the same pass.
3. **Columnar Parquet persistence:** Parquet preserves Python/Arrow list columns (`genres`, `studios`, `themes`), categorical codes, and nullable integers, reducing storage from 4.5 GB to ~375 MB and cutting notebook load times from minutes to <1 s.

*Trade-offs:* Compared with an embedded SQL database (SQLite/DuckDB), Parquet + `pandas` [3] keeps dependencies minimal, avoids SQL schema boilerplate, and integrates natively with Jupyter and `seaborn`. The trade-off is that ad-hoc row-level queries over all 122.5 M ratings still require reading `ratings.parquet` rather than hitting a B-tree index.

### Issues
Processing all 13 files surfaced concrete data-quality challenges:

- **Scale & memory:** Naive loading of `ratings.csv` exhausts RAM on standard 8–16 GB laptops.
- **Dirty formatting & types:** List columns are stored as Python-literal strings (`"['Action', 'Drama']"`), watch counts in `profiles.csv` contain thousands commas (`"2,899"`), timestamps mix ISO-8601 UTC and text formats (`"Dec 1, 2018"`), and 27,334 user birthdays omit the year (`"Sep 8"`).
- **Logical contradictions:** In `ratings.csv`, 591,820 rows marked `plan_to_watch` had watched episodes or scores; 305,737 `completed` entries had 0 watched episodes; 337,711 entries recorded activity on `Not yet aired` anime; 81,535 exceeded the anime's episode count; and 3,797,321 rows had null `is_rewatching` (imputed to `0`). Overall, 1.41 % of rating rows (1.75 M) and 0.00–0.32 % of the other 12 tables were removed.
- **Derived fields:** `details.year` is missing for 78 % of entries (populated only for TV series), requiring a unified `start_year` derived from `start_date`.

### Requirements
This pipeline directly satisfies the cleaning, correctness, and portability requirements: all 12 assignment CSVs and the additional voice-work CSV are cleaned transparently, the full pipeline finishes in **~45 seconds with <1.9 GB peak RAM**, dependencies are declared in `solution/requirements.txt` and `solution/pyproject.toml`, and an independent cross-source check between `details.score` and the cleaned mean user rating in `ratings.csv` yields **Pearson $r = 0.989$** across anime with $\ge 200$ ratings.

### Limitations
- `favs.csv` contains 186,664 `company` favourites that cannot be referentially validated because no company lookup table is provided.
- For ongoing or unknown-length anime (`episodes` is null), watched episodes are capped heuristically at 3,500 to remove sentinel glitches (`65,535`).
- The pipeline processes static snapshots in batch rather than supporting incremental updates.

---

## 2. Exploratory & Journalistic Data Analysis (Notebooks 01–04)

### Solution
Following *Tidy Data* principles [2] and audience-centred storytelling, we split the analysis into four thematic notebooks instead of one monolithic file or raw per-CSV dumps:

- **01 · Anime Catalogue:** Production growth by format (1960–2024), genre evolution across decades, rising vs falling themes (2005–2014 vs 2015–2024), source material shifts, TV episode-length standardisation, studio volume vs audience-weighted quality, popularity vs score, hidden gems, polarising hits, and score trends over time.
- **02 · Audience & Ratings:** Community sign-up waves, demographic disclosure rates, watchlist & "Plan to Watch" backlog distributions, rating-scale skew, experience vs harshness ("veteran effect"), gender/age genre taste gaps, sharpest title-level gender divides, and completion vs drop rates.
- **03 · Characters & People:** Power-law inequality in character favourites (Lorenz curve), Main vs Supporting gaps, character nicknames, international dubbing languages, star *seiyuu*, labour distribution across comma-split staff roles, and top-rated directors/composers.
- **04 · Recommendations & Favourites:** Recommendation graph symmetry and hub structure, genre co-recommendation transition matrix, favourites allocation, fan loyalty (`favorites / members`), and **lift-based co-favouriting** ($\text{lift}(X,Y) = P(Y\mid X)/P(Y)$) to uncover taste communities without popularity bias.

*Key verified findings:* Annual output peaked in 2017 (985 titles), with web-first ONAs growing from 2.7 % (2000) to 36 %+ while OVAs declined from 30.8 % to <1 %. Median TV length fell from 44 episodes (1985) to 12 (one cour). Experienced viewers (800+ completed) rate a full point lower than newcomers (median mean score 7.12 vs 8.13). Top 1 % of characters hold 84.3 % of favourites. Recommendations are 100.0 % symmetric and 83.0 % intra-genre; co-favouriting lift surfaces authentic creative lineages (*Cowboy Bebop ↔ Samurai Champloo* 5.72x; *End of Evangelion ↔ Serial Experiments Lain* 5.87x; *Frieren ↔ Apothecary Diaries* 5.15x).

### Issues
- **Snapshot boundary & missingness:** The latest user join date is November 2025, making 2025 production totals incomplete; we capped time-series trend analyses at `LAST_FULL_YEAR = 2024`. Likewise, 50.7 % of profiles omit gender and 72.3 % omit a valid birth year, so disclosure rates are surfaced before every demographic chart.
- **Synthetic geography trap:** Auditing `profiles.location` and `person_details.relevant_location` revealed 0 % missingness, crisp ~1 % step-multiple counts across 22 countries / 20 cities, flat user metrics across countries (mean score 7.73–7.80 everywhere), and top Tokyo-based *seiyuu* assigned to Madrid, Rome, or Paris. We explicitly documented this anomaly so journalists avoid false geographical claims.
- **Multi-role staff credits:** Raw `person_anime_works.position` combines roles with commas (`"Director, Storyboard, Episode Director"`). Splitting comma-separated role tokens during analysis recovered auteur directors (e.g., Hayao Miyazaki, Hiroshi Hamasaki, Naoko Yamada) who were otherwise undercounted.

### Requirements
All 12 assignment datasets are integrated across the four notebooks; the additional `person_voice_works.csv` supports the voice-actor analysis. Together they deliver both accessible fan narratives (hidden gems, fan loyalty, star *seiyuu*, taste neighbours) and rigorous journalistic guardrails (audience-weighted means, survivorship/recency bias notes, minimum-support thresholds, and data-quality audits).

### Limitations
MAL's user base is self-selected and predominantly English-speaking/online; demographic and rating patterns reflect active MAL users rather than the global anime viewership. All relationships reported are observational and cannot establish causality (for instance, the veteran rating drop blends stricter standards with deeper catalogue exploration).

---

## 3. Visualisation Design & Interactive Explorer (Notebook 05)

### Solution
Visual communication follows Munzner's effectiveness principles [1]: every notebook applies a shared style (`anime_analysis/plotting.py`) using a colour-blind-safe palette [5], high-contrast typography, removed top/right spines, thousands/percentage axis formatters, source attributions, and **assertion-style titles** stating the key takeaway rather than generic labels.

For active exploration, `05_interactive_explorer.ipynb` wraps a clean, testable query module (`anime_analysis/explore.py`) with six `ipywidgets` tools:

1. **Top-N Anime Finder** (tag, format, year range, audience threshold, sort metric);
2. **Anime Dossier Card** (English/Japanese title search, metadata & poster, vote histogram, status breakdown, staff, Japanese cast, recommendations, and lift-based *"Fans also love"*);
3. **Genre & Theme Trend Comparator** (multi-tag share or count with rolling smoothing);
4. **Studio Track Record** (yearly output + audience-weighted score + top works);
5. **Voice Actor & Staff Lookup** (matches primary and alternate/pen names);
6. **Head-to-Head Anime Comparator** (overlaid 1–10 score distributions and drop rates).

Each interactive panel is paired with a pre-rendered static example call, ensuring full readability in static viewers (GitHub, `nbconvert`) while offering instant live exploration in JupyterLab without requiring any external web server.

### Issues
- **Static vs dynamic rendering:** `ipywidgets` outputs do not always persist cleanly in static exports; pairing each widget block with an explicit example call solved this cleanly.
- **Label legibility:** Dense scatter plots (`01_studios`) and long Japanese titles (`04_cofav_pairs`) initially caused label collisions and cramped bars; curated annotation offsets and title truncation resolved them.
- **Parquet list types:** `pyarrow` deserialises list columns as `numpy.ndarray`, where `+` performs element-wise addition rather than concatenation; explicitly converting to `list(...)` prevented runtime errors in the dossier card.

### Requirements
Notebook 05 directly fulfils the HCI requirement to let fans and journalists independently access, filter, and visualise anime data inside Jupyter Notebooks using standard `pip`-installable libraries.

### Limitations
Interactive widgets require a live Python/Jupyter kernel; remote MAL poster thumbnails in dossier cards require an internet connection to display (gracefully degrading via `alt` text offline); and queries do not yet expose one-click CSV/PNG export buttons inside the widget UI.

---

## Use of Generative AI

In accordance with Section 5 of the assignment, Generative AI tools (coding assistants) were used as a development and review partner to: (a) design and refactor the chunked Parquet cleaning and streaming aggregation architecture; (b) scaffold `ipywidgets` controls and Matplotlib/Seaborn visual styling helpers; (c) diagnose runtime edge cases (`pyarrow` array types, multi-role staff tokenisation, incomplete 2025 snapshot year, and synthetic location anomalies); and (d) edit this report for clarity and conciseness. All code was executed locally against the full 4.5 GB dataset, every table and figure was inspected against the raw CSVs, and every analytical choice is fully understood by the author(s).

---

## Conclusions

Designing an effective HCI data-sensemaking system requires balancing **engineering performance** with **analytical transparency**. Streaming and pre-aggregating `ratings.csv` transformed a 4.5 GB bottleneck into an interactive <1-second workspace on a standard laptop. Equally important were **data-journalism habits**—auditing missingness, verifying cross-source agreement ($r = 0.989$), and catching synthetic location fields—which prevent visually appealing charts from conveying misleading stories. Separating core logic into `anime_analysis/` kept the six notebooks focused, readable, and easy to extend.

---

## Division of Work

*(Mandatory section — update if additional group members join before submission.)*  
Currently, the project was developed individually by **Riccardo Mercando** (GitHub: `unosviluppatorenabbo`), who carried out all phases of the assignment: repository setup, exploratory prototypes, modular data cleaning and streaming aggregation pipeline (`00_data_cleaning.ipynb`, `anime_analysis/`), thematic analyses and visualisations (`01`–`04`), interactive explorer (`05_interactive_explorer.ipynb`), verification, and project report.

---

## Extra Information

**1. Dependencies:** Install all required Python packages (Python $\ge 3.10$) from the repository root:

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r solution/requirements.txt
pip install -e solution
```

**2. Dataset location:** Place the 12 CSV files listed in the assignment and the additional `person_voice_works.csv` input in `datasets/` at the repository root (or set `ANIME_DATA_DIR=/path/to/csvs`). Raw CSVs and generated Parquet caches (`solution/data/`) are excluded from git via `.gitignore`.

**3. Execution order:** Run `solution/00_data_cleaning.ipynb` once (~45 s, <1.9 GB RAM) to generate `solution/data/clean/` and `solution/data/aggregates/`. Afterward, notebooks `01` through `05` can be executed in any order in JupyterLab (`jupyter lab solution/`). No external databases, API keys, or extra system services are required.

---

## Bibliography

[1] T. Munzner, *Visualization Analysis and Design*, A K Peters/CRC Press, 2014.  
[2] H. Wickham, "Tidy Data," *Journal of Statistical Software*, vol. 59, no. 10, pp. 1–23, 2014.  
[3] W. McKinney, "Data Structures for Statistical Computing in Python," *Proceedings of the 9th Python in Science Conference (SciPy)*, pp. 56–61, 2010.  
[4] Apache Software Foundation, *Apache Parquet Documentation*, https://parquet.apache.org/docs/ (accessed 2026).  
[5] M. Okabe and K. Ito, "Color Universal Design (CUD): How to make figures and presentations that are friendly to colorblind people," 2008.
