# HCI 2025–2026 — Anime Data Analysis & Visualisation System

A modular Jupyter Notebook system that cleans, analyses, and interactively visualises MyAnimeList (MAL) anime data for **anime fans** and **journalists**. It uses the 12 CSVs named in the assignment plus `person_voice_works.csv`, an additional input used for voice actor analysis (about 4.5 GB total; 124.3 M user ratings).

## Project Structure

```text
HCI_analisi_dati_anime_25_26/
├── solution/                                 # All executable code and notebooks
│   ├── requirements.txt                      # Python dependencies (pip)
│   ├── pyproject.toml                        # Installable package definition
│   ├── anime_analysis/                       # Shared cleaning, aggregation, plotting & query modules
│   │   ├── config.py                         # Paths & domain constants
│   │   ├── cleaning.py                       # Per-table cleaning & chunked ratings streaming
│   │   ├── aggregates.py                     # Streaming ratings aggregator & list explosion
│   │   ├── pipeline.py                       # End-to-end CSV -> Parquet pipeline
│   │   ├── data.py                           # Cached Parquet loaders
│   │   ├── plotting.py                       # Colorblind-safe shared visual style
│   │   └── explore.py                        # Query engine backing the interactive explorer
│   ├── 00_data_cleaning.ipynb                # Clean 12 assignment CSVs + person_voice_works.csv and build caches
│   ├── 01_anime_catalogue.ipynb              # Industry trends, formats, genres, studios, hidden gems
│   ├── 02_audience_and_ratings.ipynb         # Demographics, rating skew, veteran effect, drop rates
│   ├── 03_characters_and_people.ipynb        # Characters, dubbing languages, seiyuu, directors & staff
│   ├── 04_recommendations_and_favourites.ipynb # Recommendation graph, fan loyalty & co-favouriting lift
│   └── 05_interactive_explorer.ipynb         # 6 ipywidgets dashboards for fans and journalists
├── report/
│   ├── report.pdf                            # Project report (4 pages, Appendix A compliant)
│   ├── report.md                             # Markdown source of the report
│   └── figures/                              # Exported high-resolution PNG figures
└── datasets/                                 # Raw CSV files (excluded from git via .gitignore)
```

## Quick Start

1. **Create a virtual environment and install dependencies** (Python >= 3.10):
   ```sh
   python -m venv .venv
   source .venv/bin/activate
   pip install -r solution/requirements.txt
   pip install -e solution
   ```
2. **Place the raw CSV files** in `datasets/` at the repository root (or set `ANIME_DATA_DIR=/path/to/csvs`).
3. **Run the cleaning notebook once** (~45 s, <1.9 GB peak RAM):
   ```sh
   jupyter lab solution/
   ```
   Execute `solution/00_data_cleaning.ipynb` to generate the cleaned Parquet tables and pre-computed rating aggregates under `solution/data/`.
4. **Explore notebooks `01` through `05`** in any order. Each notebook runs in a few seconds from the cached Parquet tables.

## Submission Checklist (Section 7 of Assignment)

- [x] Code & notebooks inside `solution/` with `requirements.txt` and `pyproject.toml`
- [x] Project report inside `report/` (`report.pdf`, <= 5 pages, following Appendix A + Generative AI note)
- [ ] Add the filled **self-assessment form** ([form link from the assignment](https://docs.google.com/spreadsheets/d/10xO5p3lxyv0gfvIzioI5atsDYdWP8O9z/edit?usp=sharing&ouid=104917255985453826971&rtpof=true&sd=true))
- [ ] Verify your **Git author name** uses your real name and surname (Section 7.2) and share the private repo with `Fabcira` and `LuisBarrios03` on GitHub (or `ciravegna` and `st224596` on UniTo GitLab as full team members)
- [ ] Book an exam slot and add the repository URL to the booking spreadsheet at least **one week before the exam**
