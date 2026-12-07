# The Visitor Archive

The Visitor Archive is an AI-assisted design studio for museum exhibition designers and visitor experience researchers. It uses historical Google Maps reviews to help designers understand visitor experiences, develop exhibition concepts, and redesign visitor journeys. The studio links back to original reviews and identifies proposed designs as hypotheses for testing.

- **Discover** synthesizes visitor feedback and highlights evidence-backed findings.
- **Create** proposes exhibition concepts informed by visitor feedback.
- **Transform** proposes a five-stage visitor journey, from arrival to departure.

The shared research collection includes a world map, museum comparisons, sentiment and rating views, and exploratory review themes.

## Local setup

Python 3.12 is recommended to match the Community Cloud deployment setting. From the project root on macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

For Gemini generation, set these names in the process environment, an ignored project-root `.env` file, or the ignored `.streamlit/secrets.toml` file. The assignments below work as a template for either local file. Replace the placeholders in your private configuration.

```toml
OPENAI_API_KEY = "<Gemini API key>"
OPENAI_BASE_URL = "<Gemini OpenAI-compatible base URL>"
OPENAI_MODEL = "<configured Gemini model ID>"
```

The existing configuration uses the official Gemini OpenAI-compatible base URL, `https://generativelanguage.googleapis.com/v1beta/openai/`, and the model ID `gemini-3.6-flash`. Supply the endpoint explicitly to direct authenticated requests to Gemini. The `OPENAI_*` names are consumed by the OpenAI-compatible client. Streamlit secrets take precedence over local environment settings when supplied.

## Streamlit Community Cloud

When ready to deploy, select the authorized GitHub repository and branch, use `streamlit_app.py` as the main file, and select Python 3.12 in Advanced settings. Community Cloud installs the root `requirements.txt`. Add the three configuration values as top-level TOML keys in the cloud **Secrets** field. [Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Streamlit secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

The deployment needs `streamlit_app.py`, `museum_agent.py`, `requirements.txt`, `.streamlit/config.toml`, `static/`, and `data/museum_reviews_clustered.csv`. Keep secrets, virtual environments, and caches local. Verify redistribution permission for the runtime CSV before including it in a public repository or exposing its review text through a public app.

## Architecture

- `streamlit_app.py` is the Streamlit entry point and handles navigation, research filters, and results presentation. Static files and the runtime CSV resolve relative to their source modules.
- `museum_agent.py` filters the collection, retrieves reviews with TF-IDF similarity, and calls Gemini through its OpenAI-compatible endpoint for evidence-backed generation. It checks response structure and citation IDs and uses a 90-second request timeout with zero automatic retries.
- `prepare_data.py`, `merge_metadata.py`, and `train_clusters.py` reproduce the preparation and exploratory TF-IDF/K-Means clustering pipeline. `inspect_data.py` supports local inspection. The app uses the saved cluster assignments.
- `app.py` and `templates/` are retained from the legacy Flask prototype.

Citation ID validation checks whether a reference was supplied to the model. Assess factual grounding by reading the cited review. The archive is a historical sample, and its exploratory clusters and design hypotheses require interpretation and validation.

## Dataset

| File in `data/` | Contents |
| --- | --- |
| `museum_reviews.csv` | Original input of 5,856 review rows from 59 museums, with review text, source links, ratings, dates, likes, sentiment, translation flags, and assigned topics. |
| `museum_metadata.csv` | Museum category, country, and region for the 59 museums. |
| `museum_reviews_clean.csv` | Selected review fields after dropping empty and duplicate review text. |
| `museum_reviews_enriched.csv` | Cleaned reviews joined to museum metadata. |
| `museum_reviews_clustered.csv` | Runtime collection of 5,818 reviews with ratings, sentiment, source links, museum metadata, and five exploratory cluster assignments. |
| `cluster_report.json` | Saved K-Means cluster summaries. |

The app displays verbatim review text and source links. Review free text and links for personal information and confirm redistribution rights before publishing the data or any evaluation artifact that quotes it. Keep the original inputs, intermediate files, and training scripts for reproducibility. Only the clustered CSV is required at runtime.

## Reproduce the evaluation

The [evaluation guide](evaluation/README.md) describes the revised 20-case suite, scoring rubric, journals, and resume behavior. Preserve the saved clustered CSV and its row order because citation IDs refer to row positions. Use macOS or Linux for the runner's file locking.

Run the retrieval-only baseline from the project root with the virtual environment active. This command disables dotenv loading and makes no API requests.

```sh
PYTHON_DOTENV_DISABLED=1 python evaluation/run_evaluation.py --mode baseline --cases 1-20 --output evaluation/results/reproduction-baseline.json
```

For the live benchmark, configure the three local environment values for the same Gemini model first. The standalone runner reads the process environment or local dotenv configuration. It does not read Streamlit secrets. This command can make billable Gemini requests.

```sh
python evaluation/run_evaluation.py --mode agent --cases 1-20 --output evaluation/results/reproduction-agent.json
```

Use a new output filename for an independent rerun. Reuse a filename to resume the same journal and skip previously attempted cases. The completed formal journal is `evaluation/results/agent-gemini-3.6-flash-formal-run2.json`, and its matching baseline is `evaluation/results/baseline-revised.json`. These files, earlier attempts, and preliminary scoring are preserved locally under the ignored `evaluation/results/` directory. Evaluation source, scoring template, and figures are under `evaluation/`. Review artifacts before selecting any results for publication.
