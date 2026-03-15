# Rock Music Recommender System

A collaborative filtering recommender system for rock music, built as a tech case for Team Rockstars IT.

## Approach & Rationale

### Use Case: Song Recommender

Given two datasets (radio airplay data + user listening history), I chose to build a **personalized song recommender system** using **SVD-based collaborative filtering**. This use case naturally combines both datasets and demonstrates a complete ML pipeline.

### Why SVD / Collaborative Filtering?

- **Data fit**: We have 400 users and ~315 songs with implicit feedback (listened/not-listened). The interaction matrix is 96.85% sparse,ideal for matrix factorization.
- **Proven approach**: SVD via the `surprise` library is the gold standard for recommendation tasks on datasets of this size.
- **Interpretable**: Latent factors can be understood as hidden taste dimensions.

### Architecture

```
data/                          # Raw + cleaned datasets
notebooks/
  01_data_cleaning.ipynb       # Data quality issues & cleaning documentation
  02_eda.ipynb                 # Exploratory analysis with visualizations
src/
  data_cleaning.py             # Reusable cleaning functions
  feature_engineering.py       # Interaction matrix & surprise dataset
  model.py                     # SVD training, evaluation, recommendation logic
  api.py                       # FastAPI inference endpoints
models/                        # Saved model artifacts (generated)
```

### Key Decisions

- **Cleaning**: Normalized artist/song names (case, whitespace, punctuation), removed 5 rows with missing artists, deduplicated 413 user listening records.
- **EDA insights**: Classic rock dominates (1970s-80s), Led Zeppelin and Pink Floyd lead both datasets. 100% overlap between user songs and radio data means we can enrich recommendations with radio metadata.
- **Model**: SVD with 100 latent factors, 30 epochs. Cross-validated RMSE: 0.067, very low error on the 0-1 scale.

## Setup

```bash
# Create virtual environment (requires uv)
uv venv --python 3.12 .venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

## Running the Notebooks

Notebook outputs have been cleared to keep the repository lightweight. Run all cells to reproduce the results and visualizations:

```bash
jupyter notebook notebooks/
```

- `01_data_cleaning.ipynb`, data quality issues and cleaning steps
- `02_eda.ipynb`, exploratory analysis with visualizations

## Training the Model

```bash
python -m src.model
```

This will:

1. Load and clean both datasets
2. Build the user-song interaction matrix
3. Train SVD with 5-fold cross-validation
4. Save model artifacts to `models/`

## Starting the API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Interactive docs available at: http://localhost:8000/docs

### API Endpoints

**Health check:**

```bash
curl http://localhost:8000/health
```

**Get recommendations for a user:**

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 333, "n": 5}'
```

### Example Response

```json
{
  "user_id": 333,
  "recommendations": [
    {
      "song_id": "jimi hendrix experience - all along the watchtower",
      "artist": "jimi hendrix experience",
      "song": "all along the watchtower",
      "score": 1.0,
      "radio_plays": 89,
      "primary_genre": "Blues Rock"
    }
  ]
}
```

## Evaluation

| Metric           | Value             |
| ---------------- | ----------------- |
| RMSE (5-fold CV) | 0.0666 +/- 0.0035 |
| MAE (5-fold CV)  | 0.0375 +/- 0.0022 |

## Shortcuts & Trade-offs

- **Implicit feedback as binary ratings**: The user data only tells us whether someone listened to a song, not how many times or how much they enjoyed it. I modeled this as a simple 1 (listened) vs 0 (not listened) rating. This works well enough for SVD, but it means we can't distinguish between a song someone played once out of curiosity and one they had on repeat for a week. A more realistic approach would be to weight ratings by listen frequency or derive an engagement score, but that would require richer interaction data than what's available here.
- **Artist name normalization**: I used a straightforward approach, lowercase everything, strip whitespace, remove known artifacts like leading dots and trailing slashes. This reduced 828 raw artist names to 611 unique ones, which is a big win. However, there are likely still some edge cases where the same artist appears under slightly different spellings (e.g., typos, abbreviations). A fuzzy matching library like `rapidfuzz` could catch these by comparing string similarity, but after inspecting the data I found the remaining 611 artists looked clean enough, the effort-to-reward ratio didn't justify it within the time budget.
- **No Docker**: I kept the setup simple with a Python virtual environment and `requirements.txt`. Docker would add reproducibility guarantees (pinned OS, system dependencies, consistent environment across machines), but for a local demo it felt like unnecessary overhead. The `uv` + venv approach is fast and gets the job done.

## Future Improvements

To make this production- and enterprise-ready, there are several areas I'd invest in given more time:

### Model Improvements

- **Cold-start recommendations**: Right now the API can only recommend songs to users who are already in the training data. For brand-new users with no listening history, the SVD model has nothing to work with. A practical solution is to fall back to demographic-based popularity, e.g., recommend the most popular songs among users of the same age group and gender. The EDA already shows clear taste differences across demographics, so this would give reasonable recommendations until the user builds up enough history for personalized predictions.
- **Hybrid model**: Pure collaborative filtering (what we have now) only uses the user-song interaction matrix. It doesn't know anything about the songs themselves. A hybrid approach would combine the SVD scores with content-based features like subgenre, release year, and radio popularity. This helps in two ways: it improves recommendations for users with sparse history, and it can recommend new songs that haven't been listened to by many users yet (the "item cold-start" problem).
- **Listen frequency weighting**: As mentioned in shortcuts, moving from binary 1/0 to a weighted scale (e.g., number of listens normalized to 0-1) would give the model more signal to learn from. A user who listened to 5 Pink Floyd songs is a stronger Pink Floyd fan than someone who listened to 1, and the model should reflect that.

### MLOps & Model Lifecycle

- **Experiment tracking**: Currently, training the model is a one-shot script that prints metrics to stdout and saves a model file. There's no history of what hyperparameters produced which results. Tools like MLflow or Weights & Biases would log every training run with its parameters, metrics, and artifacts so you can compare experiments and reproduce any specific model version.
- **Model versioning & registry**: In production you need to know exactly which model is serving predictions, and be able to roll back quickly if a new version underperforms. A model registry (e.g., MLflow Model Registry) provides this, each model gets a version number, a stage (staging/production), and metadata about how it was trained.
- **Automated retraining pipeline**: User preferences change over time, and new songs get added. The model should be retrained periodically to stay relevant. A pipeline orchestrator like Airflow or Prefect could schedule weekly retraining jobs that pull fresh data, train a new model, validate it against minimum quality thresholds, and promote it to production if it passes.
- **Model monitoring**: Even between retraining cycles, you want to know if the model is degrading. Monitoring would track things like: are predicted scores drifting over time? Are users clicking on fewer recommendations? Are certain user segments getting worse predictions? This is often called "model drift detection" and it's critical for catching issues before they impact users.
- **A/B testing**: When you deploy a new model version, you want to measure whether it actually improves the user experience compared to the old one. A/B testing infrastructure would route a percentage of traffic to the new model and compare engagement metrics (click-through rate, listen time, etc.) before fully rolling it out.

### Security & Access Control

- **Authentication (AuthN)**: The API is currently wide open, anyone who knows the URL can call it. In production, you'd add authentication to verify the caller's identity. This could be as simple as API keys for internal services, or OAuth2/JWT tokens for user-facing applications. FastAPI has built-in support for both via its security utilities.
- **Authorization (AuthZ)**: Authentication tells you *who* is calling, but authorization controls *what* they can do. Role-based access control (RBAC) would let you define roles like "reader" (can only get recommendations), "admin" (can trigger retraining, view metrics), and "service" (machine-to-machine access). This prevents a frontend client from accidentally triggering a model retrain, for example.
- **Input validation & rate limiting**: Pydantic already validates request shapes, but we'd want to add rate limiting (e.g., max 100 requests per minute per client) to prevent abuse or accidental DDoS from a misbehaving client. Libraries like `slowapi` integrate easily with FastAPI.
- **Secrets management**: Any production system will have secrets, database credentials, API keys for external services, encryption keys. These should live in a dedicated secrets manager (AWS Secrets Manager, HashiCorp Vault, or even environment variables loaded from a `.env` file via `python-dotenv`) rather than being hardcoded or committed to the repo.

### Observability & Logging

- **Structured logging**: Python's default logging is human-readable but hard to query at scale. Structured logging (e.g., with `structlog` or `python-json-logger`) outputs JSON-formatted log lines that include fields like `request_id`, `user_id`, `latency_ms`, and `status_code`. This makes it easy to filter, aggregate, and alert on in log management tools like the ELK stack (Elasticsearch, Logstash, Kibana) or Datadog.
- **Request tracing**: When a recommendation request flows through multiple services (API gateway, FastAPI, model inference, metadata lookup), you need a correlation ID that ties the entire chain together. This lets you trace a single request end-to-end when debugging issues. OpenTelemetry is the standard here and integrates well with FastAPI.
- **Health & metrics**: The `/health` endpoint is a start, but production systems need richer observability. Exposing Prometheus-compatible metrics (request count, latency percentiles like p50/p95/p99, model inference time, error rates) enables dashboards and SLA tracking. You'd typically use a library like `prometheus-fastapi-instrumentator` to auto-instrument the API.
- **Alerting**: Metrics are only useful if someone is watching them. Setting up alerts (e.g., in PagerDuty or Grafana) on key thresholds, error rate > 1%, p99 latency > 500ms, model returning identical predictions for all users, ensures issues get caught quickly rather than silently degrading the user experience.

### Infrastructure & Deployment

- **Containerization**: Packaging the API in a Docker container ensures it runs identically on every machine, no more "works on my laptop" issues. A Dockerfile would pin the Python version, install dependencies, and expose the API port. For this project it's straightforward since there are no complex system dependencies.
- **CI/CD pipeline**: On every push, a CI pipeline (GitHub Actions, GitLab CI, etc.) should run linting, type checking, and tests. For ML projects, this should also include model validation tests, e.g., verify that a freshly trained model meets minimum RMSE thresholds before deploying. CD would then automatically deploy the validated model + API to staging/production.
- **Scalability**: The current setup loads the model into memory in a single FastAPI process. For higher traffic, you'd want to: (1) separate model serving from the API layer so they can scale independently, (2) add caching (e.g., Redis) for frequent recommendation requests since the same user's recommendations won't change between retraining cycles, and (3) run multiple API replicas behind a load balancer.

### Frontend & User Experience

- **Web UI**: A simple frontend (Streamlit for quick prototyping, or React for something more polished) would make it much easier to demo the system and test recommendations interactively. Users could search for their ID, browse recommendations, and see song metadata (genre, release year, radio popularity) alongside each suggestion.
- **Feedback loop**: The most impactful improvement would be letting users explicitly rate recommendations (thumbs up/down, or a 1-5 star rating). This generates explicit feedback signals that are much richer than implicit listen/not-listen data. Over time, this feedback gets incorporated into retraining, creating a virtuous cycle where the model improves as users interact with it.

