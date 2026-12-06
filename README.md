# AI Customer Churn Intelligence — demo

A small FastAPI and Streamlit prototype for exploring churn scoring, profile rules, and generated commentary.

> **Model limitation:** The classifier is fit at import time on 18 hand-authored toy profiles. It has no real customer training set, held-out evaluation, calibration, or population reference. The displayed value is an illustrative model score, not a reliable churn probability, percentile, or confidence estimate. Do not use it to make decisions about real customers.

## What it contains

- FastAPI `/analyze`, `/simulate`, and `/health` endpoints.
- Streamlit single-profile and CSV demo views.
- A scikit-learn logistic-regression model trained on synthetic examples.
- Rule-based explanation fallback; optional Groq commentary when configured.
- Explicit input bounds, configured CORS origins, sanitized server errors, and bounded CSV uploads (2 MB, 20 rows).
- Batch uploads are validated before any profile is sent; analysis starts only after the user selects the submit button, and results remain available during the Streamlit session without repeating API calls on reruns.

The usage scenario only changes an input and compares the resulting toy score. It is not a causal estimate of an intervention. A lower or higher score does not establish that a retention action will affect churn.

## Run locally

Use Python 3.10 or later and install the API and frontend dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the API in one terminal:

```powershell
uvicorn backend.api.main:app --reload --port 8000
```

Start the UI in another terminal:

```powershell
streamlit run frontend/app.py
```

Optional environment variables:

```text
GROQ_API_KEY=...
LLM_PROVIDER=groq
ALLOWED_ORIGINS=https://ai-customer-churn-intelligence.streamlit.app,http://localhost:8501
```

The Streamlit app sends entered profile values and uploaded CSV rows to the configured API. Without a Groq key, the API returns rule-based commentary. When Groq is configured, the API also sends profile values and score context to Groq to generate commentary. Only Groq is implemented; OpenAI and Gemini providers are not included. The API processes analysis inputs in memory and does not save them, but this does not prevent the configured Groq provider from receiving the values described above. Use synthetic or de-identified data only.

The API applies a per-process limit of 30 `/analyze` requests per client IP per minute to reduce accidental or abusive Groq usage. The in-memory limiter resets on restart and does not coordinate across multiple workers or instances; use an edge rate limiter for a public multi-instance deployment.

## API

The `/analyze` and `/simulate` endpoints accept query parameters `v1` (usage hours, 0–100), `v2` (support tickets, 0–15), and `v3` (tenure months, 0–60). `/simulate` also accepts `change` between -0.5 and 1.0.

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod -Method Post 'http://localhost:8000/analyze?v1=50&v2=5&v3=24'
```

Health reports API reachability, that the demo scorer loads on the first analysis request, and whether Groq commentary is configured. It does not check an external provider's live availability.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

The demo needs a real churn dataset, an agreed target definition, leakage checks, cohort-aware validation, calibration, subgroup analysis, and monitoring before its scores can support decisions.
