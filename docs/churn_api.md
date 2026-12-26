# Customer Churn API (FastAPI + Docker)

A small REST API that serves the churn model from the `churn_prediction` project. Send one customer as JSON, get back the probability that the customer will leave and a risk label.

## Endpoints
| Method | Path | What it does |
|---|---|---|
| GET | `/health` | returns `{"status": "ok"}` |
| POST | `/predict` | takes the 19 customer fields, returns `churn_probability` (0 to 1) and `risk` (`low` below 0.3, `medium` below 0.6, otherwise `high`) |

Input is validated with Pydantic: wrong categories (for example `"Contract": "Weekly"`), negative tenure or missing fields return HTTP 422 instead of a wrong prediction. Interactive docs are at `/docs`.

## Run locally
```
py -m pip install -r requirements.txt
py -m uvicorn app.main:app --port 8000
```
Example:
```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @sample_customer.json
```

## Run with Docker
```
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```
Dependency versions are pinned in `requirements.txt` to the versions the model was trained with, because a pickled scikit-learn model can break when the version changes.

## Tests
```
py -m pytest -q
```
5 tests: health check, valid prediction, a new month-to-month customer scores higher than a long two-year customer, invalid input returns 422, risk thresholds.

## Limits
- The model file is copied from `churn_prediction/outputs/`; retraining there means copying it again.
- No authentication or rate limiting: this is a demo service, not production-ready.
