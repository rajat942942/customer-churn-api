# Customer Churn Classification API

A small Flask JSON API with a scikit-learn logistic-regression baseline trained on checked-in synthetic examples. It demonstrates validation and response contracts; it is not a real churn service or production model.

## Setup and run

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python app.py
```

```bash
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"tenure_months":12,"monthly_spend":42.5,"support_tickets":2}'
```

`GET /health` reports service availability. `POST /predict` accepts non-negative tenure, spend, and ticket count and returns a binary prediction with a model probability. Probability is not a calibrated business risk.

## Configuration and deployment

`APP_ENV` accepts `dev`, `sit`, `uat`, or `prod` and is reported in `/health`; it does not change model behavior. Keep secrets in the deployment platform, never in the repository. The included Dockerfile is a local example only; add a production WSGI server, authentication, rate limiting, observability, and security review before deployment.

## Data and AI-assisted disclosure

`data/customers.csv` is hand-authored synthetic data with no personal information. The tiny training set is illustrative and does not define or validate customer churn. Initial code/docs were AI-assisted and reviewed against included route tests. Tests cover request validation and response shape only; no model quality or deployment behavior has been established.

## License

MIT.
