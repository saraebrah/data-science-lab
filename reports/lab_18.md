# Lab 18 — Serve a transaction score

A caller with an alert ID can ask for a fresh Lab 9 model score using a URL. For alert `695464`, the service returned `0.7010072`, matching the saved `0.7010073` within rounding tolerance. An unknown ID returned HTTP `404` with the message `Unknown alert ID`. The service supports IDs in the saved validation data and uses their stored features and transaction history.

## How a request reaches the model

`@app.get("/alerts/{alert_id}/score")` registers a **receiving** rule with FastAPI when `create_app(...)` runs. For a GET request to `/alerts/695464/score`, FastAPI takes `695464` from the path and passes it to the route function. That function calls `score_alert(695464)` and returns the ID and score as JSON.

| Where we called it | Who sends the GET? | How it reaches the same FastAPI route |
|---|---|---|
| Notebook | `client.get("/alerts/695464/score")` | `TestClient(app)` delivers the request inside Python. This tests the route without starting a network server. |
| Second terminal | `curl http://127.0.0.1:8000/alerts/695464/score` | A plain `curl URL` sends GET by default. Uvicorn listens on port 8000, hands the request to the app, and sends the response back for curl to print. |

## Run it again

From the project root, start Uvicorn in **Terminal 1** and leave it running:

```bash
.venv/bin/python -m uvicorn src.serve_scorer:app --host 127.0.0.1 --port 8000
```

`src.serve_scorer:app` tells Uvicorn to import the `app` variable from [serve_scorer.py](../src/serve_scorer.py). `127.0.0.1` is your own Mac. Open **Terminal 2** so you can send requests while Terminal 1 is listening:

```bash
curl -i http://127.0.0.1:8000/alerts/695464/score
curl -i http://127.0.0.1:8000/alerts/-1/score
```

`-i` shows the HTTP status alongside the response. Expect `200 OK` for the first request and `404 Not Found` for the second. Press **Ctrl+C in Terminal 1** to stop the server.

## Learning takeaways

- `client.get(...)` sends a request. `@app.get(...)` declares how to handle one. In the terminal, curl does the sending.
- Load the model once when the server starts. Reuse it for each request. Read-only NumPy memory maps let the scorer access saved feature arrays without first loading them in full.
- Keep a known prediction as a check. Reproducing it through the endpoint checks the path from alert ID through history lookup and model inference to the returned score.

[Lab notebook](../notebooks/18_serve_transaction_scorer.ipynb)
