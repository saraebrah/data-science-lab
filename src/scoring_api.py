from fastapi import FastAPI, HTTPException


def create_app(score_alert, known_alert_ids):
    app = FastAPI(title="Transaction Scorer")

    @app.get("/alerts/{alert_id}/score")
    def get_score(alert_id: int):
        if alert_id not in known_alert_ids:
            raise HTTPException(status_code=404, detail="Unknown alert ID")

        return {"alert_id": alert_id, "score": score_alert(alert_id)}

    return app
