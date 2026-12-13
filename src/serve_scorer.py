from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.scoring_api import create_app
from src.sequence_model import SequenceClassifier

root = Path(__file__).resolve().parents[1]
lab09 = root / "data" / "processed" / "lab09"
row_ids = np.load(lab09 / "validation_source_rows.npy", mmap_mode="r")


torch.set_num_threads(2)
checkpoint = torch.load(
    root / "models" / "lab09_with_sequence.pt",
    map_location="cpu",
    weights_only=True,
)
model = SequenceClassifier(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state"])
model.eval()

lab05 = lab09.parent / "lab05"
current_features = np.load(lab05 / "X_validation.npy", mmap_mode="r")
history_index = np.load(lab09 / "validation_history_index.npy", mmap_mode="r")
event_features = np.load(lab09 / "event_features.npy", mmap_mode="r")
events = pd.read_parquet(
    lab09 / "sequence_events.parquet", columns=["source_row", "timestamp"]
)

# History positions must point to the same event rows used in Lab 9.
np.testing.assert_array_equal(
    events["source_row"], np.load(lab09 / "event_source_rows.npy", mmap_mode="r")
)
np.testing.assert_array_equal(
    row_ids, np.load(lab05 / "validation_source_rows.npy", mmap_mode="r")
)

event_times = events.set_index("source_row")["timestamp"]
alert_positions = pd.Index(row_ids)



@torch.inference_mode()
def score_alert(alert_id: int) -> float:
    pos = alert_positions.get_loc(alert_id)
    slots = history_index[pos]
    prior = slots[slots >= 0]  # Lab 9 used -1 for empty slots.
    n = len(prior)

    # The last feature of each prior payment is its age at the time of the alert.
    elapsed = event_times.loc[alert_id] - event_times.iloc[prior]
    minutes = elapsed.dt.total_seconds().to_numpy() / 60

    history = np.zeros((1, len(slots), event_features.shape[1] + 1), dtype=np.float32)
    history[0, :n, :-1] = event_features[prior]
    history[0, :n, -1] = np.log1p(minutes) / np.log1p(1440)

    current = torch.from_numpy(current_features[pos : pos + 1].copy())
    logits = model(current, torch.from_numpy(history), torch.tensor([n]))
    return torch.sigmoid(logits).item()


app = create_app(score_alert, alert_positions)