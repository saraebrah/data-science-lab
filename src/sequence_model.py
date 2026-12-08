import torch
from torch import nn

from src.neural import NeuralBaseline

class SequenceClassifier(nn.Module):
    def __init__(
        self,
        n_current,
        n_event,
        *,
        positive_rate,
        hidden_size=16,
        use_history=True,
    ):
        super().__init__()

        self.use_history = use_history
        self.hidden_size = hidden_size

        self.classifier = NeuralBaseline(
            n_current + hidden_size,
            positive_rate=positive_rate,
        )
        self.gru = nn.GRU(
            input_size=n_event,
            hidden_size=hidden_size,
            batch_first=True,
        )

    def forward(self, current, history, lengths):
        context = current.new_zeros(
            (len(current), self.hidden_size)
        )

        if self.use_history:
            outputs, _ = self.gru(history)

            # Select the output after the last real event.
            last = (lengths - 1).clamp_min(0)
            context = outputs[
                torch.arange(len(current)), last
            ]

            # Empty histories receive an explicit zero vector.
            context = context * (lengths > 0).unsqueeze(1)

        combined = torch.cat([current, context], dim=1)
        return self.classifier(combined)