import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """
    Autoencoder for unsupervised anomaly detection on system metrics.

    Architecture:
        Encoder: input(5) → 16 → 8 → 4 (compression)
        Decoder: 4 → 8 → 16 → output(5) (reconstruction)

    The model learns to compress-and-reconstruct HEALTHY system behavior.
    When fed anomalous data, reconstruction error spikes above the threshold,
    flagging the anomaly without ever being trained on anomalous examples.

    Features expected (in order):
        1. cpu_usage_percent
        2. memory_usage_percent
        3. request_rate (requests/sec)
        4. latency_avg (seconds)
        5. error_rate (errors/sec)
    """

    def __init__(self, input_dim: int = 5):
        super(Autoencoder, self).__init__()

        # Encoder: progressively compresses the input
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
        )

        # Decoder: reconstructs the original signal from compressed form
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            # No activation on output — we want unrestricted reconstruction
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def get_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample reconstruction error (MSE).
        Returns a 1D tensor of shape (batch_size,) with the error for each sample.
        """
        reconstructed = self.forward(x)
        # Mean squared error per sample (reduce over features, not batch)
        error = torch.mean((x - reconstructed) ** 2, dim=1)
        return error
