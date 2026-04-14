"""
Autoencoder Training Pipeline for Self-Healing Cloud

Trains an autoencoder on healthy baseline metrics to learn "normal" system behavior.
When the system degrades, reconstruction error spikes above the threshold.

Usage:
    python train_autoencoder.py                          # Use default CSV path
    python train_autoencoder.py --data path/to/data.csv  # Custom data path
    python train_autoencoder.py --synthetic              # Generate synthetic data
"""

import argparse
import json
import os
import sys
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import pickle

# Add parent directory to path so we can import the model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Autoencoder

# ── Configuration ──────────────────────────────────────────────────────────────

FEATURE_COLUMNS = [
    "cpu_usage_percent",
    "memory_usage_percent",
    "request_rate",
    "request_latency_avg",
    "error_rate",
]

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_model")
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
THRESHOLD_Z_SCORE = 3.0  # anomaly = mean + 3*std of reconstruction error

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# ── Synthetic Data Generator ───────────────────────────────────────────────────


def generate_synthetic_baseline(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generates synthetic healthy baseline data when real data is insufficient.

    Patterns modeled:
    - CPU: 10-40% normal with slight daily cycle
    - Memory: 30-60% slowly growing
    - Request rate: 5-20 req/s with burst patterns
    - Latency: 20-80ms baseline
    - Error rate: Near zero (0-0.1/s)
    """
    logging.info(f"Generating {n_samples} synthetic healthy baseline samples...")
    np.random.seed(42)

    t = np.linspace(0, 24 * 7, n_samples)  # 7 days of time

    # CPU: base + daily cycle + noise
    cpu = 25 + 10 * np.sin(2 * np.pi * t / 24) + np.random.normal(0, 3, n_samples)
    cpu = np.clip(cpu, 5, 55)

    # Memory: slowly drifting + noise
    memory = 45 + 5 * np.sin(2 * np.pi * t / (24 * 3)) + np.random.normal(0, 2, n_samples)
    memory = np.clip(memory, 25, 65)

    # Request rate: base + business hours pattern + noise
    request_rate = 12 + 5 * np.sin(2 * np.pi * t / 24) + np.random.exponential(1, n_samples)
    request_rate = np.clip(request_rate, 1, 30)

    # Latency: base + correlation with request rate
    latency = 0.03 + 0.002 * request_rate + np.random.exponential(0.005, n_samples)
    latency = np.clip(latency, 0.01, 0.15)

    # Error rate: mostly zero with tiny blips
    error_rate = np.random.exponential(0.01, n_samples)
    error_rate = np.clip(error_rate, 0, 0.1)

    df = pd.DataFrame({
        "cpu_usage_percent": cpu,
        "memory_usage_percent": memory,
        "request_rate": request_rate,
        "request_latency_avg": latency,
        "error_rate": error_rate,
    })

    logging.info(f"Synthetic data shape: {df.shape}")
    logging.info(f"Synthetic data stats:\n{df.describe()}")
    return df


# ── Data Loading & Preprocessing ───────────────────────────────────────────────


def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    """
    Loads CSV and extracts the 5 feature columns.
    Handles missing values and filters invalid rows.
    """
    logging.info(f"Loading data from {csv_path}...")
    df = pd.read_csv(
    csv_path,
    header=None,
    names=[
        "timestamp",
        "unix_timestamp",
        "cpu_usage_percent",
        "memory_usage_percent",
        "memory_usage_bytes",
        "request_count_total",
        "request_rate",
        "request_latency_avg",
        "error_rate"
    ],
    on_bad_lines='skip'
)
    logging.info(f"Raw data shape: {df.shape}")

    # Check which feature columns exist
    available = [col for col in FEATURE_COLUMNS if col in df.columns]
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]

    if missing:
        logging.warning(f"Missing columns: {missing}")
        # Try to derive missing columns
        if "request_rate" not in df.columns and "request_count_total" in df.columns:
            # Approximate request rate from total count differences
            df["request_rate"] = df["request_count_total"].diff().fillna(0) / 15.0
            available.append("request_rate")
            logging.info("Derived 'request_rate' from 'request_count_total'")

        if "error_rate" not in df.columns:
            df["error_rate"] = 0.0
            available.append("error_rate")
            logging.info("Added 'error_rate' column with default 0.0")

    # Ensure all columns exist
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
            logging.warning(f"Added missing column '{col}' with zeros")

    # Filter rows where all values are valid (not -1)
    df = df[FEATURE_COLUMNS].copy()
    df = df[(df != -1.0).all(axis=1)]
    df = df.dropna()

    # Replace any remaining NaN/inf
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    logging.info(f"Clean data shape: {df.shape}")
    logging.info(f"Data stats:\n{df.describe()}")

    return df


# ── Training ────────────────────────────────────────────────────────────────────


def train_model(data: pd.DataFrame):
    """
    Trains the autoencoder and saves model + scaler + threshold.
    Pipeline:
        1. Normalize features (StandardScaler)
        2. Train autoencoder (minimize reconstruction error)
        3. Compute reconstruction error on training data
        4. Set threshold = mean(error) + Z * std(error)
        5. Save everything to disk
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Step 1: Normalize ──
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data.values)
    logging.info(f"Scaled data: mean={X_scaled.mean(axis=0).round(3)}, "
                 f"std={X_scaled.std(axis=0).round(3)}")

    # ── Step 2: Create PyTorch dataset ──
    X_tensor = torch.FloatTensor(X_scaled)
    dataset = TensorDataset(X_tensor, X_tensor)  # input == target (autoencoder)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # ── Step 3: Initialize model ──
    model = Autoencoder(input_dim=len(FEATURE_COLUMNS))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    logging.info(f"Model architecture:\n{model}")
    logging.info(f"Training for {EPOCHS} epochs, batch_size={BATCH_SIZE}, "
                 f"lr={LEARNING_RATE}")

    # ── Step 4: Train ──
    model.train()
    loss_history = []

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        batches = 0

        for batch_x, batch_target in dataloader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        avg_loss = epoch_loss / batches
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logging.info(f"Epoch [{epoch+1}/{EPOCHS}] — Loss: {avg_loss:.6f}")

    # ── Step 5: Compute threshold ──
    model.eval()
    with torch.no_grad():
        reconstruction_errors = model.get_reconstruction_error(X_tensor).numpy()

    error_mean = float(np.mean(reconstruction_errors))
    error_std = float(np.std(reconstruction_errors))
    threshold = error_mean + THRESHOLD_Z_SCORE * error_std

    logging.info(f"\n{'='*60}")
    logging.info(f"TRAINING COMPLETE")
    logging.info(f"{'='*60}")
    logging.info(f"Final loss: {loss_history[-1]:.6f}")
    logging.info(f"Reconstruction error — mean: {error_mean:.6f}, std: {error_std:.6f}")
    logging.info(f"Anomaly threshold (Z={THRESHOLD_Z_SCORE}): {threshold:.6f}")
    logging.info(f"Max training error: {np.max(reconstruction_errors):.6f}")
    logging.info(f"{'='*60}")

    # ── Step 6: Save everything ──
    # Save model weights
    model_path = os.path.join(MODEL_DIR, "autoencoder.pth")
    torch.save(model.state_dict(), model_path)
    logging.info(f"Model saved to {model_path}")

    # Save scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    logging.info(f"Scaler saved to {scaler_path}")

    # Save threshold and metadata
    threshold_data = {
        "threshold": threshold,
        "error_mean": error_mean,
        "error_std": error_std,
        "z_score": THRESHOLD_Z_SCORE,
        "training_samples": len(data),
        "epochs": EPOCHS,
        "final_loss": loss_history[-1],
        "feature_columns": FEATURE_COLUMNS,
        "loss_history": loss_history,
    }
    threshold_path = os.path.join(MODEL_DIR, "threshold.json")
    with open(threshold_path, "w") as f:
        json.dump(threshold_data, f, indent=2)
    logging.info(f"Threshold metadata saved to {threshold_path}")

    return model, scaler, threshold_data


# ── Entry Point ─────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Train autoencoder for anomaly detection"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="../data_collector/data/healthy_baseline.csv",
        help="Path to healthy baseline CSV",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data instead of CSV",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5000,
        help="Number of synthetic samples to generate",
    )
    args = parser.parse_args()

    if args.synthetic:
        data = generate_synthetic_baseline(args.samples)
    else:
        if not os.path.exists(args.data):
            logging.warning(
                f"CSV not found at {args.data}. Falling back to synthetic data."
            )
            data = generate_synthetic_baseline(args.samples)
        else:
            data = load_and_preprocess(args.data)
            if len(data) < 100:
                logging.warning(
                    f"Only {len(data)} valid rows. Augmenting with synthetic data."
                )
                synthetic = generate_synthetic_baseline(args.samples - len(data))
                data = pd.concat([data, synthetic], ignore_index=True)

    logging.info(f"Training on {len(data)} samples with {len(FEATURE_COLUMNS)} features")
    train_model(data)


if __name__ == "__main__":
    main()
