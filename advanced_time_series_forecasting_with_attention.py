import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import ParameterGrid
import random
import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_synthetic_data(n_steps=2000):
    t = np.arange(n_steps)

    trend = 0.01 * t
    seasonality1 = 10 * np.sin(2 * np.pi * t / 50)
    seasonality2 = 5 * np.sin(2 * np.pi * t / 200)

    noise = np.random.normal(0, 2, n_steps)

    feature1 = trend + seasonality1 + noise
    feature2 = 0.5 * feature1 + np.random.normal(0, 1, n_steps)
    feature3 = seasonality2 + np.random.normal(0, 1, n_steps)
    feature4 = np.random.normal(0, 5, n_steps)
    feature5 = np.cos(2 * np.pi * t / 100) * 7 + np.random.normal(0, 1, n_steps)

    target = (
        0.3 * feature1 +
        0.2 * feature2 +
        0.2 * feature3 +
        0.1 * feature4 +
        0.2 * feature5 +
        np.random.normal(0, 1, n_steps)
    )

    df = pd.DataFrame({
        "f1": feature1,
        "f2": feature2,
        "f3": feature3,
        "f4": feature4,
        "f5": feature5,
        "target": target
    })

    return df

df = generate_synthetic_data()


scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled_data, columns=df.columns)


SEQ_LEN = 30
PRED_LEN = 5

def create_sequences(data, seq_len, pred_len):
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len):
        X.append(data[i:i+seq_len, :-1])
        y.append(data[i+seq_len:i+seq_len+pred_len, -1])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_df.values, SEQ_LEN, PRED_LEN)


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fc_out = nn.Linear(d_model, PRED_LEN)

    def forward(self, x):
        x = self.input_proj(x)
        attn_output = self.transformer(x)
        out = self.fc_out(attn_output[:, -1, :])
        return out


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, PRED_LEN)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out


def train_model(model, train_loader, val_loader, epochs=10, lr=0.001):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    return model


def rolling_cv(X, y, model_class, params):
    results = []

    split_points = [0.6, 0.7, 0.8]

    for split in split_points:
        split_idx = int(len(X) * split)

        X_train, y_train = X[:split_idx], y[:split_idx]
        X_val, y_val = X[split_idx:], y[split_idx:]

        train_ds = TimeSeriesDataset(X_train, y_train)
        val_ds = TimeSeriesDataset(X_val, y_val)

        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=32)

        model = model_class(**params)
        model = train_model(model, train_loader, val_loader)

        model.eval()
        preds = []
        true = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                pred = model(xb).cpu().numpy()
                preds.append(pred)
                true.append(yb.numpy())

        preds = np.vstack(preds)
        true = np.vstack(true)

        rmse = np.sqrt(mean_squared_error(true, preds))
        mae = mean_absolute_error(true, preds)

        direction_true = np.sign(true[:, 1:] - true[:, :-1])
        direction_pred = np.sign(preds[:, 1:] - preds[:, :-1])
        directional_acc = np.mean(direction_true == direction_pred)

        results.append((rmse, mae, directional_acc))

    return np.mean(results, axis=0)

param_grid = {
    "input_dim": [5],
    "d_model": [32, 64],
    "nhead": [2, 4],
    "num_layers": [1, 2],
    "dropout": [0.1]
}

best_score = float("inf")
best_params = None

for params in ParameterGrid(param_grid):
    rmse, mae, da = rolling_cv(X, y, TransformerModel, params)
    if rmse < best_score:
        best_score = rmse
        best_params = params

print("Best Transformer Params:", best_params)

split = int(len(X) * 0.8)
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]

train_ds = TimeSeriesDataset(X_train, y_train)
test_ds = TimeSeriesDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

transformer_model = TransformerModel(**best_params)
transformer_model = train_model(transformer_model, train_loader, test_loader)

lstm_model = LSTMModel(input_dim=5)
lstm_model = train_model(lstm_model, train_loader, test_loader)


def evaluate(model):
    model.eval()
    preds = []
    true = []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
            true.append(yb.numpy())

    preds = np.vstack(preds)
    true = np.vstack(true)

    rmse = np.sqrt(mean_squared_error(true, preds))
    mae = mean_absolute_error(true, preds)

    direction_true = np.sign(true[:, 1:] - true[:, :-1])
    direction_pred = np.sign(preds[:, 1:] - preds[:, :-1])
    directional_acc = np.mean(direction_true == direction_pred)

    return rmse, mae, directional_acc

t_rmse, t_mae, t_da = evaluate(transformer_model)
l_rmse, l_mae, l_da = evaluate(lstm_model)

print("\nTransformer Results")
print("RMSE:", t_rmse)
print("MAE:", t_mae)
print("Directional Accuracy:", t_da)

print("\nLSTM Results")
print("RMSE:", l_rmse)
print("MAE:", l_mae)
print("Directional Accuracy:", l_da)

def visualize_attention(model, sample):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(sample, dtype=torch.float32).unsqueeze(0).to(device)
        x_proj = model.input_proj(x)
        attn_output = model.transformer(x_proj)

    attention_matrix = attn_output.cpu().numpy()[0]

    plt.figure(figsize=(10,6))
    sns.heatmap(attention_matrix, cmap="viridis")
    plt.title("Attention Heatmap")
    plt.show()

sample = X_test[0]
visualize_attention(transformer_model, sample)

