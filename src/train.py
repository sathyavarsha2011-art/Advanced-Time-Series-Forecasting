
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from models import LSTMForecaster

def create_windows(series, input_len=30, horizon=1):
    X, y = [], []
    for i in range(len(series) - input_len - horizon + 1):
        X.append(series[i:i+input_len])
        y.append(series[i+input_len:i+input_len+horizon])
    return np.array(X), np.array(y)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.data, index_col=0, parse_dates=True)
    series = df.iloc[:, 0].values.astype(float)
    X, y = create_windows(series)
    X = torch.tensor(X).unsqueeze(-1).float()
    y = torch.tensor(y).squeeze(-1).float()

    ds = TensorDataset(X, y)
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    model = LSTMForecaster()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(5):
        model.train()
        epoch_loss = 0.0
        for xb, yb in dl:
            optim.zero_grad()
            out = model(xb)
            loss = loss_fn(out.squeeze(-1), yb)
            loss.backward()
            optim.step()
            epoch_loss += loss.item()
        print(f'Epoch {epoch+1} loss {epoch_loss/len(dl):.6f}')
