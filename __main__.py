from data_cleaner import DataCleaner
from model import FourthDownNet
from model import MaskedMSE
from torch.utils.data import DataLoader, TensorDataset
import torch
from trainer import Trainer
import numpy as np

FEATURES = ['yardline_100', 'ydstogo', 'half_seconds_remaining', 'game_seconds_remaining', 'score_differential', 'posteam_timeouts_remaining', 'defteam_timeouts_remaining']
DECISIONS = ['go', 'punt', 'field_goal']

model = FourthDownNet(len(FEATURES))

pbp = DataCleaner.load_data()
fourth = DataCleaner.clean_data(pbp, FEATURES)

X_train, X_val, y_train, y_val, i_train, i_val, scaler = DataCleaner.to_tensor(fourth, FEATURES, DECISIONS)

train_loader = DataLoader(
    TensorDataset(X_train, y_train, i_train), batch_size=256, shuffle=True
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

print("baseline MSE:", y_val.var().item())

model = Trainer.train(model, optimizer, train_loader, X_val, y_val, i_val)



base = {
    "half_seconds_remaining": 700, "game_seconds_remaining": 1600,
    "score_differential": 0,
    "posteam_timeouts_remaining": 3, "defteam_timeouts_remaining": 3,
}

tests = {
    "4th & 2 at opp 35":   {"yardline_100": 35, "ydstogo": 2,  **base},
    "4th & 5 at opp 15":   {"yardline_100": 15, "ydstogo": 5,  **base},
    "4th & 10 at own 25":  {"yardline_100": 75, "ydstogo": 10, **base},
    "4th & 1 at opp 3":    {"yardline_100": 3,  "ydstogo": 1,  **base},
}

for name, s in tests.items():
    print(name, {k: round(v, 2) if v is not None else None for k, v in Trainer.predict(s, model, scaler, FEATURES, DECISIONS).items()})
