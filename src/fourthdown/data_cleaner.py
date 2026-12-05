import pandas as pd
import numpy as np
import nflreadpy as nfl
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch

class DataCleaner():
    def load_data():
        pbp = nfl.load_pbp(seasons=range(2015, 2025)).to_pandas()
        return pbp
    
    def clean_data(pbp, FEATURES):
        # fills missing scores Na to 0
        score_cols = ['total_home_score', 'total_away_score']
        pbp[score_cols] = pbp.groupby("game_id")[score_cols].ffill().fillna(0)

        # creates change collumn for all games
        pbp["home_diff"] = pbp["total_home_score"] - pbp["total_away_score"]
        pbp["change"] = (pbp["home_diff"] - pbp.groupby("game_id")["home_diff"].shift(1)).fillna(0)


        pbp["is_conv"] = (
            (pbp["extra_point_attempt"] == 1) | (pbp["two_point_attempt"] == 1)
        )

        next_is_conv = pbp.groupby("game_id")["is_conv"].shift(-1).fillna(False).astype(bool)
        next_change = pbp.groupby("game_id")["change"].shift(-1).fillna(0)

        pbp["event_pts"] = np.where(
            (pbp["change"] != 0) & ~pbp["is_conv"],
            pbp["change"] + np.where(next_is_conv, next_change, 0),
            np.nan,
        )

        pbp['next_score_home'] = (pbp.groupby(['game_id', 'game_half'])['event_pts'].bfill().fillna(0))

        sign = np.where(pbp["posteam"] == pbp["home_team"], 1, -1)
        pbp["net_points"] = pbp["next_score_home"] * sign



        fourth = pbp[(pbp["down"] == 4) & pbp["posteam"].notna()].copy()

        fourth["decision"] = np.select(
            [
                fourth["play_type"] == "punt",
                fourth["play_type"] == "field_goal",
                fourth["play_type"].isin(["run", "pass"]),
            ],
            ["punt", "field_goal", "go"],
            default="none",
        )
        fourth = fourth[fourth["decision"] != "none"]

        fourth = fourth.dropna(subset=FEATURES).copy()
        return fourth

    def to_tensor(fourth, FEATURES, DECISIONS):
        fourth['decision_idx'] = fourth['decision'].map({d: i for i, d in enumerate(DECISIONS)})

        X = fourth[FEATURES].values.astype(np.float32)
        y = fourth['net_points'].values.astype(np.float32)
        idx = fourth['decision_idx'].values.astype(np.int64)

        # Split into train/val
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(splitter.split(X, y, groups=fourth['game_id']))

        # Scale data
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])

        # Tensors
        X_train, X_val = torch.tensor(X_train), torch.tensor(X_val)
        y_train, y_val = torch.tensor(y[train_idx]), torch.tensor(y[val_idx])
        i_train, i_val = torch.tensor(idx[train_idx]), torch.tensor(idx[val_idx])

        return X_train, X_val, y_train, y_val, i_train, i_val, scaler
