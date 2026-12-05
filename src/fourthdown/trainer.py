from model import MaskedMSE
import copy
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler


class Trainer:
    
    
 

    def train(model, optimizer, train_loader, X_val, y_val, i_val, epochs=50, patience=8):
        best_val, best_state, bad_epochs = float("inf"), None, 0

        for epoch in range(epochs):
            model.train()
            for xb, yb, ib in train_loader:
                optimizer.zero_grad()
                loss = MaskedMSE.masked_mse(model(xb), yb, ib)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = MaskedMSE.masked_mse(model(X_val), y_val, i_val).item()
            print(f"epoch {epoch + 1:02d}  val MSE {val_loss:.3f}")

            if val_loss < best_val:
                best_val, bad_epochs = val_loss, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        model.load_state_dict(best_state)   # restore the best epoch
        model.eval()
        return model

    def predict(situation, model, scaler, FEATURES, DECISIONS):
        
        
        x = np.array([[situation[f] for f in FEATURES]], dtype=np.float32)
        x = torch.tensor(scaler.transform(x).astype(np.float32))

        model.eval()
        with torch.no_grad():
            out = model(x)[0].tolist()

        results = dict(zip(DECISIONS, out))
        if situation['yardline_100'] > 55:
            results['field_goal'] = None
        return results