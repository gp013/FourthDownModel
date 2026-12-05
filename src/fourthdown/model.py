import torch.nn as nn

class FourthDownNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )
    
    def forward(self, x):
        return self.net(x)

class MaskedMSE(nn.Module):
    def masked_mse(pred, target, idx):
        chosen = pred.gather(1, idx.unsqueeze(1)).squeeze(1)
        return ((chosen - target) ** 2).mean()