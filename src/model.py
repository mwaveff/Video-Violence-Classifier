import torch
import torch.nn as nn
from torchvision import models as torchvision_models

class CNN_LSTM(nn.Module):
    def __init__(self, hidden_dim=256, num_layers=1, num_classes=2):
        super().__init__()

        # Backbone: ResNet-18
        base = torchvision_models.resnet18(weights='IMAGENET1K_V1')
        self.cnn = nn.Sequential(*list(base.children())[:-1]) # (B, 512, 1, 1)

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x): # x = (B, C, T, H, W)
        B, C, T, H, W = x.size()

        cnn_features = []
        for t in range(T):
            ft = self.cnn(x[:, :, t]) # (B, 512, 1, 1) - Обробка окремого кадру
            ft = ft.view(B, 512)
            cnn_features.append(ft)

        seq = torch.stack(cnn_features, dim=1) # (B, T, 512)
        
        # Обробка LSTM
        lstm_out, _ = self.lstm(seq)
        
        # Використовуємо ознаки останнього кроку часу (для класифікації всього відео)
        out = lstm_out[:, -1, :] 

        return self.fc(out)