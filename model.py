import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        # 입력: [B, 1, 28, 28]
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        # [B, 32, 28, 28] -> [B, 32, 14, 14]
        self.pool = nn.MaxPool2d(kernel_size = 2, stride=2)

        # [B, 32, 14, 14] -> [B, 64, 14, 14]
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        # 최종 feature: [B, 64, 7, 7]
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # x: [B, 1, 28, 28]

        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)

        #[B, 64, 7, 7] -> [B, 64*7*7]
        x = torch.flatten(x, start_dim = 1)

        x = self.fc1(x)
        x = F.relu(x)
        
        x = self.fc2(x)

        return x