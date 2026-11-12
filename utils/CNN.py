import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=28,out_channels=28,kernel_size=5,stride=1,padding=0)
        self.fc1 = nn.ReLU()
        self.m_pool = nn.MaxPool2d(kernel_size=2,stride=2)
        self.conv2 = nn.Conv2d(in_channels=28,out_channels=28,kernel_size=5,stride=1,padding=0)
        self.fc2 = nn.ReLU()
        self.conv3 = nn.Conv2d(in_channels=28,out_channels=28,kernel_size=5,stride=1,padding=0)
        self.fc3 = nn.ReLU()
