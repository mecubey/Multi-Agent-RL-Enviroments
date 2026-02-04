from torch import nn
import torch
import torch.nn.functional as F 
import numpy as np

class Network(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super(Network, self).__init__()
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(obs_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, action_dim)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)