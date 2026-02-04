import numpy as np
import torch

import torch

class ReplayMemory:
    def __init__(self, capacity, obs_dim, action_dim, device="cpu"):
        self.capacity = capacity
        self.device = device

        self.states = torch.zeros((capacity, obs_dim), dtype=torch.float32)
        self.actions = torch.zeros((capacity,), dtype=torch.long)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, obs_dim), dtype=torch.float32)
        self.dones = torch.zeros((capacity,), dtype=torch.float32)
        self.masks = torch.zeros((capacity, action_dim), dtype=torch.float32)

        self.next_mem = 0
        self.size = 0

    @torch.no_grad()
    def store(self, state, action, reward, next_state, done, mask):
        idx = self.next_mem

        self.states[idx].copy_(torch.as_tensor(state, dtype=torch.float32))
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx].copy_(torch.as_tensor(next_state, dtype=torch.float32))
        self.dones[idx] = float(done)
        self.masks[idx].copy_(torch.as_tensor(mask, dtype=torch.float32))

        self.next_mem = (self.next_mem + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = torch.randint(0, self.size, (batch_size,))

        return (
            self.states[indices].to(self.device),
            self.actions[indices].to(self.device),
            self.rewards[indices].to(self.device),
            self.next_states[indices].to(self.device),
            self.dones[indices].to(self.device),
            self.masks[indices].to(self.device)
        )
