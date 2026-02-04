import numpy as np
import torch

import torch

class ReplayMemory:
    def __init__(self, capacity, obs_dim, device="cpu"):
        self.capacity = capacity
        self.device = device

        self.states = torch.zeros((capacity, obs_dim), dtype=torch.float32)
        self.actions = torch.zeros((capacity,), dtype=torch.long)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32)
        self.action_log_probs = torch.zeros((capacity,), dtype=torch.float32)
        self.dones = torch.zeros((capacity,), dtype=torch.float32)

        self.next_mem = 0

    @torch.no_grad()
    def store(self, state, action, reward, action_log_prob, done):
        idx = self.next_mem

        self.states[idx].copy_(torch.as_tensor(state, dtype=torch.float32))
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.action_log_probs[idx] = float(action_log_prob)
        self.dones[idx] = float(done)

        self.next_mem += 1

    def reset(self):
        self.next_mem = 0

    def full(self):
        return self.next_mem == self.capacity

    def get_trajectories(self):
        return (
            self.states,
            self.actions,
            self.rewards,
            self.action_log_probs,
            self.dones
        )