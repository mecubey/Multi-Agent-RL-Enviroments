import torch
import os
from network import Network
from torch import nn

class Agent():
    def __init__(self, obs_dim, action_dim, learning_rate, discount, epsilon = 0.2):
        self.actor = Network(obs_dim, action_dim)
        self.critic = Network(obs_dim, 1)
        self.learning_rate = learning_rate
        self.critic_loss_fn = nn.MSELoss()
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.learning_rate)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.learning_rate)
        self.discount = discount
        self.epsilon = epsilon

    def compute_rtgs(self, trajectories):
        states, actions, action_log_probs, rewards, dones = trajectories
        rtgs = torch.zeros_like(rewards)

        rtg = 0.0
        for t in reversed(range(len(rewards))):
            if dones[t]:
                rtg = 0.0
            rtg = rewards[t] + self.discount * rtg
            rtgs[t] = rtg

        rtgs = (rtgs - rtgs.mean()) / (rtgs.std() + 1e-8)

        return rtgs        

    def compute_advantages(self, trajectories, rtgs):
        states, actions, action_log_probs, rewards, dones = trajectories

        A = rtgs - self.critic(states).squeeze().detach()
        return (A - A.mean()) / (A.std() + 1e-8)
    
    def compute_loss(self, trajectories, advantages, rtgs):
        states, actions, action_log_probs, rewards, dones = trajectories
        
        # critic
        values = self.critic(states).squeeze()
        critic_loss = self.critic_loss_fn(rtgs, values)
        
        # actor
        dist = torch.distributions.Categorical(logits=self.actor(states))
        new_log_probs = dist.log_prob(actions) # select the log_prob of the actions actually taken
        prob_ratios = torch.exp(new_log_probs-action_log_probs)
        surr_1 = prob_ratios * advantages
        surr_2 = torch.clamp(prob_ratios, 1-self.epsilon, 1+self.epsilon) * advantages
        actor_loss = -torch.mean(torch.min(surr_1, surr_2))
        
        return critic_loss, actor_loss
    
    def optimize(self, critic_loss, actor_loss):
        # optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

    def get_save_location(self):
        return os.path.join("SimpleSpread", "SimpleSpreadAgent.pt")

    def save(self):
        torch.save(self.actor.state_dict(), self.get_save_location())