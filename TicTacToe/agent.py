import numpy as np
import torch
import os
from torch import nn
from pettingzoo.classic import tictactoe_v3
from network import Network
from experience_replay import ReplayMemory

# create env
env = tictactoe_v3.env(render_mode=None)
env.reset()
network_id = "player_1"
pending = {network_id: None}
obs_dim = 18
action_dim = 9

# declare algorithm hyperparameters
episode_count = 10000
memory_capacity = 5000
epsilon = 1
batch_size = 128
discount = 0.95
learning_rate = 0.001
network_sync_rate = 500
epsilon_decay = 0.9995
epsilon_min = 0.001

# obs_shape = (3, 3, 2), action_shape = [0...9]
policy_dqn = Network(obs_dim, action_dim)
target_dqn = Network(obs_dim, action_dim)
target_dqn.load_state_dict(policy_dqn.state_dict()) # set target_network = q_network
loss_fn = nn.MSELoss()
memory = ReplayMemory(memory_capacity, obs_dim, action_dim)
optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=learning_rate)

step_count = 0

for episode_id in range(episode_count):
    net_observation, _, _, _, _ = env.last()
    for agent_id in env.agent_iter():
        obs, reward, terminated, truncated, info = env.last()
        done = terminated or truncated

        # random legal opponent
        if agent_id != network_id:
            action = env.action_space(agent_id).sample(obs["action_mask"])
            if done:
                action = None
            env.step(action)
            continue

        # now, our own agent acts
        # SAMPLING
        if pending[network_id] is not None: # it means we have stored previous state, previous action
            prev_state, prev_action = pending[network_id]
            memory.store(
                prev_state.reshape(-1),
                prev_action,
                reward,
                obs["observation"].reshape(-1),
                done,
                obs["action_mask"]
            )
        pending[network_id] = None

        if done:
            env.step(None)
            continue

        mask = obs["action_mask"]
        with torch.no_grad():
            if np.random.rand() < epsilon:
                action = env.action_space(agent_id).sample(mask)
            else:    
                logits = policy_dqn(torch.tensor(obs["observation"], dtype=torch.float32).unsqueeze(0)).squeeze()
                masked_logits = logits.masked_fill(torch.Tensor(mask) == 0, float('-inf'))                
                action = masked_logits.argmax().item()
        pending[network_id] = (obs["observation"], action)
        env.step(action)

        # TRAINING
        if memory.size >= batch_size:    
            states, actions, rewards, next_states, dones, masks = memory.sample(batch_size)
            with torch.no_grad():
                q_next = target_dqn(next_states)
                q_next[masks == 0] = -1e9
                max_next_q = q_next.max(dim=1)[0]
                target_q = rewards + (1 - dones) * discount * max_next_q
            current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
            loss = loss_fn(current_q, target_q)

            # backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        step_count += 1
        epsilon = max(epsilon * epsilon_decay, epsilon_min)
        if step_count > network_sync_rate:
            target_dqn.load_state_dict(policy_dqn.state_dict())
            step_count = 0
    env.reset()
    
save_location = os.path.join("TicTacToe", "TicTacToeNetwork.pt")
torch.save(policy_dqn.state_dict(), save_location)

env.close()