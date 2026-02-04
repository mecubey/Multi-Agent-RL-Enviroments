import os
import torch
from pettingzoo.classic import tictactoe_v3
from network import Network

env = tictactoe_v3.env(render_mode="human")
env.reset(seed=42)

save_location = os.path.join("TicTacToe", "TicTacToeNetwork.pt")
agent = Network(18, 9)
agent.load_state_dict(torch.load(save_location))
network_id = "player_1"

episode_count = 10

wins = 0

for i in range(episode_count):
    for agent_id in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()

        if termination or truncation:
            if agent_id == network_id:
                wins += max(0, reward)
            action = None
            env.step(action)
            continue
        else:
            if agent_id == network_id:
                mask = observation["action_mask"]
                with torch.no_grad():
                    logits = agent(torch.tensor(observation["observation"], dtype=torch.float32).unsqueeze(0)).squeeze()
                    masked_logits = logits.masked_fill(torch.Tensor(mask) == 0, float('-inf'))                
                    action = masked_logits.argmax().item()
            else:
                action = env.action_space(agent_id).sample(observation["action_mask"])
        env.step(action)
    env.reset()
env.close()

print("winrate of " + str((wins/episode_count)))