import torch
import numpy as np
from mpe2 import simple_spread_v3
from agent import Agent

n_agents = 4
env = simple_spread_v3.env(render_mode="human", N=n_agents, dynamic_rescaling=True, max_cycles=50)
env.reset(1337)

obs_dim = env.observation_space("agent_0").shape[0]
action_dim = env.action_space("agent_0").n
learning_rate = 0.001
epsilon = 0.2
discount = 0.98

agent = Agent(obs_dim, action_dim, learning_rate, discount, epsilon) # we use one network for all agents
agent.actor.load_state_dict(torch.load(agent.get_save_location()))
agent.actor.eval()

for agent_id in env.agent_iter():
    observation, reward, termination, truncation, info = env.last()
    done = termination or truncation
    print(reward)

    if done:
        env.step(None)
        continue
        
    with torch.no_grad():
        logits = agent.actor(torch.tensor(observation, dtype=torch.float32))
        action = torch.argmax(logits).item()
        #action = env.action_space(agent_id).sample()
        print(action)
    env.step(action)
env.close()