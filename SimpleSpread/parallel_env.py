import torch
import torch.nn as nn
import torch.functional as F
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
from mpe2 import simple_spread_v3
from agent import PPOAgent

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_AGENTS = 4
TRAJECTORY_LEN = 256 # how many transitions each agent's trajectory should hold
PPO_EPOCHS = 3 # how many times we train per set of trajectories
MAX_UPDATES = 6000
GAMMA = 0.99
CLIP_EPS = 0.2
LR = 3e-4
ENTROPY_COEFF = 0.01

def train():
    env = simple_spread_v3.parallel_env(N=NUM_AGENTS)
    observations, _ = env.reset()
    agents = env.agents[:]

    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).n

    model = PPOAgent(obs_dim, act_dim, LR, GAMMA, CLIP_EPS, NUM_AGENTS, ENTROPY_COEFF, DEVICE)

    agent_one_hots = {agent: [1 if j==i else 0 for j in range(NUM_AGENTS)] for i, agent in enumerate(agents)}

    for update in range(MAX_UPDATES):
        print("At update " + str(update))

        obs_buf = {agent: [] for agent in agents}
        act_buf = {agent: [] for agent in agents}
        logp_buf = {agent: [] for agent in agents}
        rew_buf = {agent: [] for agent in agents}
        done_buf = {agent: [] for agent in agents}
        val_buf = []
        all_obs_buf = []

        for _ in range(TRAJECTORY_LEN):
            obs_tensor = torch.tensor(
                [np.append(observations[a], agent_one_hots[a]) for a in agents],
                dtype=torch.float32,
                device=DEVICE
            )

            all_obs = torch.tensor(np.concatenate(list(observations.values())), dtype=torch.float32, device=DEVICE)
            all_obs_buf.append(all_obs)

            actions, logprobs, all_states_value = model.act(obs_tensor, all_obs)

            action_dict = {
                agent: actions[i].item()
                for i, agent in enumerate(agents)
            }

            next_obs, rewards, terminations, truncations, infos = env.step(action_dict)

            for i, agent in enumerate(agents):
                obs_buf[agent].append(obs_tensor[i])
                act_buf[agent].append(actions[i])
                logp_buf[agent].append(logprobs[i])
                rew_buf[agent].append(rewards[agent])
                done_buf[agent].append(terminations[agent] or truncations[agent])
            val_buf.append(all_states_value)

            observations = next_obs

            if not env.agents:
                observations, _ = env.reset()

        rtgs_buf = {}
        advantages_buf = {}

        # convert to tensor to feed into network
        val_buf = torch.stack(val_buf)
        all_obs_buf = torch.stack(all_obs_buf)
        for agent in agents:
            obs_buf[agent] = torch.stack(obs_buf[agent])
            act_buf[agent] = torch.stack(act_buf[agent])
            logp_buf[agent] = torch.stack(logp_buf[agent])
            rew_buf[agent] = torch.tensor(rew_buf[agent], dtype=torch.float32, device=DEVICE)
            done_buf[agent] = torch.tensor(done_buf[agent], dtype=torch.float32, device=DEVICE)
            rtgs_buf[agent] = model.compute_rtgs(rew_buf[agent], done_buf[agent])
            advantages_buf[agent] = model.compute_advantages(rtgs_buf[agent], val_buf)

        for _ in range(PPO_EPOCHS):
            aggr_critic_loss = 0.0
            aggr_actor_loss = 0.0
            
            all_values = model.critic(all_obs_buf).squeeze(-1) # with centralized critic, only need to calculate this once for all agents

            # compute loss for each individual agent, and sum up
            for i, agent in enumerate(agents):
                critic_loss, actor_loss = model.compute_loss(all_values, obs_buf[agent], act_buf[agent], logp_buf[agent], advantages_buf[agent], rtgs_buf[agent])
                aggr_critic_loss += critic_loss
                aggr_actor_loss += actor_loss

            # get mean loss
            aggr_critic_loss /= NUM_AGENTS
            aggr_actor_loss /= NUM_AGENTS
            model.optimize(aggr_critic_loss, aggr_actor_loss)

    env.close()

    model.save("PPO_SimpleSpread")

def evaluate(episodes=5, random=False, render_mode = None):
    env = simple_spread_v3.parallel_env(render_mode=render_mode, N=NUM_AGENTS)

    observations, _ = env.reset()
    agents = env.agents[:]

    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).n

    model = PPOAgent(obs_dim, act_dim)
    model.load_actor("PPO_SimpleSpread")
    model.set_actor_eval()
    agent_one_hots = {agent: [1 if j==i else 0 for j in range(NUM_AGENTS)] for i, agent in enumerate(agents)}

    episode_returns = []

    for ep in range(episodes):
        observations, _ = env.reset()
        agents = env.agents[:]

        episode_reward = {agent: 0.0 for agent in agents}

        while env.agents:
            obs_tensor = torch.tensor(
                [np.append(observations[a], agent_one_hots[a]) for a in agents],
                dtype=torch.float32,
                device=DEVICE
            )

            if not random:
                with torch.no_grad():
                    logits = model.actor(obs_tensor)
                    actions = torch.argmax(logits, dim=-1)
                actions_dict = {
                    agent: actions[i].item()
                    for i, agent in enumerate(agents)
                }
            else:
                actions_dict = {agent: env.action_space(agent).sample() for agent in env.agents}

            observations, rewards, terminations, truncations, infos = env.step(actions_dict)

            for agent in agents:
                episode_reward[agent] += rewards[agent]

            env.render()

        episode_returns.append(np.mean(list(episode_reward.values())))

    mean_return = np.mean(episode_returns)
    std_return = np.std(episode_returns)
    print(f"Mean return: {mean_return:.2f} ± {std_return:.2f}")


if __name__ == "__main__":
    #train()
    evaluate(1000, False, None)
    evaluate(1000, True, None)