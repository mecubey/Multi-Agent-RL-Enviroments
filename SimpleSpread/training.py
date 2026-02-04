import torch
from mpe2 import simple_spread_v3
from agent import Agent
from experience_replay import ReplayMemory

n_agents = 4

env = simple_spread_v3.env(render_mode=None, N=n_agents, max_cycles = 50)
env.reset()

traj_num = 512
max_iter = 5000
obs_dim = env.observation_space("agent_0").shape[0]
action_dim = env.action_space("agent_0").n
learning_rate = 0.001
epsilon = 0.2
training_epoch_num = 4 # how many times we train per set of trajectories
discount = 0.98
pending = {agent: (None, None, None, None, False) for agent in env.agents} # we need this to properly collect transitions for individual agents -> (state, action, action_prob, stored)
stored_ind = 4
memories = {agent: ReplayMemory(traj_num, obs_dim) for agent in env.agents}

agent = Agent(obs_dim, action_dim, learning_rate, discount, epsilon) # we use one network for all agents

for _ in range(max_iter):
    #print("At iteration " + str(_))
    for agent_id in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()
        done = termination or truncation
        
        if pending[agent_id][stored_ind]: # if there was a previous step
            # collect reward, done flag and store entire transition
            prev_state, prev_action, prev_action_prob, prev_reward, stored = pending[agent_id]
            
            memories[agent_id].store(
                prev_state, prev_action, 
                -abs(reward-prev_reward), # calculate per-step reward by doing new_cum_reward-prev_cum_reward
                prev_action_prob, done
            )
            pending[agent_id] = (None, None, None, None, False)
        
        if all([mem.full() for mem in memories.values()]): # every agent has collected all their trajectories, so now we need to train
            trajectories = [memories[idx].get_trajectories() for idx in memories.keys()]
            rtgs = [agent.compute_rtgs(traj) for traj in trajectories]
            advantages = [agent.compute_advantages(traj, rtg) for traj, rtg in zip(trajectories, rtgs)]
            aggr_critic_loss = 0.0
            aggr_actor_loss = 0.0
            for i in range(n_agents):
                critic_loss, actor_loss = agent.compute_loss(trajectories[i], advantages[i], rtgs[i])
                aggr_critic_loss += critic_loss
                aggr_actor_loss += actor_loss
            aggr_critic_loss /= n_agents
            aggr_actor_loss /= n_agents
            print(aggr_actor_loss)
            agent.optimize(aggr_critic_loss, aggr_actor_loss)

            for mem in memories.values(): # we begin collecting trajectories anew
                mem.reset()

        if done:
            env.step(None)
            continue

        # agent policy
        with torch.no_grad():
            logits = agent.actor(torch.tensor(observation, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        pending[agent_id] = (observation, action, log_prob, reward, True)
        env.step(action.item())
        
    env.reset()
    
env.close()

agent.save()