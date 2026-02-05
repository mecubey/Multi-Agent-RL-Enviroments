# Generated with ChatGPT (had to do some minor fixes for it to work)
# I used this sb3 PPO implementation to measure how good my own PPO implementation is
# ...they're both about equally as good

from pettingzoo.mpe import simple_spread_v3

import supersuit as ss

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy


# -----------------------------
# Environment factory
# -----------------------------
def make_env(render_mode=None):
    """
    Creates a SimpleSpread parallel environment wrapped for SB3.
    """
    env = simple_spread_v3.parallel_env(
        N=4,
        local_ratio=0.5,
        max_cycles=25,
        continuous_actions=False,
        render_mode=render_mode,
    )

    # Convert PettingZoo parallel env to a Gymnasium-style env
    env = ss.pettingzoo_env_to_vec_env_v1(env)

    # Stack observations if desired (optional but often helpful)
    env = ss.concat_vec_envs_v1(
        env,
        num_vec_envs=1,
        num_cpus=1,
        base_class="stable_baselines3",
    )

    return env


# -----------------------------
# Training
# -----------------------------
def train():
    env = make_env()

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        device="auto",
    )

    model.learn(total_timesteps=4_500_000)

    model.save("SimpleSpread/ppo_simplespread")

    env.close()


# -----------------------------
# Evaluation + rendering
# -----------------------------
def evaluate():
    env = make_env(render_mode=None)

    model = PPO.load("SimpleSpread/ppo_simplespread")

    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=1000,
        deterministic=True,
    )
    
    print(f"Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")

    env.close()


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    #train()
    evaluate()
