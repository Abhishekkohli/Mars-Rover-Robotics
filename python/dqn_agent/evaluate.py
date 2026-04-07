"""
Evaluate a trained DQN agent over N episodes with greedy (no exploration) policy.
Run: python -m dqn_agent.evaluate --checkpoint checkpoints/dqn.pt --episodes 100
"""
import argparse
import numpy as np
from .env import RoverEnv
from .dqn import DQNAgent


def evaluate(checkpoint_path="checkpoints/dqn.pt", episodes=100):
    env = RoverEnv()
    agent = DQNAgent()
    agent.load(checkpoint_path)
    # Disable exploration entirely
    agent.eps_start = 0.0
    agent.eps_end = 0.0

    rewards, collisions, successes, steps = [], [], [], []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            state, reward, done, info = env.step(action)
            total_reward += reward

        rewards.append(total_reward)
        collisions.append(info["collision"])
        successes.append(info["reached"])
        steps.append(env.step_count)

    print(f"Evaluation over {episodes} episodes:")
    print(f"  Avg reward:     {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  Collision rate: {np.mean(collisions)*100:.1f}%")
    print(f"  Success rate:   {np.mean(successes)*100:.1f}%")
    print(f"  Avg steps:      {np.mean(steps):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/dqn.pt")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.episodes)
