"""
Training loop for the DQN rover agent.
Run: python -m dqn_agent.train
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from .env import RoverEnv
from .dqn import DQNAgent


def train(episodes=500, target_sync_every=10):
    env = RoverEnv()
    agent = DQNAgent()

    rewards_history = []
    collision_history = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.buffer.push(state, action, reward, next_state, float(done))
            agent.update()
            state = next_state
            total_reward += reward

        if (ep + 1) % target_sync_every == 0:
            agent.sync_target()

        rewards_history.append(total_reward)
        collision_history.append(int(info.get("collision", False)))

        if (ep + 1) % 50 == 0:
            avg_r = np.mean(rewards_history[-50:])
            col_rate = np.mean(collision_history[-50:]) * 100
            print(f"Ep {ep+1:4d} | avg reward {avg_r:7.2f} | collision% {col_rate:.1f}")

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    window = 20
    smoothed_r = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
    ax1.plot(smoothed_r)
    ax1.set(title="Episode Reward (smoothed)", xlabel="Episode", ylabel="Reward")

    smoothed_c = np.convolve(collision_history, np.ones(window)/window, mode='valid')
    ax2.plot(smoothed_c * 100)
    ax2.set(title="Collision Rate % (smoothed)", xlabel="Episode", ylabel="%")

    plt.tight_layout()
    plt.savefig("dqn_training.png", dpi=150)
    plt.show()
    print("Training plot saved to dqn_training.png")

    agent.save()
    print("Model checkpoint saved to checkpoints/dqn.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()
    train(episodes=args.episodes)
