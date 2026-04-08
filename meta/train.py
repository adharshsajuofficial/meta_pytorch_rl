import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import env  # This imports and registers your SysDiagEnv-v0

# Hyperparameters
LEARNING_RATE = 0.001
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
MEMORY_SIZE = 10000
BATCH_SIZE = 32
EPISODES = 300

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        # Small network is perfectly fine for a 4-state discrete space
        self.fc1 = nn.Linear(input_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

def state_to_tensor(state, num_states=4):
    """Converts a discrete integer state into a one-hot encoded tensor."""
    tensor = torch.zeros(num_states)
    tensor[state] = 1.0
    return tensor

def train():
    environment = gym.make('SysDiagEnv-v0')
    num_states = environment.observation_space.n
    num_actions = environment.action_space.n

    model = DQN(num_states, num_actions)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    memory = deque(maxlen=MEMORY_SIZE)

    epsilon = EPSILON_START

    print("Starting PyTorch DQN Training...")
    
    for episode in range(EPISODES):
        state, _ = environment.reset()
        state_tensor = state_to_tensor(state, num_states)
        total_reward = 0
        done = False

        while not done:
            # Epsilon-greedy action selection (Explore vs Exploit)
            if random.random() < epsilon:
                action = environment.action_space.sample()
            else:
                with torch.no_grad():
                    q_values = model(state_tensor)
                    action = torch.argmax(q_values).item()

            # Execute action in the environment
            next_state, reward, terminated, truncated, _ = environment.step(action)
            done = terminated or truncated
            next_state_tensor = state_to_tensor(next_state, num_states)
            total_reward += reward

            # Store transition in memory buffer
            memory.append((state_tensor, action, reward, next_state_tensor, done))
            state_tensor = next_state_tensor

            # Experience Replay (Train the neural net)
            if len(memory) >= BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.stack(states)
                actions = torch.tensor(actions).unsqueeze(1)
                rewards = torch.tensor(rewards, dtype=torch.float32)
                next_states = torch.stack(next_states)
                dones = torch.tensor(dones, dtype=torch.float32)

                # Compute Q targets using Bellman equation
                with torch.no_grad():
                    max_next_q_values = model(next_states).max(1)[0]
                    target_q_values = rewards + GAMMA * max_next_q_values * (1 - dones)

                # Compute current Q values
                current_q_values = model(states).gather(1, actions).squeeze()

                # Backpropagation
                loss = loss_fn(current_q_values, target_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        # Decay exploration rate
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}/{EPISODES} | Reward: {total_reward:.2f} | Epsilon: {epsilon:.3f}")

    print("\n--- TRAINING COMPLETE ---")
    print("Executing Final Zero-Shot Evaluation (Exploitation Only):")
    
    # Test the trained model without exploration
    state, _ = environment.reset()
    done = False
    
    while not done:
        state_tensor = state_to_tensor(state, num_states)
        with torch.no_grad():
            action = torch.argmax(model(state_tensor)).item()
        
        state, reward, terminated, truncated, info = environment.step(action)
        done = terminated or truncated
        print(f"Action Selected: {action} | State Reached: {state} | Info: {info['status']}")

if __name__ == "__main__":
    train()