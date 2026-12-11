"""
deep q learning
cartpole
https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
"""

# %%libraries
import gymnasium as gym
import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count
import pygame

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

env = gym.make("CartPole-v1", render_mode = "human") #render mod human ile insan gözünün algılayabileceği bir şekilde render eder
device = "cpu"
Transition = namedtuple("Transition", 
                        ["state", "action", "next_state", "reward"])


# %% replay memory oluşturma
class ReplayMemory(object):
    def __init__(self, capacity):  #initializer
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):  #save #transition
        self.memory.append(Transition(*args))

    def sample(self, batch_size):  #rastgele sample seçme
        return random.sample(self.memory, batch_size)

    def __len__(self):  #memory uzunluğu
        return len(self.memory)

# %% deep q learning modeli oluşturma

class DQN(nn.Module):

    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()

        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128,128)
        self.layer3 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

#hiperparametrelerin ve yardımcı fonksiyonların belirlenmesi

batch_size = 128
gamma = 0.99 #discount factor
eps_start = 0.9
eps_end = 0.05
eps_decay = 1000
tau = 0.005 #update rate of target network
lr = 1e-4

n_actions = env.action_space.n #action sayısı

state, info = env.reset() #ortamı resetle state = initial state
n_observations = len(state)

policy_net = DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=lr, amsgrad=True)
memory = ReplayMemory(10000)

steps_done = 0
episode_durations = []

def select_action(state):
    global steps_done
    if state is None:
        raise ValueError("select_action fonksiyonuna None state gonderildi.")
    sample = random.random()
    eps_threshold = eps_end + (eps_start - eps_end)*math.exp(-1*steps_done/eps_decay)
    steps_done += 1

#eğer sample eps_threshold dan büyükse ajan nn ile action seçer, değilse rastgele action seçilir
    if sample > eps_threshold:
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1,1)
    else:
        return torch.tensor([[env.action_space.sample()]], device=device, dtype=torch.long)

def plot_durations(show_result = False):
    plt.figure(1)
    durations_t = torch.tensor(episode_durations, dtype=torch.float)
    plt.clf()

    if show_result:
        plt.title("Result")
    else:
        plt.title("Traning...")
    plt.xlabel("Episode")
    plt.ylabel("Duration")

    plt.plot(durations_t.numpy(), label = "Episode Duration")

    if len(durations_t) >= 100:
        means = durations_t.unfold(0,100,1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy(), label="100 Episode Average")

    plt.legend()
    plt.tight_layout()
    plt.draw()
    plt.pause(0.01)

def optimize_model(): #hafızada yeterli deneyim var mı yok mu kontrol et, yoksa hafızadan sil
    if len(memory) < batch_size:
        return

    #hafızadan rastgele bir grup deneyim örneği alınır
    transitions = memory.sample(batch_size)
    #ayırma işlemi
    batch = Transition(*zip(*transitions))

    #sonraki durumları none olmayan bir boolean maskesi oluşturur
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=device, dtype=torch.bool)
    
    #terminal olmayan tüm durumları tek bir tensor olarak birleştirir
    non_final_next_states = torch.cat(
    [s for s in batch.next_state if s is not None]
) if any(s is not None for s in batch.next_state) else None
    
    #grup içindeki state, action ve reward birleştirilir
    
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    state_action_values = policy_net(state_batch).gather(1, action_batch)

    next_state_values = torch.zeros(batch_size, device=device)
    with torch.no_grad():
        if non_final_next_states is not None:
            next_state_values[non_final_mask] = (target_net(non_final_next_states).max(1).values)

    expected_state_action_values = (next_state_values*gamma) + reward_batch

    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

#model eğitimi ve sonuçların değerlendirilmesi
plt.ion()
num_episodes = 250

for i_episode in range(num_episodes):
    #reset env
    state, info = env.reset()
    state = torch.tensor(state, dtype = torch.float32, device=device).unsqueeze(0)

    for t in count():
        action = select_action(state) #action seçme
        observation, reward, terminated, truncated, _ = env.step(action.item())
        reward = torch.tensor([reward], device=device) #reward -> pozitifte olabilir negatifte (ödül/ceza)
        done = terminated or truncated #kaybettik (yandık)

        if terminated:
            next_state = None
        else:
            next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

        #transitionları memoryde depola
        memory.push(state, action, next_state, reward)

        #state güncelle
        state = next_state
            
        #training
        optimize_model()

        #update network parameters
        target_net_state_dict = target_net.state_dict()
        policy_net_state_dict = policy_net.state_dict()

        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*tau + target_net_state_dict[key]*(1-tau)
        target_net.load_state_dict(target_net_state_dict)

        if done:
            episode_durations.append(t+1)
            if (i_episode + 1) % 25 == 0:
                plot_durations()
            print("Episode", i_episode + 1, "finished in", t + 1, "steps")
            break

print("Done")

plot_durations(show_result=True)

plt.ioff()
plt.show()

print("CartPole penceresini kapatmak için pencerenin X tuşuna basın.")

running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    pygame.time.wait(50)


env.close()
