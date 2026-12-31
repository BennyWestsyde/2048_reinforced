import torch
import torch.nn.functional as F

import KEYS
from Models import DuelingDQN


class ReplayBuffer:
	"""Ring buffer kept on the training device, so sampling copies nothing between CPU and GPU."""

	def __init__(self, capacity, device):
		self.capacity = capacity
		self.device = device
		self.states = torch.zeros((capacity, 4, 4), dtype=torch.uint8, device=device)
		self.next_states = torch.zeros_like(self.states)
		self.next_legal = torch.zeros((capacity, 4), dtype=torch.bool, device=device)
		self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
		self.rewards = torch.zeros(capacity, device=device)
		self.dones = torch.zeros(capacity, device=device)
		self.position = 0
		self.size = 0

	def push(self, states, actions, rewards, next_states, next_legal, dones):
		count = len(states)
		index = (torch.arange(count, device=self.device) + self.position) % self.capacity
		self.states[index] = states
		self.actions[index] = actions
		self.rewards[index] = rewards
		self.next_states[index] = next_states
		self.next_legal[index] = next_legal
		self.dones[index] = dones.float()
		self.position = (self.position + count) % self.capacity
		self.size = min(self.size + count, self.capacity)

	def sample(self, batch_size):
		index = torch.randint(self.size, (batch_size,), device=self.device)
		return (self.states[index], self.actions[index], self.rewards[index], self.next_states[index],
		        self.next_legal[index], self.dones[index])

	def __len__(self):
		return self.size


class DQNAgent:
	"""Double DQN with a target network. Illegal moves are never chosen."""

	def __init__(self, device):
		self.device = device
		self.model = DuelingDQN().to(device)
		self.target_model = DuelingDQN().to(device)
		self.target_model.load_state_dict(self.model.state_dict())
		self.target_model.requires_grad_(False)
		self.optimizer = torch.optim.Adam(self.model.parameters(), lr=KEYS.learning_rate, fused=True)
		self.replay_buffer = ReplayBuffer(KEYS.replay_capacity, device)
		self.moves_seen = 0

	@property
	def epsilon(self):
		progress = min(1.0, self.moves_seen / KEYS.epsilon_decay_moves)
		return KEYS.epsilon_start + (KEYS.epsilon_end - KEYS.epsilon_start) * progress

	@torch.no_grad()
	def act(self, boards, legal, explore=False):
		actions = self.model(boards).masked_fill(~legal, float("-inf")).argmax(1)
		if explore:
			random_actions = (torch.rand(legal.shape, device=self.device) + legal).argmax(1)
			use_random = torch.rand(len(boards), device=self.device) < self.epsilon
			actions = torch.where(use_random, random_actions, actions)
			self.moves_seen += len(boards)
		return actions

	def learn(self):
		"""One gradient step. Returns the loss as a tensor: reading its value makes the CPU wait for the GPU."""
		states, actions, rewards, next_states, next_legal, dones = self.replay_buffer.sample(KEYS.batch_size)
		with torch.no_grad():
			best = self.model(next_states).masked_fill(~next_legal, float("-inf")).argmax(1, keepdim=True)
			next_q = self.target_model(next_states).gather(1, best).squeeze(1)
			expected_q = rewards + KEYS.gamma * next_q * (1 - dones)
		current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
		loss = F.smooth_l1_loss(current_q, expected_q)
		self.optimizer.zero_grad(set_to_none=True)
		loss.backward()
		self.optimizer.step()
		with torch.no_grad():
			torch._foreach_lerp_(list(self.target_model.parameters()), list(self.model.parameters()), KEYS.target_update_rate)
		return loss.detach()

	def state_dict(self):
		return {"model": self.model.state_dict(), "target_model": self.target_model.state_dict(),
		        "optimizer": self.optimizer.state_dict(), "moves_seen": self.moves_seen}

	def load_state_dict(self, state):
		self.model.load_state_dict(state["model"])
		self.target_model.load_state_dict(state["target_model"])
		self.optimizer.load_state_dict(state["optimizer"])
		self.moves_seen = state["moves_seen"]
