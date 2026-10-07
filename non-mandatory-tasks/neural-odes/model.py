"""A learned continuous vector field and an autoregressive discrete GRU."""
import torch
from torch import nn


def rk4_step(field, state, parameter, step):
    k1 = field(state, parameter)
    k2 = field(state + step * k1 / 2, parameter)
    k3 = field(state + step * k2 / 2, parameter)
    k4 = field(state + step * k3, parameter)
    return state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6


class NeuralODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))

    def derivative(self, state, damping):
        return self.field(torch.cat([state, damping], dim=-1))

    def forward(self, initial, damping, steps, dt):
        state = initial
        values = [state]
        for _ in range(steps):
            state = rk4_step(self.derivative, state, damping, dt)
            values.append(state)
        return torch.stack(values, dim=1)


class DiscreteGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial_hidden = nn.Linear(3, 16)
        self.cell = nn.GRUCell(3, 16)
        self.increment = nn.Linear(16, 2)

    def forward(self, initial, damping, steps, dt):
        state = initial
        hidden = torch.tanh(self.initial_hidden(torch.cat([state, damping], dim=-1)))
        values = [state]
        for _ in range(steps):
            hidden = self.cell(torch.cat([state, damping], dim=-1), hidden)
            state = state + dt * self.increment(hidden)
            values.append(state)
        return torch.stack(values, dim=1)
