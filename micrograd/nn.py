"""A minimal neural-network library built on top of the scalar autograd
:class:`~micrograd.engine.Value`.

Mirrors the ``micrograd.nn`` API: ``Module`` (base), ``Neuron``, ``Layer`` and
``MLP``.  Weights are plain lists of :class:`Value` objects, so a full forward /
backward pass exercises the engine end-to-end.
"""
from __future__ import annotations

import random
from typing import List, Sequence, Union

from .engine import Value


class Module:
    """Base class: exposes ``parameters`` and ``zero_grad``."""

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self) -> List[Value]:
        return []


class Neuron(Module):
    """A single neuron: ``act(w . x + b)``."""

    def __init__(self, nin: int, nonlin: bool = True) -> None:
        self.w: List[Value] = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b: Value = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: Sequence[Union[Value, float]]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self) -> List[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        kind = "ReLU" if self.nonlin else "Linear"
        return f"{kind}Neuron({len(self.w)})"


class Layer(Module):
    """A dense layer: a list of ``nout`` neurons over ``nin`` inputs."""

    def __init__(self, nin: int, nout: int, **kwargs) -> None:
        self.neurons: List[Neuron] = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x: Sequence[Union[Value, float]]):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self) -> List[Value]:
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """A multi-layer perceptron.  All hidden layers are ReLU, the output layer
    is linear (``nonlin=False``)."""

    def __init__(self, nin: int, nouts: Sequence[int]) -> None:
        sz = [nin] + list(nouts)
        self.layers: List[Layer] = [
            Layer(sz[i], sz[i + 1], nonlin=i != len(nouts) - 1)
            for i in range(len(nouts))
        ]

    def __call__(self, x: Sequence[Union[Value, float]]):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
