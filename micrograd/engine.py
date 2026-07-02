"""A tiny scalar-valued reverse-mode autograd engine.

Each :class:`Value` wraps a single Python float and records the operation that
produced it plus references to its parents.  Calling :meth:`Value.backward` runs
reverse-mode automatic differentiation over the DAG via a topological sort,
accumulating ``grad`` on every node.

This is a faithful re-implementation of Karpathy's ``micrograd`` engine, with a
couple of extra ops (``exp``, ``__truediv__``) implemented from scratch.
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Set, Tuple, Union

Number = Union[int, float]


class Value:
    """A scalar value in the autograd graph."""

    __slots__ = ("data", "grad", "_backward", "_prev", "_op", "label")

    def __init__(
        self,
        data: Number,
        _children: Tuple["Value", ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0
        # internal: closure that propagates gradient to the node's parents
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Value"] = set(_children)
        self._op: str = _op
        self.label: str = label

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _coerce(other: Union["Value", Number]) -> "Value":
        return other if isinstance(other, Value) else Value(other)

    # -- core ops --------------------------------------------------------
    def __add__(self, other: Union["Value", Number]) -> "Value":
        other = self._coerce(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: Union["Value", Number]) -> "Value":
        other = self._coerce(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other: Number) -> "Value":
        assert isinstance(other, (int, float)), "only int/float powers supported"
        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward() -> None:
            # d/dx x**n = n * x**(n-1)
            self.grad += (other * self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> "Value":
        x = self.data
        out = Value(math.exp(x), (self,), "exp")

        def _backward() -> None:
            self.grad += out.data * out.grad  # d/dx e^x = e^x

        out._backward = _backward
        return out

    def log(self) -> "Value":
        x = self.data
        out = Value(math.log(x), (self,), "log")

        def _backward() -> None:
            self.grad += (1.0 / x) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(0.0 if self.data < 0 else self.data, (self,), "relu")

        def _backward() -> None:
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> "Value":
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    # -- derived ops -----------------------------------------------------
    def __neg__(self) -> "Value":
        return self * -1

    def __radd__(self, other: Number) -> "Value":
        return self + other

    def __sub__(self, other: Union["Value", Number]) -> "Value":
        return self + (-self._coerce(other))

    def __rsub__(self, other: Number) -> "Value":
        return self._coerce(other) + (-self)

    def __rmul__(self, other: Number) -> "Value":
        return self * other

    def __truediv__(self, other: Union["Value", Number]) -> "Value":
        return self * self._coerce(other) ** -1

    def __rtruediv__(self, other: Number) -> "Value":
        return self._coerce(other) * self ** -1

    # -- backprop --------------------------------------------------------
    def backward(self) -> None:
        """Run reverse-mode autodiff, filling ``.grad`` on every ancestor."""
        topo: list[Value] = []
        visited: Set[Value] = set()

        def build(v: "Value") -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


def topological_order(root: Value) -> Iterable[Value]:
    """Return nodes of ``root``'s DAG in topological (parents-before-child) order."""
    topo: list[Value] = []
    visited: Set[Value] = set()

    def build(v: Value) -> None:
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)

    build(root)
    return topo
