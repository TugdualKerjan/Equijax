from abc import ABC, abstractmethod
from typing import Dict, Any, Set, Callable
from dataclasses import dataclass


class Expression(ABC):
    """Abstract base class for mathematical expressions."""

    @abstractmethod
    def __repr__(self) -> str:
        """Return LaTeX representation of the expression."""
        pass

    @abstractmethod
    def free_symbols(self) -> Set[str]:
        """Return set of free symbols in the expression."""
        pass

    @abstractmethod
    def substitute(self, subs: Dict[str, 'Expression']) -> 'Expression':
        """Substitute symbols with expressions."""
        pass

    @abstractmethod
    def compile(self) -> Callable[..., Any]:
        """Compile expression to a callable function."""
        pass

    def __add__(self, other):
        return Add(self, _ensure_expression(other))

    def __radd__(self, other):
        return Add(_ensure_expression(other), self)

    def __sub__(self, other):
        return Add(self, Mul(Integer(-1), _ensure_expression(other)))

    def __rsub__(self, other):
        return Add(_ensure_expression(other), Mul(Integer(-1), self))

    def __mul__(self, other):
        return Mul(self, _ensure_expression(other))

    def __rmul__(self, other):
        return Mul(_ensure_expression(other), self)

    def __pow__(self, other):
        return Pow(self, _ensure_expression(other))

    def __rpow__(self, other):
        return Pow(_ensure_expression(other), self)

    def __truediv__(self, other):
        return Mul(self, Pow(_ensure_expression(other), Integer(-1)))

    def __rtruediv__(self, other):
        return Mul(_ensure_expression(other), Pow(self, Integer(-1)))


def _ensure_expression(obj) -> Expression:
    """Convert Python objects to Expression objects."""
    if isinstance(obj, Expression):
        return obj
    elif isinstance(obj, (int, float)):
        return Float(obj) if isinstance(obj, float) else Integer(obj)
    else:
        raise TypeError(f"Cannot convert {type(obj)} to Expression")


class Symbol(Expression):
    """A symbolic variable."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        # Handle subscripts for LaTeX
        if '_' in self.name:
            base, sub = self.name.split('_', 1)
            return f"{base}_{{{sub}}}"
        return self.name

    def free_symbols(self) -> Set[str]:
        return {self.name}

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        return subs.get(self.name, self)

    def compile(self) -> Callable[..., Any]:
        def func(**kwargs):
            return kwargs[self.name]
        return func

    def __eq__(self, other):
        return isinstance(other, Symbol) and self.name == other.name

    def __hash__(self):
        return hash(self.name)


class Integer(Expression):
    """An integer constant."""

    def __init__(self, value: int):
        self.value = value

    def __repr__(self) -> str:
        return str(self.value)

    def free_symbols(self) -> Set[str]:
        return set()

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        return self

    def compile(self) -> Callable[..., Any]:
        def func(**kwargs):
            return self.value
        return func


class Float(Expression):
    """A floating-point constant."""

    def __init__(self, value: float):
        self.value = value

    def __repr__(self) -> str:
        return str(self.value)

    def free_symbols(self) -> Set[str]:
        return set()

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        return self

    def compile(self) -> Callable[..., Any]:
        def func(**kwargs):
            return self.value
        return func


class Add(Expression):
    """Addition of two expressions."""

    def __init__(self, left: Expression, right: Expression):
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"({self.left} + {self.right})"

    def free_symbols(self) -> Set[str]:
        return self.left.free_symbols() | self.right.free_symbols()

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        return Add(self.left.substitute(subs), self.right.substitute(subs))

    def compile(self) -> Callable[..., Any]:
        left_func = self.left.compile()
        right_func = self.right.compile()

        def func(**kwargs):
            return left_func(**kwargs) + right_func(**kwargs)
        return func


class Mul(Expression):
    """Multiplication of two expressions."""

    def __init__(self, left: Expression, right: Expression):
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        # Handle parentheses for addition terms
        left_str = str(self.left)
        right_str = str(self.right)

        if isinstance(self.left, Add):
            left_str = f"({left_str})"
        if isinstance(self.right, Add):
            right_str = f"({right_str})"

        return f"{left_str} \\cdot {right_str}"

    def free_symbols(self) -> Set[str]:
        return self.left.free_symbols() | self.right.free_symbols()

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        return Mul(self.left.substitute(subs), self.right.substitute(subs))

    def compile(self) -> Callable[..., Any]:
        left_func = self.left.compile()
        right_func = self.right.compile()

        def func(**kwargs):
            return left_func(**kwargs) * right_func(**kwargs)
        return func


class Pow(Expression):
    """Power of two expressions."""

    def __init__(self, base: Expression, exp: Expression):
        self.base = base
        self.exp = exp

    def __repr__(self) -> str:
        base_str = str(self.base)
        if isinstance(self.base, (Add, Mul)):
            base_str = f"({base_str})"

        exp_str = str(self.exp)
        return f"{base_str}^{{{exp_str}}}"

    def free_symbols(self) -> Set[str]:
        return self.base.free_symbols() | self.exp.free_symbols()

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        return Pow(self.base.substitute(subs), self.exp.substitute(subs))

    def compile(self) -> Callable[..., Any]:
        base_func = self.base.compile()
        exp_func = self.exp.compile()

        def func(**kwargs):
            import jax.numpy as jnp
            return jnp.power(base_func(**kwargs), exp_func(**kwargs))
        return func


class Function(Expression):
    """A function call."""

    def __init__(self, name: str, *args: Expression):
        self.name = name
        self.args = args

    def __repr__(self) -> str:
        if self.name == 'tanh':
            if len(self.args) == 1:
                return f"\\tanh({self.args[0]})"
        elif self.name == 'sin':
            if len(self.args) == 1:
                return f"\\sin({self.args[0]})"
        elif self.name == 'cos':
            if len(self.args) == 1:
                return f"\\cos({self.args[0]})"
        elif self.name == 'exp':
            if len(self.args) == 1:
                return f"\\exp({self.args[0]})"
        elif self.name == 'log':
            if len(self.args) == 1:
                return f"\\log({self.args[0]})"
        elif self.name == 'relu':
            if len(self.args) == 1:
                return f"\\text{{relu}}({self.args[0]})"
        elif self.name == 'matmul':
            if len(self.args) == 2:
                return f"({self.args[0]} @ {self.args[1]})"

        args_str = ', '.join(str(arg) for arg in self.args)
        return f"{self.name}({args_str})"

    def free_symbols(self) -> Set[str]:
        symbols = set()
        for arg in self.args:
            symbols |= arg.free_symbols()
        return symbols

    def substitute(self, subs: Dict[str, Expression]) -> Expression:
        new_args = [arg.substitute(subs) for arg in self.args]
        return Function(self.name, *new_args)

    def compile(self) -> Callable[..., Any]:
        arg_funcs = [arg.compile() for arg in self.args]

        def func(**kwargs):
            import jax.numpy as jnp
            arg_values = [arg_func(**kwargs) for arg_func in arg_funcs]

            if self.name == 'tanh':
                return jnp.tanh(arg_values[0])
            elif self.name == 'sin':
                return jnp.sin(arg_values[0])
            elif self.name == 'cos':
                return jnp.cos(arg_values[0])
            elif self.name == 'exp':
                return jnp.exp(arg_values[0])
            elif self.name == 'log':
                return jnp.log(arg_values[0])
            elif self.name == 'relu':
                return jnp.maximum(0.0, arg_values[0])
            elif self.name == 'matmul':
                return jnp.matmul(arg_values[0], arg_values[1])
            else:
                raise ValueError(f"Unknown function: {self.name}")

        return func


# Convenience functions for common mathematical operations
def tanh(x: Expression) -> Function:
    """Hyperbolic tangent function."""
    return Function('tanh', x)

def sin(x: Expression) -> Function:
    """Sine function."""
    return Function('sin', x)

def cos(x: Expression) -> Function:
    """Cosine function."""
    return Function('cos', x)

def exp(x: Expression) -> Function:
    """Exponential function."""
    return Function('exp', x)

def log(x: Expression) -> Function:
    """Natural logarithm function."""
    return Function('log', x)

def relu(x: Expression) -> Function:
    """ReLU activation function."""
    return Function('relu', x)

def matmul(a: Expression, b: Expression) -> Function:
    """Matrix multiplication."""
    return Function('matmul', a, b)


@dataclass
class Variable:
    """User-defined variable with LaTeX representation."""

    name: str
    shape: tuple = ()
    init_method: str = "zeros"
    init_scale: float = 1.0

    def symbol(self) -> Symbol:
        """Get the symbolic representation."""
        return Symbol(self.name)

    def __repr__(self) -> str:
        return str(self.symbol())


@dataclass
class Parameter:
    """User-defined parameter with LaTeX representation."""

    name: str
    shape: tuple = ()
    init_method: str = "normal"
    init_scale: float = 0.1

    def symbol(self) -> Symbol:
        """Get the symbolic representation."""
        return Symbol(self.name)

    def __repr__(self) -> str:
        return str(self.symbol())


def Scalar(name: str, init_method: str = "zeros", init_scale: float = 1.0) -> Variable:
    """Create a scalar variable."""
    return Variable(name, (), init_method, init_scale)


def Vector(name: str, dim: int, init_method: str = "zeros", init_scale: float = 1.0) -> Variable:
    """Create a vector variable."""
    return Variable(name, (dim,), init_method, init_scale)


def Matrix(name: str, rows: int, cols: int, init_method: str = "normal", init_scale: float = 0.1) -> Variable:
    """Create a matrix variable."""
    return Variable(name, (rows, cols), init_method, init_scale)