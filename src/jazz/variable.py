import jax
import equinox as eqx

# class Variable(ABC):
#     def __init__(self, size: tuple[int, ...]):
#         self.size = size

#     def init_state(self):
#         """Initialize the state of the variable."""
#         return jax.numpy.zeros(self.size)

#     def __lt__(self, other):
#         if not isinstance(other, Variable):
#             return NotImplemented
#         return id(self) < id(other)

#     def __le__(self, other):
#         if not isinstance(other, Variable):
#             return NotImplemented
#         return id(self) <= id(other)

#     def __gt__(self, other):
#         if not isinstance(other, Variable):
#             return NotImplemented
#         return id(self) > id(other)

#     def __ge__(self, other):
#         if not isinstance(other, Variable):
#             return NotImplemented
#         return id(self) >= id(other)

#     def __eq__(self, other):
#         if not isinstance(other, Variable):
#             return NotImplemented
#         return id(self) == id(other)

#     def __hash__(self):
#         return hash(id(self))

# class Layer(Variable):
#     pass

# class Parameter(Variable):
#     pass


class Layer(eqx.Module):
    layer: jax.Array
