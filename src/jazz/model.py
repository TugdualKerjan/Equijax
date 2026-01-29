from typing import List, Tuple
import equinox as eqx

from jazz.factor import Factor
from jazz.types import State, InputState


# A simple placeholder for where the shared weights will go
class SharedNode:
    def __repr__(self):
        return "SharedNode"


class FactorGraph(eqx.Module):
    # 1. Real fields! No wrappers.
    input: InputState
    output: State
    factors: List[Factor]

    # 2. Static Wiring Instructions (Metadata)
    # These tell JAX how to re-assemble the graph during __call__
    _source_paths: List[Tuple] = eqx.field(static=True)
    _dest_paths: List[Tuple] = eqx.field(static=True)

    def __init__(
        self,
        factors: List[Factor],
        input: InputState,
        output: State,
    ):
        # --- A. Setup the Transient Bundle ---
        # We temporarily group them to calculate wiring paths.
        # Order is Critical: Input(0) and Output(1) are first so they become Sources.
        bundle = (input, output, factors)

        # --- B. Build Registry ---
        # Map object_id -> list of paths in the bundle
        registry = {}

        # Scan Input (0)
        registry.setdefault(id(input), []).append((0,))
        # Scan Output (1)
        registry.setdefault(id(output), []).append((1,))
        # Scan Factors (2)
        for i, f in enumerate(factors):
            for attr in ["input_layer", "output_layer"]:
                layer = getattr(f, attr)
                registry.setdefault(id(layer), []).append((2, i, attr))

        # --- C. Calculate Wiring Paths ---
        source_paths = []
        dest_paths = []

        for locations in registry.values():
            if len(locations) > 1:
                # First occurrence is the Source (Canonical Copy)
                src = locations[0]
                # All others are Destinations (Placeholders)
                dsts = locations[1:]

                for dst in dsts:
                    source_paths.append(src)
                    dest_paths.append(dst)

        # Save paths as static metadata
        self._source_paths = source_paths
        self._dest_paths = dest_paths

        # --- D. Install Placeholders ---
        # We replace the "Destination" spots in the factors with SharedNode
        # so we don't store duplicate weights.

        def where(b):
            return [self._navigate(b, p) for p in dest_paths]

        # Create a bundle where duplicates are erased
        bundle_with_placeholders = eqx.tree_at(
            where, bundle, replace_fn=lambda _: SharedNode()
        )

        # --- E. Assign to Fields ---
        # Unpack the bundle into the class fields.
        # self.input/output remain real objects.
        # self.factors now contains SharedNodes.
        self.input = bundle_with_placeholders[0]
        self.output = bundle_with_placeholders[1]
        self.factors = bundle_with_placeholders[2]

    def __call__(self):
        # 1. Re-create the view of the data
        current_bundle = (self.input, self.output, self.factors)

        # 2. Define Wiring Functions based on stored paths
        def where(b):
            return [self._navigate(b, p) for p in self._dest_paths]

        def get(b):
            return [self._navigate(b, p) for p in self._source_paths]

        # 3. Re-assemble!
        # Copy values from Sources (input/output) to Destinations (factors)
        final_bundle = eqx.tree_at(where, current_bundle, get(current_bundle))

        # 4. Extract fully wired factors
        _, _, wired_factors = final_bundle

        # 5. Execute
        total = 0.0
        for factor in wired_factors:
            total = total + factor()

        return total

    # --- Helpers ---

    @staticmethod
    def _navigate(root, path):
        """Navigates the (input, output, factors) tuple using a path."""
        obj = root[path[0]]  # Select tuple section
        if len(path) > 1:
            # Dive into factors list: path[1]=index, path[2]=attr
            obj = getattr(obj[path[1]], path[2])
        return obj
