"""
Shared type aliases for the geometry package.

NumPy array aliases come from the shared ``array_type`` package. Shape
constraints are enforced at runtime in dataclass validators and described in
class docstrings.
"""

type NumericScalar = int | float
