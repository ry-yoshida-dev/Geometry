from typing import cast

import numpy as np
from array_type import NumericArray


class IntegerWidener:
    """
    Widens integer NumPy arrays so that arithmetic on coordinates does not wrap around.

    Everything else, such as floating-point arrays, tensors and Python numbers, is returned as given.
    """

    @staticmethod
    def for_sum[ValueT](value: ValueT, other: object = 0) -> ValueT:
        """
        Prepare an operand of a sum, a difference or a scaling.

        Parameters
        ----------
        value : ValueT
            Any operand.
        other : object, default 0
            The other operand. With a floating-point NumPy operand the result cannot wrap around, and ``value`` is
            returned as given to keep the dtype that NumPy chooses.

        Returns
        -------
        ValueT
            ``value`` itself, or a copy in a signed type of at least 32 bits (float64 for uint64). int32 and int64
            are kept, since coordinates do not come near their limits.
        """
        if isinstance(other, (np.ndarray, np.generic)):
            dtype = cast(NumericArray, other).dtype
            if dtype.kind == "f":
                return value
        return IntegerWidener._promoted(value, np.dtype(np.int32))

    @staticmethod
    def for_product[ValueT](value: ValueT) -> ValueT:
        """
        Prepare a factor of a product of two coordinates, such as an area or a dot product.

        Parameters
        ----------
        value : ValueT
            Any operand.

        Returns
        -------
        ValueT
            ``value`` itself, or a copy in int64 (float64 for uint64).
        """
        return IntegerWidener._promoted(value, np.dtype(np.int64))

    @staticmethod
    def _promoted[ValueT](value: ValueT, minimum: np.dtype[np.signedinteger]) -> ValueT:
        operand: object = value
        if isinstance(operand, np.ndarray):
            array = cast(NumericArray, operand)
            if array.dtype.kind in "iu":
                promoted = np.promote_types(array.dtype, minimum)
                return cast(ValueT, array.astype(promoted, copy=False))
        return value
