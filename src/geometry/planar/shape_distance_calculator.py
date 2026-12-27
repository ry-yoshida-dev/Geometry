from .line import Line2D
from .point import Point2D, Points2D


class ShapeDistanceCalculator:
    """
    Calculates the distance between 2D shapes.
    """

    @staticmethod
    def measure_distance(
        input1: Line2D | Point2D | Points2D, input2: Line2D | Point2D | Points2D
    ) -> float:
        """
        Measure the distance between two input shapes.

        Parameters
        ----------
        input1: Line2D | Point2D | Points2D
            The first input shape.
        input2: Line2D | Point2D | Points2D
            The second input shape.

        Returns
        -------
        float: The distance between the two input shapes.
        """
        return input1.shapely.distance(input2.shapely)
