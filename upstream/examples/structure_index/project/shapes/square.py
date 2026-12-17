"""A square."""
from .base import Shape
from .units import to_metres


class Square(Shape):
    def __init__(self, side):
        super().__init__("square")
        self.side = to_metres(side)

    def area(self):
        return self.side ** 2
