"""The base class every shape extends."""


class Shape:
    """A named shape with an area."""

    def __init__(self, name):
        self.name = name

    def area(self):
        raise NotImplementedError

    def describe(self):
        return "%s with area %.2f" % (self.name, self.area())
