from shapes import Circle, Square, create
from shapes.render import render


def test_area():
    assert round(Circle(1).area(), 2) == 3.14
    assert Square(2).area() == 4


def test_registry():
    assert create("circle", 1).name == "circle"


def test_render():
    assert "square" in render(Square(2))
