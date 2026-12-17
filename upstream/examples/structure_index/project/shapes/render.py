"""Rendering imports its drawing code only when it is used."""
from .base import Shape


def render(shape: Shape):
    from .draw import draw_text

    return draw_text(shape.describe())
