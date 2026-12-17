"""Registers the built-in shapes when it is imported."""
from ..circle import Circle
from ..registry import register
from ..square import Square

register("circle", Circle)
register("square", Square)
