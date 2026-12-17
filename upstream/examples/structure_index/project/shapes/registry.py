"""Shapes by name."""

REGISTRY = {}


def register(name, factory):
    REGISTRY[name] = factory
    return factory


def create(name, *args):
    return REGISTRY[name](*args)
