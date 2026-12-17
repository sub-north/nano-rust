"""A small command that reports one shape."""
from shapes import Circle, create
from shapes.render import render


def main():
    first = Circle(2)
    second = create("square", 3)
    print(render(first))
    print(second.describe())


if __name__ == "__main__":
    main()
