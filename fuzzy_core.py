"""M1: точная max-min совместимость треугольных нечётких чисел.

Вычисляет возможность соответствия нечёткого входа терму правила.
Не является мерой необходимости или вероятностью.
"""
from math import isfinite
from typing import Sequence, Tuple


def _validate_tri(tri: Sequence[float]) -> Tuple[float, float, float]:
    """Проверить нормальное треугольное нечёткое число на [0, 1]."""
    if len(tri) != 3:
        raise ValueError("Tri must contain exactly three coordinates")
    a, b, c = map(float, tri)
    if not all(map(isfinite, (a, b, c))) or not 0 <= a <= b <= c <= 1:
        raise ValueError("Tri must satisfy 0 <= a <= b <= c <= 1")
    return a, b, c


def triangular_overlap(first: Sequence[float], second: Sequence[float]) -> float:
    """sup_x min(mu_first(x), mu_second(x)), без дискретизации.

    Если пики совпадают, максимум равен 1. Иначе он достигается
    между пиками, где пересекаются нисходящая сторона левого
    треугольника и восходящая сторона правого. Эквивалентно
    максимальному alpha, для которого alpha-сечения пересекаются.

    Поддерживает плечевые термы и вырожденные числа (a == b == c).
    """
    left, right = _validate_tri(first), _validate_tri(second)
    if left[1] == right[1]:
        return 1.0
    if left[1] > right[1]:
        left, right = right, left
    _, b, c = left
    d, e, _ = right
    width = (c - b) + (e - d)
    if width == 0.0:
        return 0.0
    return max(0.0, min(1.0, (c - d) / width))
