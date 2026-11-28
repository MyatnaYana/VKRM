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

# M2: упорядочивание нечётких чисел по теории возможностей.
def _as_tri(value) -> Tuple[float, float, float]:
    """Чёткий порог — вырожденное число, а не искусственный интервал."""
    if isinstance(value, (int, float)):
        value = (value, value, value)
    return _validate_tri(value)


def _possibility_ge(x: Tuple[float, float, float],
                    y: Tuple[float, float, float]) -> float:
    """sup_{u >= v} min(mu_X(u), mu_Y(v))."""
    _, b, c = x
    d, e, _ = y
    if b >= e:
        return 1.0
    width = (c - b) + (e - d)
    if width == 0.0:
        return 0.0
    return max(0.0, min(1.0, (c - d) / width))


def _possibility_lt(x: Tuple[float, float, float],
                    y: Tuple[float, float, float]) -> float:
    """sup_{u < v} min(mu_X(u), mu_Y(v)); строгое дополнение >=."""
    a, b, _ = x
    _, e, f = y
    if b < e:
        return 1.0
    if b == e:
        return 1.0 if a < b or f > e else 0.0
    width = (b - a) + (f - e)
    if width == 0.0:
        return 0.0
    return max(0.0, min(1.0, (f - a) / width))


def fuzzy_compare(first, second, operator: str) -> Tuple[float, float]:
    """Вернуть (возможность, необходимость) для >= или <=.

    Совместная возможность пары задаётся min(mu_X, mu_Y).
    N(X >= Y) = 1 - Pi(X < Y). Для <= меняем аргументы местами.
    Это не вероятности. Поддерживаются числа и тройки на [0, 1].
    """
    x, y = _as_tri(first), _as_tri(second)
    if operator == "le":
        x, y = y, x
    elif operator != "ge":
        raise ValueError("operator must be 'ge' or 'le'")
    return _possibility_ge(x, y), 1.0 - _possibility_lt(x, y)
