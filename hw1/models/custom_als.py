"""Пятая модель: ALS с изменённым целевым сигналом предпочтения."""

from .implicit_als import ImplicitALS


class CustomALS(ImplicitALS):
    """Использую тот же ALS и confidence, но другой p_ui.

    Матрицу targets строит pipeline только по обучающей истории.
    В эксперименте в ней сочетаются повторные покупки и их давность.
    Например, положительный target может быть меньше единицы, а у базового
    iALS каждая наблюдаемая пара имеет target = 1. Это изменение целевой
    переменной, а не только весов confidence или гиперпараметров.
    """

    def fit(self, X, targets=None):
        if targets is None:
            raise ValueError("Для CustomALS требуется обучающая матрица targets")
        return super().fit(X, targets=targets)
