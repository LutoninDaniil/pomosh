# -*- coding: utf-8 -*-
"""
features.py — генерация новых признаков для датасета Portal (сонар).

Зачем отдельный файл: функция признаков должна быть ОДНА на весь проект.
Её используют и train_and_save.py (обучение), и app.py (инференс) —
и она же зашита в Pipeline через FunctionTransformer, поэтому
на инференсе невозможно «забыть» посчитать признаки.
"""
import pandas as pd


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Добавляет физически осмысленные признаки к сырым 60 полосам сонара.

    Металл (мина) отражает «звонко» в высоких частотах, камень — шероховато.
    Поэтому считаем суммы энергий по диапазонам, форму спектра и перепады.
    Функция должна получать колонки Attribute1..Attribute60.
    """
    d = d.copy()
    bands = [c for c in d.columns if c.startswith('Attribute')]
    if len(bands) != 60:
        raise ValueError(f'Ожидаю 60 колонок Attribute*, получил {len(bands)}')
    low, mid, high = bands[:20], bands[20:40], bands[40:]

    d['sum_low'] = d[low].sum(axis=1)                  # энергия нижних частот
    d['sum_mid'] = d[mid].sum(axis=1)                  # энергия средних частот
    d['sum_high'] = d[high].sum(axis=1)                # «звон металла»
    d['ratio_high_low'] = d['sum_high'] / (d['sum_low'] + 1e-9)  # форма спектра
    d['std_profile'] = d[bands].std(axis=1)            # «размазанность» профиля
    diffs = d[bands].diff(axis=1).iloc[:, 1:]
    d['mean_abs_diff'] = diffs.abs().mean(axis=1)      # сила перепадов между полосами
    return d


if __name__ == '__main__':
    # Самопроверка: запусти файл и убедись, что всё работает
    df = pd.read_csv('data/portal_sonar.csv')
    X, y = df.drop(columns=['class']), df['class']
    X_new = add_features(X)
    print('Было признаков:', X.shape[1], '→ стало:', X_new.shape[1])
    print('Новые:', [c for c in X_new.columns if not c.startswith('Attribute')])
