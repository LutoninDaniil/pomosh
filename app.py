# -*- coding: utf-8 -*-
"""
app.py — Streamlit-дашборд для инференса модели и анализа данных
(структура повторяет web.py из РГР «Разработка Web-приложения для инференса ML»).

Запуск из корня репозитория:   streamlit run app.py
Перед первым запуском:         python train_and_save.py  (создаст models/best_pipeline.joblib)
"""
import json
import os
import sys

# Модель ссылается на features.py — гарантируем, что папка с app.py видна при загрузке pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split

# Настройка страницы (как в РГР)
st.set_page_config(page_title='Portal: мина или камень?', layout='wide')

RANDOM_STATE = 42
DATA_PATH = 'data/portal_sonar.csv'
MODEL_PATH = 'models/best_pipeline.joblib'
META_PATH = 'models/model_meta.json'


# ---------- Кэширование (как в РГР: @st.cache_resource / @st.cache_data) ----------
@st.cache_resource
def load_pipeline():
    """Модель грузится один раз за сессию. Весь препроцессинг — внутри конвейера."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


df = load_dataset()
pipeline = load_pipeline()
meta = json.load(open(META_PATH, encoding='utf-8')) if os.path.exists(META_PATH) else {}

# ---------- Навигация (как в РГР — radio в сайдбаре) ----------
st.sidebar.title('Навигация')
page = st.sidebar.radio('Выберите страницу:', [
    '1. О разработчике',
    '2. О наборе данных',
    '3. EDA: визуализация',
    '4. Прогнозы (инференс)',
])

# ======================================================================
if page.startswith('1.'):
    st.title('Информация о разработчике')
    st.markdown('---')
    col1, col2 = st.columns([1, 2])
    with col1:
        if os.path.exists('assets/aperture.jpg'):
            st.image('assets/aperture.jpg', width=220)
        else:
            st.markdown('*(здесь может быть ваше фото)*')
    with col2:
        st.subheader('Карточка студента')
        st.markdown("""
        * **ФИО:** Лутонин Даниил Михайлович
        * **Группа:** МО-241
        * **Дисциплина:** Машинное обучение и большие данные
        * **Датасет:** Portal (вариант №12)
        """)
    st.markdown('---')
    st.markdown("""
    **Что делает приложение:** отличает маскировочные мины от камней по сонарному
    профилю (60 частотных диапазонов). Модель — SVM в конвейере с заполнением
    пропусков, шкалированием и генерацией признаков. Всё как в лабораторных
    работах репозитория `labs/`.
    """)

# ======================================================================
elif page.startswith('2.'):
    st.title('О наборе данных')
    st.markdown('---')
    st.subheader('1. Предметная область')
    st.write("""
    **Вселенная Portal (Aperture Science).** После «небольшого инцидента» порталы
    открылись на военные склады с маскировочными минами, неотличимыми от камней.
    Сонар посылает chirp-сигнал (частота растёт во время передачи), эхо разбивается
    на **60 частотных диапазонов**, для каждого считается энергия отражения —
    это и есть числовой профиль объекта.
    """)
    st.subheader('2. Описание признаков')
    st.markdown("""
    * `Attribute1` … `Attribute60` — энергия отражения в i-м частотном диапазоне (вещественные).
    * `class` — целевой признак: **мина** (111) / **камень** (97). Всего 208 объектов.
    """)
    st.subheader('3. Особенности предобработки (итоги лабораторных)')
    st.markdown("""
    * **Пропуски**: 81 шт. в `Attribute16–18` (по 13%) → заполняет `KNNImputer(5)` внутри конвейера.
    * **Диспропорция масштабов**: std признаков различается на порядки → `StandardScaler`.
    * **Выбросы/аномалии**: «странные» объекты — ценные граничные случаи, почти не удаляли (ЛР3).
    * **Новые признаки**: суммы энергий по диапазонам частот, форма спектра, std профиля (ЛР4) —
      считаются функцией `add_features` внутри конвейера.
    * **Модель**: `SVC(RBF)` с гиперпараметрами от Optuna (ЛР5).
    """)
    if df is not None:
        st.markdown('---')
        st.subheader('Первые строки данных')
        st.dataframe(df.head())
        st.write(f'Размер: {df.shape[0]} строк × {df.shape[1]} колонок; пропусков: {int(df.isna().sum().sum())}')

# ======================================================================
elif page.startswith('3.'):
    st.title('EDA: визуализация зависимостей')
    st.markdown('---')
    if df is None:
        st.error(f'Файл {DATA_PATH} не найден!')
    else:
        st.subheader('4 вкладки анализа (matplotlib / seaborn)')
        tab1, tab2, tab3, tab4 = st.tabs([
            'Баланс классов', 'Распределение признака', 'Корреляции', 'Выбросы (IQR)',
        ])

        with tab1:
            st.markdown('#### Баланс целевой переменной')
            vc = df['class'].value_counts()
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.bar(vc.index, vc.values, color=['#E06810', '#1E88C7'])
            ax.set_ylabel('Количество')
            st.pyplot(fig)
            st.write('Классы почти сбалансированы (53% / 47%) — можно смотреть accuracy, но главная метрика F1.')

        with tab2:
            st.markdown('#### Распределение признака по классам')
            col = st.selectbox('Признак:', [c for c in df.columns if c.startswith('Attribute')][:15])
            fig, ax = plt.subplots(figsize=(7, 3.5))
            sns.kdeplot(data=df, x=col, hue='class', common_norm=False, fill=True, ax=ax)
            st.pyplot(fig)
            st.write('Если распределения мин и камней сдвинуты — признак «различает» классы.')

        with tab3:
            st.markdown('#### Корреляционная матрица (топ-15 признаков)')
            d = df.copy()
            d['y'] = (d['class'] == 'мина').astype(int)
            top = d.corr(numeric_only=True)['y'].drop('y').abs().sort_values(ascending=False).head(15).index
            fig, ax = plt.subplots(figsize=(8, 6.5))
            sns.heatmap(d[list(top) + ['y']].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
            st.pyplot(fig)
            st.write('Тёплые клетки к `y` — признаки, полезные для модели.')

        with tab4:
            st.markdown('#### Ящик с усами и границы 1.5×IQR')
            col = st.selectbox('Признак для boxplot:', ['Attribute40', 'Attribute1', 'Attribute11', 'Attribute49'])
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            fig, ax = plt.subplots(figsize=(8, 2.8))
            ax.boxplot(df[col].dropna(), vert=False, patch_artist=True,
                       boxprops=dict(facecolor='#9AC8E8'))
            ax.axvline(lo, color='red', ls='--', label=f'границы IQR: {lo:.1f} / {hi:.1f}')
            ax.axvline(hi, color='red', ls='--')
            ax.legend()
            st.pyplot(fig)
            n_out = int(((df[col] < lo) | (df[col] > hi)).sum())
            st.write(f'IQR-выбросов по {col}: **{n_out}** из {df[col].notna().sum()} — удалять только с обоснованием (см. ЛР3).')

# ======================================================================
elif page.startswith('4.'):
    st.title('Прогнозы: инференс модели')
    st.markdown('---')

    if pipeline is None:
        st.error(f'Модель {MODEL_PATH} не найдена. Сначала запусти: `python train_and_save.py`')
        st.stop()

    if meta:
        st.success(f"Модель загружена: {meta.get('model', '')}. "
                   f"CV F1 = {meta.get('cv_f1', '—')}, test F1 = {meta.get('test_f1', '—')}, "
                   f"ROC-AUC = {meta.get('test_roc_auc', '—')}")

    threshold = st.slider('Порог решения «мина» (пропустить мину дороже ложной тревоги → можно ниже 0.5):',
                          0.0, 1.0, 0.5, 0.05)

    mode = st.radio('Режим инференса:', ['Объект из тестовой выборки', 'Пакетная обработка (CSV)'])

    if mode.startswith('Объект'):
        X = df.drop(columns=['class'])
        y = (df['class'] == 'мина').astype(int)
        _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        idx = st.selectbox('Выберите объект (модель его не видела при обучении):', X_te.index.tolist())
        obj = X_te.loc[[idx]]
        proba = float(pipeline.predict_proba(obj)[0, 1])
        verdict = 'МИНА — отправить сапёра!' if proba > threshold else 'камень — можно пройти'
        truth = 'мина' if y_te.loc[idx] == 1 else 'камень'
        col1, col2, col3 = st.columns(3)
        col1.metric('Вероятность «мина»', f'{proba:.3f}')
        col2.metric('Решение модели', verdict)
        col3.metric('На самом деле', truth)
        if (proba > threshold) == (y_te.loc[idx] == 1):
            st.success('Модель права.')
        else:
            st.error('Модель ошиблась — это и есть цена ошибки.')
        st.markdown('Значения профиля объекта:')
        st.dataframe(obj.T.rename(columns={idx: 'значение'}))

    else:
        st.markdown('#### Загрузите CSV с колонками Attribute1…Attribute60:')
        uploaded = st.file_uploader('Файл .csv для массового расчёта:', type=['csv'])
        if uploaded is not None:
            batch = pd.read_csv(uploaded)
            st.write('Исходный файл (первые строки):')
            st.dataframe(batch.head())
            required = [c for c in df.columns if c.startswith('Attribute')]
            if all(c in batch.columns for c in required):
                proba = pipeline.predict_proba(batch[required])[:, 1]
                result = batch.copy()
                result['prob_мина'] = proba.round(3)
                result['предсказание'] = np.where(proba > threshold, 'мина', 'камень')
                st.success(f'Готово: {len(result)} объектов, мин обнаружено: {(proba > threshold).sum()}')
                st.dataframe(result)
                st.download_button('Скачать результат (CSV)',
                                   result.to_csv(index=False).encode('utf-8'),
                                   file_name='predictions.csv', mime='text/csv')
            else:
                st.error(f'Ошибка валидации: нужны столбцы {required[:3]}…(всего 60). '
                         f'Не хватает: {[c for c in required if c not in batch.columns][:5]}')

st.sidebar.markdown('---')
st.sidebar.caption('Демо-экзамен ML · Portal (вариант №12) · Лутонин Д., МО-241')
