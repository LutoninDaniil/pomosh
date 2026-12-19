# ШПАРГАЛКА НА ДЕМО-ЭКЗАМЕН (WorldSkills: EDA → обучение → инференс)

> Распечатай или открой первой. Ты это уже делал шесть раз в `labs/` — экзамен отличается
> только датасетом. Дыши. План ниже.

---

## Правило №0

1. **Паника съедает время, план возвращает.** Открой этот файл, иди по разделам сверху вниз.
2. **Сначала смотри данные, потом код.** 5 минут на `df.info()` экономят 30 минут исправлений.
3. **Работающий простой вариант лучше сломанного красивого.** Не успеваешь — упрощай (меньше моделей, меньше графиков), но доводи каждый этап до конца.
4. **Каждый этап заканчивай видимым результатом** (таблица/график/печать) — это и есть то, что проверяют.

## План экзамена (порядок не менять!)

| № | Этап | Время | Что показать |
|---|---|---|---|
| 1 | Загрузка + `info/describe` | 10 мин | таблица, типы, пропуски |
| 2 | EDA: баланс таргета, гистограммы, корреляции, boxplot | 20 мин | 4–6 графиков + выводы |
| 3 | Пропуски + кодирование | 15 мин | заполнено, таргет → числа |
| 4 | Выбросы/аномалии (если требуют) | 10 мин | boxplot с IQR-границами, iForest |
| 5 | Split + baseline (Dummy) | 5 мин | метрика-точка отсчёта |
| 6 | Обучение 3+ моделей (CV) | 20 мин | таблица CV-метрик |
| 7 | Optuna для 1–2 лучших | 15 мин | лучшие параметры |
| 8 | Финал: test-метрики + матрица ошибок | 10 мин | F1/accuracy + heatmap |
| 9 | Сериализация joblib + инференс (+ Streamlit если требуют) | 20 мин | predict на новых данных |

**Резервируй 15 минут в конце на проверку чеклиста (внизу файла).**

---

## 1. Загрузка и первый взгляд

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_STATE = 42

df = pd.read_csv('data.csv')       # .xlsx: pd.read_excel('data.xlsx')
print(df.shape)                    # (строки, колонки)
df.head()
df.info()                          # типы + где пропуски (non-null < строк)
df.describe()                      # статистики: mean/std/min/max
df.describe(include='object')      # по текстовым колонкам
```

**Сразу реши и запиши в markdown-ячейке:** что объект, что таргет, какая задача
(классификация/регрессия), какие колонки мусор (id, имена…).

## 2. EDA — минимум 4 графика

```python
# (а) баланс классов — ОБЯЗАТЕЛЬНО
df['target'].value_counts()        # + df['target'].value_counts(normalize=True)
df['target'].value_counts().plot(kind='bar'); plt.show()

# (б) пропуски
df.isna().sum()[lambda s: s > 0]   # где и сколько
import missingno as msno; msno.matrix(df); plt.show()

# (в) распределения признаков
df.hist(bins=25, figsize=(14, 10)); plt.show()     # все сразу
sns.kdeplot(data=df, x='признак', hue='target', fill=True); plt.show()  # признак vs класс

# (г) корреляции
num = df.select_dtypes('number')
sns.heatmap(num.corr(), annot=True, fmt='.2f', cmap='coolwarm'); plt.show()

# (д) выбросы
sns.boxplot(x=df['признак']); plt.show()
```

**Вывод после каждого графика — 1 фраза в markdown.** «Классы сбалансированы 53/47», «пропуски только в X», «признак A различает классы» — эксперты это читают.

## 3. Пропуски и кодирование

```python
# Пропуски: числовые → медиана/КNN, категориальные → мода
from sklearn.impute import SimpleImputer, KNNImputer

df['num_col'] = df['num_col'].fillna(df['num_col'].median())   # быстро
df['cat_col'] = df['cat_col'].fillna(df['cat_col'].mode()[0])
# Сильнее (если признаки коррелируют): KNNImputer внутри Pipeline (см. п.6)

# Кодирование
df = pd.get_dummies(df, columns=['cat_col'])          # One-Hot для номинальных
df['ord'] = df['ord'].map({'маленький': 0, 'средний': 1, 'большой': 2})  # порядковые
y = df['target'].map({'камень': 0, 'мина': 1})        # бинарный таргет
X = df.drop(columns=['target'])
```

## 4. Выбросы и аномалии (если в задании)

```python
# IQR: границы [Q1 - 1.5*IQR; Q3 + 1.5*IQR]
q1, q3 = df['col'].quantile([.25, .75]); iqr = q3 - q1
lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
out = df[(df['col'] < lo) | (df['col'] > hi)]

# Аномалии
from pyod.models.iforest import IForest
from sklearn.decomposition import PCA
iso = IForest(contamination=0.05, random_state=42).fit(X_filled)
P = PCA(n_components=2).fit_transform(X_filled)      # визуализация
plt.scatter(P[:,0], P[:,1], c=iso.labels_); plt.show()
```

**Всегда скажи, почему удаляешь/не удаляешь.** «Экстремальные значения соответствуют реальному классу — оставил, удалил только сбои».

## 5. Split + baseline

```python
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)   # stratify только для классификации

base = DummyClassifier(strategy='stratified', random_state=42).fit(X_train, y_train)
print('baseline F1:', f1_score(y_test, base.predict(X_test)))   # точка отсчёта
```

## 6. Обучение: Pipeline + кросс-валидация

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from catboost import CatBoostClassifier

def make_pipe(model):
    return Pipeline([('imp', KNNImputer(n_neighbors=5)),
                     ('sc', StandardScaler()),
                     ('model', model)])

models = {
    'LogReg': LogisticRegression(max_iter=2000),
    'SVM':    SVC(probability=True),
    'RF':     RandomForestClassifier(n_estimators=200, random_state=42),
    'CatBoost': CatBoostClassifier(verbose=False, random_state=42),
}
for name, m in models.items():
    sc = cross_val_score(make_pipe(m), X_train, y_train, cv=5, scoring='f1')
    print(f'{name:10s} F1 = {sc.mean():.3f} ± {sc.std():.3f}')
```

**Почему Pipeline:** заполнение и шкалирование учатся только на train-фолдах (нет утечки), и их невозможно забыть на инференсе.

## 7. Optuna (для 1–2 лучших моделей)

```python
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {'C': trial.suggest_float('C', 0.01, 100, log=True),
              'gamma': trial.suggest_float('gamma', 1e-4, 10, log=True)}
    return cross_val_score(make_pipe(SVC(**params)), X_train, y_train,
                           cv=5, scoring='f1').mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)
print(study.best_params, study.best_value)
```

## 8. Финальные метрики (лучшая модель → test)

```python
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

pipe = make_pipe(SVC(**study.best_params)).fit(X_train, y_train)
pred = pipe.predict(X_test)
print(classification_report(y_test, pred))
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt='d', cmap='Blues'); plt.show()
print('ROC-AUC:', roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))

# переобучение? (train сильно выше test — «зазубрил»)
print('train F1:', f1_score(y_train, pipe.predict(X_train)))
```

## 9. Инференс (как в РГР!)

```python
import joblib
joblib.dump(pipe, 'best_pipeline.joblib')          # сохранил ВЕСЬ конвейер
loaded = joblib.load('best_pipeline.joblib')        # загрузил одной строкой

proba = loaded.predict_proba(new_df[X.columns])[:, 1]   # вероятности
preds = loaded.predict(new_df[X.columns])
```

**Мини-Streamlit (если просят веб-часть):**

```python
import streamlit as st, pandas as pd, joblib
st.title('Инференс модели')
pipe = joblib.load('best_pipeline.joblib')
up = st.file_uploader('CSV с признаками:', type='csv')
if up:
    d = pd.read_csv(up)
    st.dataframe(d.assign(предсказание=pipe.predict(d[X.columns])))
```

## Если задача — РЕГРЕССИЯ (таргет — число)

| Классификация | Регрессия |
|---|---|
| `DummyClassifier` | `DummyRegressor(strategy='mean')` |
| LogReg / SVC | `LinearRegression` / `Ridge` |
| RandomForest**Classifier** | RandomForest**Regressor** |
| метрики: accuracy, F1, ROC-AUC, confusion_matrix | метрики: `MAE`, `RMSE`, `R2` (`mean_absolute_error`, `root_mean_squared_error`, `r2_score`) |
| `stratify=y` в split | без stratify |
| `predict_proba` | только `predict` |

## Типичные ошибки (проверь перед сдачей!)

| Симптом | Причина | Лечение |
|---|---|---|
| `ValueError: could not convert string...` | текстовые колонки не закодированы | `get_dummies` / `map` / удалить |
| `Input contains NaN` | пропуски не заполнены | KNNImputer/медиана, см. п.3 |
| Метрики «слишком хорошие» (99%) | утечка: таргет или id попали в признаки | убери таргет/id из `X` |
| Тест сильно хуже train | переобучение | меньше глубина/больше данных/регуляризация |
| Разные метрики при перезапуске | не зафиксирован `random_state=42` | поставь везде |
| На инференсе фигня | забыл скалировать/признаки | сохрани **Pipeline** целиком (п.9) |
| `predict_proba` упал у SVM | нет `probability=True` | `SVC(probability=True)` |

## Чеклист перед сдачей

- [ ] EDA: ≥4 графика + выводы словами
- [ ] Пропуски заполнены (`isna().sum().sum() == 0`)
- [ ] Категориальные закодированы, таргет — числа
- [ ] Split со `stratify` и `random_state`
- [ ] Baseline посчитан
- [ ] ≥3 модели с кросс-валидацией
- [ ] Optuna хотя бы для одной
- [ ] Test-метрики + confusion matrix
- [ ] Модель сохранена joblib'ом (Pipeline!), инференс показан
- [ ] Ноутбук сохранён, ячейки идут сверху вниз без ошибок

## Что говорить экспертам (словарик)

- *«Сначала я формализовал задачу по CRISP-DM: объект — …, целевой признак — …»*
- *«Пропуски заполнял KNN-импутером, потому что признаки коррелируют и соседние объекты дают лучшую оценку, чем медиана»*
- *«Диспропорция масштабов — поэтому StandardScaler внутри Pipeline, обученный только на train»*
- *«Гиперпараметры подбирал Optuna по 5-фолдовой кросс-валидации, лучшая модель — по CV-метрике»*
- *«Переобучение контролировал сравнением train/test метрик»*
- *«Сериализовал весь конвейер joblib'ом: препроцессинг зашит в модель, на инференсе ничего нельзя забыть»*

**Удачи. Ты справишься — у тебя есть репозиторий, где всё это уже работает.**
