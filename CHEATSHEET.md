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
• Не закрывай чёрное окно терминала, пока работаешь в браузере — в нём крутится локальный сервер Jupyter. Закроешь терминал — ноутбук перестанет выполнять код.
• Если на экзамене не сработала команда jupyter notebook: попробуй написать python -m notebook или jupyter lab (это более новая версия интерфейса, работает точно так же).

venv\Scripts\activate
jupyter notebook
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

pipe = make_pipe(SVC(**study.best_params, probability=True)).fit(X_train, y_train)
pred = pipe.predict(X_test)
print(classification_report(y_test, pred))
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt='d', cmap='Blues'); plt.show()
print('ROC-AUC:', roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]))

# переобучение? (train сильно выше test — «зазубрил»)
print('train F1:', f1_score(y_train, pipe.predict(X_train)))
```
В списке библиотек экзамена есть shap и interpret, а в ЛР 5 у тебя прямо требуют «графики пчелиного роя (beeswarm)». В шпаргалке SHAP сейчас вообще не упомянут. Добавь в конец пункта 8:
python
import shap
# Для деревьев (RF, CatBoost, XGBoost, LightGBM):
explainer = shap.TreeExplainer(pipe.named_steps['model'])
X_test_proc = pipe[:-1].transform(X_test)  # прогоняем тест через импутер и скейлер
shap_values = explainer(X_test_proc)
shap.plots.beeswarm(shap_values)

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
В твоей РГР (на странице 19) навигация по страницам была сделана через обычный st.sidebar.radio, а библиотека streamlit_option_menu делает это меню красивым (с иконками и подсветкой активной вкладки) — именно поэтому её включили в список библиотек экзамена.

Как это выглядит в готовом виде для шпаргалки (пункт 9):

python
import streamlit as st
import pandas as pd
import joblib
from streamlit_option_menu import option_menu

st.set_page_config(page_title="ML Дашборд", layout="wide")
pipe = joblib.load('best_pipeline.joblib')

# Боковое меню с иконками (вместо st.sidebar.radio)
with st.sidebar:
    page = option_menu("Меню", ["EDA и данные", "Прогноз"], icons=["bar-chart", "cpu"])

if page == "EDA и данные":
    st.title("Анализ данных")
    df = pd.read_csv('data.csv')
    st.dataframe(df.head())
    # сюда можно вставить график через st.pyplot(fig)

elif page == "Прогноз":
    st.title("Инференс модели")
    up = st.file_uploader('CSV с признаками:', type='csv')
    if up:
        d = pd.read_csv(up)
        st.dataframe(d.assign(предсказание=pipe.predict(d)))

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
------------------------------------------------------
Все места, где нужно вписать твои колонки, название файла или выбрать вариант под задачу, помечены тегом # <-- ЗАМЕНИ: или блоками # [ЕСЛИ РЕГРЕССИЯ / КЛАССИФИКАЦИЯ]. Также я исправил утечку данных (перенёс split наверх), добавил автоматический ColumnTransformer (чтобы инференс в Streamlit не падал на категориях) и добавил SHAP + streamlit_option_menu.

ШПАРГАЛКА НА ДЕМО-ЭКЗАМЕН (WorldSkills: EDA → обучение → инференс)

Распечатай или открой первой. Иди строго сверху вниз по ячейкам.

Правило №0

1. Сначала смотри данные, потом код. 5 минут на df.info() экономят 30 минут исправлений.
2. Работающий простой вариант лучше сломанного красивого. Не успеваешь — упрощай, но доводи до конца.
3. Каждый этап заканчивай видимым результатом (таблица / график / вывод в Markdown).

1. Загрузка и первый взгляд (10 мин)

python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_STATE = 42

# <-- ЗАМЕНИ: путь к файлу и разделитель (sep=';' если в файле точки с запятой, или read_excel / read_parquet)
df = pd.read_csv('data.csv')       

print(df.shape)                    # (строки, колонки)
display(df.head())
df.info()                          # типы данных и пропуски
display(df.describe())             # статистики чисел
display(df.describe(include='object')) # статистики текста
Используйте код с осторожностью.
Сразу напиши в Markdown: что является объектом, что таргетом, какая задача (классификация или регрессия) и какие колонки-мусор (ID, имена) ты удалишь.

2. EDA — минимум 4 графика (20 мин)

python
TARGET = 'target'  # <-- ЗАМЕНИ: точное название целевой колонки из df.columns

# (а) Распределение таргета — ОБЯЗАТЕЛЬНО
# [ЕСЛИ КЛАССИФИКАЦИЯ]:
print(df[TARGET].value_counts(normalize=True))
df[TARGET].value_counts().plot(kind='bar', title='Баланс классов'); plt.show()
# [ЕСЛИ РЕГРЕССИЯ — раскомментируй 2 строки ниже, а 2 выше удали]:
# sns.histplot(df[TARGET], kde=True); plt.title('Распределение таргета'); plt.show()

# (б) Пропуски
print(df.isna().sum()[lambda s: s > 0])
import missingno as msno; msno.matrix(df); plt.show()

# (в) Распределения числовых признаков
df.hist(bins=25, figsize=(14, 10)); plt.show()

# (г) Корреляции
num = df.select_dtypes('number')
plt.figure(figsize=(10, 7))
sns.heatmap(num.corr(), annot=True, fmt='.2f', cmap='coolwarm'); plt.show()

# (д) Выбросы
COL_OUT = 'признак'  # <-- ЗАМЕНИ: название числовой колонки для проверки выбросов
sns.boxplot(x=df[COL_OUT]); plt.show()
Используйте код с осторожностью.
Напиши в Markdown 1 фразу вывода после каждого графика (например: «Классы сбалансированы 52/48», «Пропуски есть только в столбце X»).

3. Очистка мусора + Split (5 мин)

Делаем split ДО заполнения пропусков и кодирования, чтобы не было утечки данных (Data Leakage).
python
from sklearn.model_selection import train_test_split

# <-- ЗАМЕНИ: впиши колонки-идентификаторы (ID, ФИО, даты), которые нужно удалить
DROP_COLS = ['id']  
df_clean = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

# Удаляем строки, где пропущен сам таргет (если такие есть)
df_clean = df_clean.dropna(subset=[TARGET])

X = df_clean.drop(columns=[TARGET])
y = df_clean[TARGET]

# <-- ЗАМЕНИ: если таргет текстовый (например, 'Yes'/'No'), переведи в 0 и 1:
# y = y.map({'No': 0, 'Yes': 1})

# [ЕСЛИ КЛАССИФИКАЦИЯ] (оставь stratify=y):
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# [ЕСЛИ РЕГРЕССИЯ] (убери stratify=y):
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
Используйте код с осторожностью.

4. Выбросы и аномалии (10 мин — если требуют в задании)

python
# (а) Поиск выбросов по IQR на X_train
COL_OUT = 'признак'  # <-- ЗАМЕНИ: имя числовой колонки
q1, q3 = X_train[COL_OUT].quantile([.25, .75]); iqr = q3 - q1
lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
print(f'Границы выбросов: [{lo:.2f}; {hi:.2f}], найдено:', ((X_train[COL_OUT] < lo) | (X_train[COL_OUT] > hi)).sum())

# (б) Многомерные аномалии через PyOD + визуализация PCA
from pyod.models.iforest import IForest
from sklearn.decomposition import PCA

X_num_tmp = X_train.select_dtypes('number').fillna(X_train.select_dtypes('number').median())
iso = IForest(contamination=0.05, random_state=RANDOM_STATE).fit(X_num_tmp)
P = PCA(n_components=2).fit_transform(X_num_tmp)
plt.scatter(P[:, 0], P[:, 1], c=iso.labels_, cmap='coolwarm', alpha=0.7)
plt.title('Аномалии (красные) в пространстве PCA'); plt.show()
Используйте код с осторожностью.
Напиши в Markdown: «Аномалии проверены; экстремальные значения соответствуют предметной области, поэтому оставлены (или удалены явные сбои)».

5. Baseline — точка отсчёта (5 мин)

python
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import f1_score, r2_score

# [ЕСЛИ КЛАССИФИКАЦИЯ] (для 3+ классов добавь average='weighted' в f1_score):
base = DummyClassifier(strategy='stratified', random_state=RANDOM_STATE).fit(X_train, y_train)
print('Baseline F1:', f1_score(y_test, base.predict(X_test)))

# [ЕСЛИ РЕГРЕССИЯ]:
# base = DummyRegressor(strategy='mean').fit(X_train, y_train)
# print('Baseline R2:', r2_score(y_test, base.predict(X_test)))
Используйте код с осторожностью.

6. Авто-препроцессинг + Обучение 3+ моделей на CV (20 мин)

Этот блок сам делит колонки на числа и текст, заполняет пропуски, кодирует категории и масштабирует. На инференсе не будет ошибок с колонками.
python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_val_score

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from catboost import CatBoostClassifier, CatBoostRegressor

num_cols = X_train.select_dtypes(include=['number']).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=['number']).columns.tolist()

preprocessor = ColumnTransformer([
    ('num', Pipeline([('imp', KNNImputer(n_neighbors=5)), ('sc', StandardScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), 
                      ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols)
])

def make_pipe(model):
    return Pipeline([('prep', preprocessor), ('model', model)])

# [ЕСЛИ КЛАССИФИКАЦИЯ]:
SCORING = 'f1'  # <-- ЗАМЕНИ: на 'f1_weighted', если классов больше 2
models = {
    'LogReg': LogisticRegression(max_iter=2000),
    'SVM': SVC(probability=True, random_state=RANDOM_STATE),
    'RF': RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    'CatBoost': CatBoostClassifier(verbose=False, random_state=RANDOM_STATE),
}

# [ЕСЛИ РЕГРЕССИЯ — раскомментируй блок ниже, а блок классификации закомментируй]:
# SCORING = 'r2'  # или 'neg_root_mean_squared_error'
# models = {
#     'Ridge': Ridge(),
#     'RF': RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
#     'CatBoost': CatBoostRegressor(verbose=False, random_state=RANDOM_STATE),
# }

for name, m in models.items():
    sc = cross_val_score(make_pipe(m), X_train, y_train, cv=5, scoring=SCORING)
    print(f'{name:10s} {SCORING} = {sc.mean():.3f} ± {sc.std():.3f}')
Используйте код с осторожностью.

7. Optuna — подбор гиперпараметров для лучшей модели (15 мин)

python
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Пример для RandomForest (подходит и для Classifier, и для Regressor — <-- ЗАМЕНИ класс при регрессии)
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 400),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10)
    }
    model = RandomForestClassifier(**params, random_state=RANDOM_STATE) # <-- ЗАМЕНИ на Regressor при регрессии
    return cross_val_score(make_pipe(model), X_train, y_train, cv=5, scoring=SCORING).mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20)
print('Лучшие параметры:', study.best_params, 'Лучший скор:', study.best_value)
Используйте код с осторожностью.

8. Финал на Test + Матрица ошибок + SHAP (10 мин)

python
import shap
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, mean_absolute_error, root_mean_squared_error, r2_score

# <-- ЗАМЕНИ: подставь ту же модель, что тюнил в Optuna
best_model = RandomForestClassifier(**study.best_params, random_state=RANDOM_STATE)
pipe = make_pipe(best_model).fit(X_train, y_train)
pred = pipe.predict(X_test)

# [ЕСЛИ КЛАССИФИКАЦИЯ]:
print(classification_report(y_test, pred))
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt='d', cmap='Blues'); plt.show()
print('Train F1:', f1_score(y_train, pipe.predict(X_train)), '| Test F1:', f1_score(y_test, pred))

# [ЕСЛИ РЕГРЕССИЯ]:
# print(f'MAE: {mean_absolute_error(y_test, pred):.3f} | RMSE: {root_mean_squared_error(y_test, pred):.3f} | R2: {r2_score(y_test, pred):.3f}')
# print('Train R2:', r2_score(y_train, pipe.predict(X_train)))

# SHAP-анализ (график пчелиного роя для деревьев: RF, CatBoost, XGBoost, LightGBM)
X_test_proc = pipe.named_steps['prep'].transform(X_test)
feature_names = pipe.named_steps['prep'].get_feature_names_out()
explainer = shap.TreeExplainer(pipe.named_steps['model'])
shap_values = explainer(X_test_proc)
shap.summary_plot(shap_values, X_test_proc, feature_names=feature_names)
Используйте код с осторожностью.

9. Сохранение модели + Streamlit дашборд (20 мин)

В конце ноутбука (сохраняем конвейер и список колонок):
python
import joblib
joblib.dump(pipe, 'best_pipeline.joblib')
print('Модель сохранена!')
Используйте код с осторожностью.
В отдельном файле app.py (запуск в терминале: streamlit run app.py):
python
import streamlit as st
import pandas as pd
import joblib
from streamlit_option_menu import option_menu

st.set_page_config(page_title="ML Дашборд", layout="wide")
pipe = joblib.load('best_pipeline.joblib')

with st.sidebar:
    page = option_menu("Навигация", ["Анализ данных", "Прогноз"], icons=["bar-chart", "cpu"])

if page == "Анализ данных":
    st.title("Обзор обучающего датасета")
    df = pd.read_csv('data.csv')  # <-- ЗАМЕНИ: имя файла с данными
    st.dataframe(df.head(20))
    st.write("Размер датасета:", df.shape)

elif page == "Прогноз":
    st.title("Инференс модели")
    up = st.file_uploader("Загрузите CSV-файл с признаками:", type="csv")
    if up:
        new_df = pd.read_csv(up)
        preds = pipe.predict(new_df)  # Pipeline сам сделает imputer, scaler и one-hot!
        res = new_df.assign(Prediction=preds)
        st.success("Прогноз выполнен!")
        st.dataframe(res)
        st.download_button("Скачать результат (CSV)", res.to_csv(index=False).encode('utf-8'), "predictions.csv")
Используйте код с осторожностью.

