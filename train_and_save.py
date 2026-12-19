# -*- coding: utf-8 -*-
"""
train_and_save.py — «скрипт-рецепт» для демо-экзамена (аналог save_models.py из РГР).

Что делает (по шагам):
  1. Загружает данные             data/portal_sonar.csv
  2. Делит на train/test          (стратификация, random_state=42)
  3. Собирает Pipeline            признаки → заполнение пропусков → шкалирование → SVM
  4. Подбирает гиперпараметры     Optuna по 5-фолдовой кросс-валидации
  5. Обучает лучшую версию        на всём train
  6. Считает метрики на тесте     и печатает их
  7. Сохраняет ВСЁ в models/      joblib.dump — один файл, весь конвейер

Запуск:  python train_and_save.py
Результат: models/best_pipeline.joblib + models/model_meta.json
Дальше модель подхватывает Streamlit-приложение:  streamlit run app.py
"""
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import KNNImputer
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, recall_score, roc_auc_score

from features import add_features   # наша общая функция признаков

RANDOM_STATE = 42
N_TRIALS = 25   # на экзамене 15–25 trial'ов занимает ~1–2 минуты

# ---------- 1. Данные ----------
df = pd.read_csv('data/portal_sonar.csv')
X, y = df.drop(columns=['class']), (df['class'] == 'мина').astype(int)  # мина=1, камень=0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f'1. Данные: train {X_train.shape}, test {X_test.shape}')

# ---------- 2. Конвейер ----------
# FunctionTransformer(add_features) ПРЯМО В КОНВЕЙЕРЕ — на инференсе
# признаки посчитаются сами, забыть невозможно.
def make_pipeline(**svm_params):
    return Pipeline([
        ('features', FunctionTransformer(add_features)),
        ('imputer', KNNImputer(n_neighbors=5)),       # пропуски (у нас Attribute16-18)
        ('scaler', StandardScaler()),                 # диспропорция масштабов!
        ('model', SVC(**svm_params, probability=True, random_state=RANDOM_STATE)),
    ])

# ---------- 3. Optuna: подбор C и gamma ----------
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def objective(trial):
    params = {
        'C': trial.suggest_float('C', 0.01, 100, log=True),
        'gamma': trial.suggest_float('gamma', 1e-4, 10, log=True),
    }
    return cross_val_score(make_pipeline(**params), X_train, y_train,
                           cv=cv, scoring='f1').mean()

study = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))  # воспроизводимость
study.optimize(objective, n_trials=N_TRIALS)
print(f'2. Optuna: лучший CV F1 = {study.best_value:.3f}, параметры = {study.best_params}')

# ---------- 4. Финальное обучение ----------
best_pipeline = make_pipeline(**study.best_params)
best_pipeline.fit(X_train, y_train)

# ---------- 5. Метрики на тесте ----------
pred = best_pipeline.predict(X_test)
proba = best_pipeline.predict_proba(X_test)[:, 1]
metrics = {
    'test_f1': round(float(f1_score(y_test, pred)), 3),
    'test_accuracy': round(float(accuracy_score(y_test, pred)), 3),
    'test_recall_mines': round(float(recall_score(y_test, pred)), 3),
    'test_roc_auc': round(float(roc_auc_score(y_test, proba)), 3),
}
print(f'3. Тест: {metrics}')
print('   (у тюненого SVM в ноутбуке ЛР5 было: F1 0.936, recall 1.000, ROC-AUC 0.995)')

# ---------- 6. Сериализация ----------
best_pipeline.fit(X, y)   # перед «выпуском в прод» дообучаем на ВСЁХ данных
joblib.dump(best_pipeline, 'models/best_pipeline.joblib')

meta = {
    'model': 'SVC (RBF) в Pipeline: add_features → KNNImputer → StandardScaler → SVC',
    'best_params': study.best_params,
    'cv_f1': round(study.best_value, 3),
    **metrics,
    'input_columns': X.columns.tolist(),
    'threshold': 0.5,
    'labels': {0: 'камень', 1: 'мина'},
    'random_state': RANDOM_STATE,
}
with open('models/model_meta.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print('4. Сохранено: models/best_pipeline.joblib + models/model_meta.json')
print('   Запускай дашборд:  streamlit run app.py')
