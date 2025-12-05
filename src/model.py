"""
Классификатор ирисов - Docker версия
Исправленная версия: исправление ошибки feature_names.tolist()
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import json

def train_iris_model():
    """
    Обучает модель классификации ирисов и возвращает результаты предсказания
    """
    print("=" * 50)
    print("Классификатор ирисов - обучение и предсказание")
    print("=" * 50)
    
    # 1. Загрузка данных
    print("\n1. Загрузка набора данных ирисов...")
    iris = load_iris()
    X = iris.data  # признаки
    y = iris.target  # метки
    
    # Обработка названий признаков - ключевая часть исправления ошибки
    feature_names = iris.feature_names
    # Проверяем тип feature_names, если это numpy array, преобразуем в список, если список - используем как есть
    if hasattr(feature_names, 'tolist'):
        feature_names_list = feature_names.tolist()
    else:
        feature_names_list = list(feature_names)
    
    target_names = iris.target_names
    # То же самое для target_names
    if hasattr(target_names, 'tolist'):
        target_names_list = target_names.tolist()
    else:
        target_names_list = list(target_names)
    
    print(f"   Размер набора данных: {X.shape}")
    print(f"   Признаки: {feature_names_list}")
    print(f"   Классы: {target_names_list}")
    
    # 2. Разделение на обучающую и тестовую выборки
    print("\n2. Разделение на обучающую и тестовую выборки...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Обучающая выборка: {X_train.shape[0]} образцов")
    print(f"   Тестовая выборка: {X_test.shape[0]} образцов")
    
    # 3. Обучение модели
    print("\n3. Обучение модели логистической регрессии...")
    model = LogisticRegression(
        max_iter=200,
        random_state=42,
        multi_class='multinomial',
        solver='lbfgs'
    )
    model.fit(X_train, y_train)
    print("   Модель обучена!")
    
    # 4. Оценка модели
    print("\n4. Оценка модели...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Точность на тестовой выборке: {accuracy:.2%}")
    
    # 5. Предсказание для заданных образцов
    print("\n5. Предсказание для тестовых образцов...")
    
    # Виртуальный образец (как требуется в задании)
    test_sample_virtual = np.array([[1.0, 1.0, 1.0, 1.0]])
    
    # Реальный образец (берем первый из тестовой выборки)
    test_sample_real = X_test[0].reshape(1, -1)
    actual_label_real = y_test[0]
    
    print(f"   a) Виртуальный тестовый образец: {test_sample_virtual[0]}")
    print(f"   b) Реальный тестовый образец: {test_sample_real[0]}")
    print(f"      Фактический класс: {target_names_list[actual_label_real]}")
    
    # Предсказание для виртуального образца
    pred_virtual = model.predict(test_sample_virtual)[0]
    proba_virtual = model.predict_proba(test_sample_virtual)[0]
    
    # Предсказание для реального образца
    pred_real = model.predict(test_sample_real)[0]
    proba_real = model.predict_proba(test_sample_real)[0]
    
    # 6. Отображение результатов
    print("\n" + "=" * 50)
    print("Результаты предсказания:")
    print("=" * 50)
    
    # Результаты для виртуального образца
    print(f"\nВиртуальный образец [1, 1, 1, 1]:")
    print(f"  Предсказанный класс: {pred_virtual} ({target_names_list[pred_virtual]})")
    print(f"  Вероятности для каждого класса:")
    for i, (prob, name) in enumerate(zip(proba_virtual, target_names_list)):
        print(f"    {name}: {prob:.2%}")
    
    # Результаты для реального образца
    print(f"\nРеальный образец {test_sample_real[0]}:")
    print(f"  Предсказанный класс: {pred_real} ({target_names_list[pred_real]})")
    print(f"  Фактический класс: {actual_label_real} ({target_names_list[actual_label_real]})")
    print(f"  Вероятности для каждого класса:")
    for i, (prob, name) in enumerate(zip(proba_real, target_names_list)):
        print(f"    {name}: {prob:.2%}")
    print(f"  Предсказание верно: {'✓' if pred_real == actual_label_real else '✗'}")
    
    # 7. Сохранение результатов (опционально)
    print("\n" + "=" * 50)
    print("Информация о модели:")
    print("=" * 50)
    print(f"  Тип модели: {type(model).__name__}")
    print(f"  Количество признаков: {model.n_features_in_}")
    print(f"  Количество классов: {len(target_names_list)}")
    
    # 8. Возврат структурированных результатов - убедимся, что все данные сериализуемы в JSON
    result = {
        "model_accuracy": float(accuracy),
        "virtual_sample_prediction": {
            "sample": test_sample_virtual[0].tolist(),
            "predicted_class": int(pred_virtual),
            "class_name": str(target_names_list[pred_virtual]),
            "probabilities": [float(p) for p in proba_virtual.tolist()]
        },
        "real_sample_prediction": {
            "sample": test_sample_real[0].tolist(),
            "predicted_class": int(pred_real),
            "actual_class": int(actual_label_real),
            "class_name": str(target_names_list[pred_real]),
            "actual_class_name": str(target_names_list[actual_label_real]),
            "probabilities": [float(p) for p in proba_real.tolist()],
            "is_correct": bool(pred_real == actual_label_real)
        },
        "model_info": {
            "features": feature_names_list,
            "classes": target_names_list,
            "n_samples": int(X.shape[0])
        }
    }
    
    # Вывод результатов в формате JSON
    print("\n" + "=" * 50)
    print("Результаты в формате JSON:")
    print("=" * 50)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    
    return result

if __name__ == "__main__":
    # Запуск обучения модели и предсказания
    train_iris_model()
