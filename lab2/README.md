# Лабораторная работа 2

Установка и запуск:

```bash
pip install -r requirements.txt
jupyter lab lab2.ipynb
```

Запустите все ячейки по порядку.
Fashion-MNIST скачается автоматически.
После обучения появятся final_model.pt и selected_model.json.
Сам датасет в репозиторий не добавлен.

PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128.
Запуски выполнены на CPU с float32 и seed 29.
В train по 500 изображений каждого класса, в validation по 100.

Выбрана модель C на эпохе 7.
Validation loss 0.413912, accuracy 0.856.
Test loss 0.405220, accuracy 0.8629.

Для проверки checkpoint без обучения запустите ячейки
с импортами, моделями, функциями loader и evaluate,
а затем ячейку загрузки модели.
Загрузка и тестирование выполняются на CPU.
