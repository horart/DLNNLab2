# Лабораторная работа 2 — Fashion-MNIST

## Запуск

```bash
python3 -m pip install -r requirements.txt
jupyter lab lab2.ipynb
```

Запустите все ячейки сверху вниз. Notebook скачает Fashion-MNIST в `data/`, сформирует train/validation по условию, проверит архитектуры, обучит A–F, покажет таблицы и графики и сохранит `final_model.pt` и `selected_model.json`. Данные Fashion-MNIST прикладывать не нужно.

Для загрузки сохранённой модели и повторной test оценки **без обучения** выполните только ячейки с импортами, определениями моделей, функциями `loader`/`evaluate` и ячейку загрузки checkpoint в разделе 5. Конфигурация читается из `selected_model.json`; загрузка и оценка выполняются на CPU в режиме `eval()` без градиентов.

## Использованные условия

- PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128.
- Все шесть обучающих запусков: **CPU**, **float32**, seed 29 для Python, NumPy и PyTorch.
- Train DataLoader: batch size 64, shuffle=True, отдельный генератор с seed 29, num_workers=0, drop_last=False.
- Fashion-MNIST: по 500 train и 100 validation изображений каждого класса из официальной обучающей части.

Итог: конфигурация **C**, checkpoint эпохи **7**. Validation loss **0.413912**, validation accuracy **0.856**; test loss **0.405220**, test accuracy **0.8629**. Сохранён только полный `state_dict` итоговой модели.
