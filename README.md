## MUAD Segmentation — устойчивое семантическое разделение дорожных сцен при плохой видимости

Проект посвящён исследованию и сравнению современных моделей семантической сегментации для дорожных сцен в условиях ограниченной видимости (туман, дождь, снег, пониженная яркость/контраст). Фокус сделан на устойчивости к погодным эффектам через целевые аугментации и простую, но воспроизводимую тренировочную процедуру на PyTorch Lightning.

### Датасет
- База: MUAD_DATASET (дорожные сцены), 19 классов сегментации.
- 3420 обучающих изображений (2048×1024, 19 классов)

3 тестовых сета:
- Без искажений
- Слабые искажения
- Сильные погодные искажения


### Подход
- Аугментации видимости: `imgaug` — туман (`Fog`), снег (`Snowflakes`), дождь (`Rain`), уменьшение яркости/контраста; управление интенсивностью через последовательности и `Sometimes/OneOf`.
- Геометрические/фотометрические аугментации: `albumentations` — `RandomCrop`, `HorizontalFlip`, `Normalize`, `ToTensorV2`.
- Архитектуры: модели из `segmentation-models-pytorch` (SMP), обучение на `pytorch-lightning` с чекпоинтами.
- Метрики: `torchmetrics.JaccardIndex` (mIoU и IoU по классам).
- Опционально: разбиение больших изображений на патчи через `empatches` (для памяти/скорости на слабом GPU/CPU).

### Установка окружения
Требования перечислены в `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Если вы запускаете ноутбук в чистой среде (например, Kaggle/Colab), первые ячейки устанавливают недостающие пакеты (Lightning, SMP, imgaug и др.).

### Быстрый старт (Jupyter)
1) Откройте ноутбук: `notebooks/muad-segmentation.ipynb`.
2) Вверху задайте пути к данным в параметрах `base_dir`, `raster_dir`, `label_dir`, `test_dataset_type` и т.д. (см. ячейки с классами `MuadDataset` и `DataModule`). Пример:

```python
data = DataModule(
    base_dir="/path/to/MUAD_DATASET",
    raster_dir="leftImg8bit_jpg",
    label_dir="leftLabel",
    test_dataset_type="test",   # или "val"
    num_classes=19,
    image_size=768,
    batch_size=4,
)
data.setup()
```

3) Запустите обучение/валидацию выбранной модели из SMP (примерные фрагменты есть в ноутбуке). Чекпоинты сохраняются колбэками Lightning.
4) Оцените качество: mIoU (и IoU по классам) через `torchmetrics`.

### Репозиторий
- `notebooks/muad-segmentation.ipynb` — основной экспериментальный ноутбук (Dataset, DataModule, аугментации, метрики, запуск экспериментов).
- `requirements.txt` — список зависимостей.
- `docs/` — материалы.

### Результаты 

| Модель  | Разрешение | Аугментации погоды | mIoU (val) |
|---|---:|---|---:|
| UNet | 2048×1024 | Fog/Rain/Snow + Brightness/Contrast | 0.07 |
| FPN | 2048×1024 | Fog/Rain/Snow + Brightness/Contrast | 0.16 |
| DeepLabV3+ | 2048×1024 | Fog/Rain/Snow + Brightness/Contrast | 0.33 |


