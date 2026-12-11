# Monocular Depth Estimation

**Влияние разрешения изображения на качество монокулярной оценки глубины**

Исследовательский проект по дисциплине «Трёхмерное компьютерное зрение», НИТУ «МИСиС». В работе исследуется зависимость точности метрической оценки глубины от разрешения исходного RGB-изображения, сравниваются две нейросетевые архитектуры и оценивается эффект дообучения одной из них на NYU Depth V2.

**Python 3.12 · PyTorch 2.10 · CUDA 12.6 · Hugging Face Transformers · OpenCV**

## Результаты

Эксперимент охватывает **15 конфигураций**, по 654 изображения в каждой (9 810 индивидуальных результатов). Сравниваются исходная и дообученная Depth Anything V2 Small Metric Indoor (DAV2), а также ZoeDepth-N.

### Влияние разрешения

Средняя относительная абсолютная ошибка (AbsRel, меньше — лучше):

| Разрешение RGB | DAV2 | DAV2 Fine-tuned | ZoeDepth-N |
|:---|---:|---:|---:|
| 640×480 | 0,21919 | **0,11383** | 0,14151 |
| 480×360 | 0,34018 | 0,17202 | **0,15518** |
| 320×240 | 0,33907 | 0,17359 | **0,16242** |
| 160×120 | 0,33642 | **0,18980** | 0,20083 |
| 80×60 | 0,34656 | 0,27600 | **0,23077** |

![Зависимость MAE, RMSE, AbsRel и δ₁ от разрешения](figures/metrics_by_resolution.png)

- Дообучение DAV2 улучшило все четыре средние метрики при каждом из пяти разрешений. При 640×480 ошибка AbsRel снизилась на **48,07%**.
- При снижении разрешения до 80×60 качество всех конфигураций ухудшилось относительно 640×480, однако зависимость не является строго монотонной.
- При исходном разрешении лучшие результаты по всем метрикам получены у дообученной DAV2, при 80×60 — у ZoeDepth-N.

[Полная таблица метрик](results/metrics/summary.csv) · [Результаты по изображениям](results/metrics/per_image.csv) · [Подробный анализ](results/logs/analysis.md)

### Примеры предсказаний

![Сравнение эталонной и предсказанной глубины при различных разрешениях](figures/qualitative_examples.png)

Карты глубины представлены в единой шкале 0–10 м. Показаны три заранее выбранных изображения из разных тестовых сцен.

## Данные и методология

Используется [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) — 1 449 размеченных RGB-D изображений с исходным разрешением 640×480. Официальная тестовая выборка сохранена без изменений; валидация выделена из обучающей части по целым сценам.

| Выборка | Изображения | Сцены |
|---|---:|---:|
| Train | 695 | 217 |
| Validation | 100 | 32 |
| Test | 654 | 215 |

Исходные RGB-изображения уменьшаются с помощью `INTER_AREA` до пяти разрешений: 640×480, 480×360, 320×240, 160×120 и 80×60. Далее применяется штатная предобработка каждой модели. Эталонные заполненные карты глубины остаются в размере 640×480; предсказания приводятся к этому размеру. Для оценки используются MAE, RMSE, AbsRel и δ₁ с одинаковыми масками и арифметическим усреднением по изображениям, без калибровки по тестовым эталонам.

### Модели и дообучение

- [Depth Anything V2 Small Metric Indoor](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) — 24,79 млн параметров. Дообучены neck и head при замороженном энкодере DINOv2 (около 11% обучаемых параметров).
- [ZoeDepth-N](https://huggingface.co/Intel/zoedepth-nyu) — 343,79 млн параметров. Использована предобученная модель без дополнительного обучения.

![Схема дообучения Depth Anything V2](figures/architecture.png)

| Параметр обучения DAV2 | Значение |
|---|---|
| Функция потерь | Masked L1 |
| Оптимизатор | AdamW |
| Learning rate / weight decay | 10⁻⁴ / 10⁻⁴ |
| Scheduler | CosineAnnealingLR |
| Batch size | 4 |
| Seed | 42 |
| Число эпох | 14 из 15 (early stopping, patience = 5) |
| Лучший checkpoint | Эпоха 9, Validation AbsRel = 0,1154 |
| Оборудование | NVIDIA RTX 4070 Laptop GPU, 8 ГиБ VRAM |

Дообучение заняло 11 мин 22 с. Лучший checkpoint выбран исключительно по валидационной выборке. [Журнал обучения](results/logs/training_run.json) · [Отчёт о дообучении](results/logs/finetuning_report.md)

## Видеодемонстрация

Дообученная DAV2 применена к видеопоследовательности из 264 кадров. Для каждого кадра построены карты глубины при разрешениях 640×480, 320×240 и 80×60. Частота входного и выходного видео — 23,976 FPS (не скорость инференса).

![RGB-кадр и три карты глубины](figures/video/frame_000132.png)

Видео не содержит эталонных карт глубины и используется для качественной демонстрации. [Отчёт](results/logs/video_demo_report.md) · [Скрипт](scripts/video_demo.py)

Источник, указанный в статье: Charlotte May, [Inside View of a Living Room](https://www.pexels.com/video/inside-view-of-a-living-room-5824195/), [Pexels License](https://www.pexels.com/license/).

## Научная статья

Статья «Влияние разрешения изображения на качество монокулярной оценки глубины» оформлена в оригинальном [LaTeX-шаблоне НИТУ «МИСиС»](https://github.com/sadekovlar/misis-article-latex), объём — 7 страниц.

[Исходник статьи](article.tex) · [GitHub Actions](https://github.com/nikitosik258/Monocular-Depth-Estimation/actions/workflows/build.yml)

Workflow `Build article PDF` настроен на сборку XeLaTeX при push, pull request и ручном запуске. После успешного выполнения PDF доступен в артефакте `article-pdf`. Для сборки не нужны датасет, веса или Python.

Локальная сборка (XeLaTeX, пакеты класса и кириллические шрифты):

```powershell
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error article.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error article.tex
```

## Структура репозитория

```text
├── configs/             # Конфигурации обучения и оценки
├── notebooks/           # EDA, baseline, обучение, анализ результатов
├── src/                 # Dataset, модели, предобработка, loss, метрики, обучение
├── scripts/             # Подготовка данных, анализ, графики и видео
├── results/
│   ├── metrics/         # Таблицы результатов
│   └── logs/            # Журналы и отчёты
├── figures/             # Графики, карты глубины и кадры видео
├── tests/               # Автоматические тесты
├── article.tex          # Научная статья
├── misisarticle.cls     # Оригинальный LaTeX-класс
└── .github/workflows/   # Автоматическая сборка PDF
```

## Воспроизведение эксперимента

Результаты и рисунки уже доступны в репозитории. Датасет, веса, видеофайлы и полные массивы предсказаний не включены в Git. Для повторного запуска требуется NVIDIA GPU и подготовленное окружение; команды ниже проверены для Windows / PowerShell.

<details>
<summary>Установка зависимостей и подготовка данных</summary>

```powershell
git clone https://github.com/nikitosik258/Monocular-Depth-Estimation.git
cd Monocular-Depth-Estimation
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-verified.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/audit_data.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
```

Если сервер датасета недоступен, поместите `nyu_depth_v2_labeled.mat` и `splits.mat` в `data/raw/` и выполните команды подготовки данных.

</details>

<details>
<summary>Веса моделей, обучение и оценка</summary>

Загрузка исходных весов с зафиксированными ревизиями:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf', revision='8078d68a9c75a972131914f6afd0c1723be0da7f', local_dir='checkpoints/dav2', allow_patterns=['*.json','*.safetensors','README.md'])"
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Intel/zoedepth-nyu', revision='52ae69caf7896c927909b3ceab4249c235e16dc1', local_dir='checkpoints/zoedepth', allow_patterns=['*.json','*.safetensors','README.md'])"
```

Выполните [02_baseline.ipynb](notebooks/02_baseline.ipynb) с ядром `.venv` для получения baseline на Validation. Затем:

```powershell
.\.venv\Scripts\python.exe -u -m src.train
.\.venv\Scripts\python.exe -u -m src.evaluate --test-grid
.\.venv\Scripts\python.exe scripts/analyze_results.py
.\.venv\Scripts\python.exe scripts/generate_figures.py
```

Для продолжения прерванного обучения используется `--resume`. Итоговая оценка содержит строгие проверки checkpoint эпохи 9 и исходных Validation-метрик; независимое повторное обучение на другом оборудовании может не пройти эти проверки. Запускайте повторные эксперименты в отдельной копии проекта, чтобы не перезаписывать опубликованные результаты. Для построения всех графиков нужны архивы предсказаний, создаваемые Test-оценкой.

Для видеодемонстрации необходим checkpoint `checkpoints/dav2_finetuned_best.pth` эпохи 9 и исходное видео `data/video/input.mp4`:

```powershell
.\.venv\Scripts\python.exe -m scripts.video_demo
```

</details>

Проверка кода:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

При итоговой локальной проверке успешно прошли 53 теста.

## Ограничения исследования

Сравнение относится к конкретным весам и штатной предобработке моделей, а не только к их архитектурам. ZoeDepth-N ранее обучалась на NYU Depth V2; точное пересечение данных предобучения с тестовыми сценами не установлено. Изменение исходного разрешения также может менять внутренний размер входа модели. Дообучение проведено один раз, статистическая значимость различий не исследовалась. Использование заполненных карт глубины и полного кадра ограничивает прямую сопоставимость с другими протоколами оценки. Происхождение локально полученных файлов датасета независимо не подтверждено.
