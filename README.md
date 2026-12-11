# Monocular-Depth-Estimation

Учебный проект по дисциплине «Трёхмерное компьютерное зрение» на тему
**«Влияние разрешения изображения на качество монокулярной оценки глубины»**.
Исследуется влияние исходного RGB-разрешения на точность глубины, устойчивость
двух архитектур и эффект дообучения одной из них.

## Текущее состояние

Завершены исследование, статья и видеодемонстрация; статья успешно собрана
локально XeLaTeX. GitHub Actions ещё не запускался. Отчёт о данных: `results/logs/dataset_audit_report.md`;
отчёт о разделении и EDA: `results/logs/split_audit.md`. Происхождение вручную
полученных файлов независимо не подтверждено. Реализованы аудит, разбиение, EDA,
Dataset, предобработка, loss, метрики и адаптеры. Выполнены Validation baseline
и дообучение DAV2. Итоги описаны в [аудите моделей](results/logs/model_audit.md)
и [отчёте о дообучении](results/logs/finetuning_report.md). Все 15 конфигураций
оценены на официальном Test. Сохранены [сводная таблица](results/metrics/summary.csv)
и [журнал запуска](results/logs/evaluation_run.json).

- [Правила и методология](AGENTS.md)
- [План из 14 этапов](PROJECT_PLAN.md)
- [Проверка окружения и инструкции настройки](results/logs/environment_check.md)
- [Отчёт об инициализации](results/logs/initialization_report.md)

## Загрузка и аудит данных

Ниже приведена последовательность для Windows x64, Python 3.12 и NVIDIA GPU.
Команды выполняются в PowerShell из корня проекта. На другом оборудовании сначала
подберите совместимую сборку PyTorch, сохраняя согласованные версии torch и
torchvision. Следующие две команды устанавливают CUDA-версию до остальных пакетов,
чтобы pip не заменил её CPU-сборкой:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-verified.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/audit_data.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Загрузчик использует `data/raw/` и проверяет существующие файлы до их повторного
использования. Аудит записывает метаданные в `data/processed/metadata.csv`,
сводку в `results/metrics/dataset_audit.json` и контрольное изображение в
`results/logs/dataset_preview.png`. Происхождение вручную предоставленных файлов
нужно подтверждать отдельно; подробности — в отчёте аудита.
Если официальный сервер недоступен, поместите вручную файлы
`nyu_depth_v2_labeled.mat` и `splits.mat` в `data/raw/`, затем выполните
команды загрузчика и аудита для проверки. При отсутствии сети ссылки указаны в
`scripts/download_data.py`. Установка пакетов и скачивание данных требуют сети.
Для EDA откройте `notebooks/01_eda.ipynb` в VS Code, выберите интерпретатор
`.venv` и выполните ячейки последовательно. Manifests `data/manifests/` хранятся
локально; полученные графики и компактная сводка находятся в `figures/eda/`
и `results/metrics/eda_summary.json`.

## План исследования

NYU Depth V2: 1449 размеченных пар, исходный размер 640×480. Официальное
разделение: 795 Train и 654 Test. Из Train выделяется Validation по целым сценам
(ориентир 695/100). Пересечения сцен между частями недопустимы; Test не участвует
в обучении, выборе гиперпараметров и checkpoint.

Сравниваются DAV2 Small Metric Indoor до и после однократного дообучения декодера
и исходный ZoeDepth-N. Пять RGB-разрешений: 640×480, 480×360, 320×240, 160×120,
80×60 (ширина×высота). Всего 15 итоговых комбинаций. Метрики: MAE, RMSE, AbsRel, δ₁.

RGB уменьшается через area interpolation, после чего применяется штатная
предобработка модели. Итоговая GT остаётся в исходном разрешении; предсказание
приводится к ней билинейно. Глубина измеряется в метрах; маски и Test едины для
всех комбинаций. Калибровка по тестовому GT запрещена. Внутренний resize моделей
не позволяет заранее обещать ускорение при снижении исходного разрешения.

Дообучение выполнено на 695 Train и 100 Validation: замороженный backbone,
обучаемые neck и head, Masked L1, AdamW (lr=1e-4, weight_decay=1e-4),
batch=4, CosineAnnealingLR, seed=42, CUDA AMP FP16. Из допустимых 15 эпох
выполнено 14; early stopping с patience=5, лучший Validation AbsRel — эпоха 9.
Подробности: [отчёт об обучении](results/logs/finetuning_report.md).

## Окружение

Обнаружены Windows, Python 3.12.10 и 3.13.11, Git 2.52.0, RTX 4070 Laptop GPU
с 8188 МиБ VRAM и около 32 ГиБ ОЗУ. Проверки выполнены через Python 3.12.10.
В `.venv` установлены PyTorch 2.10.0+cu126 и torchvision 0.25.0+cu126;
CUDA 12.6 и работа RTX 4070 проверены операцией на тензоре. Jupyter Notebook
доступен через `python -m notebook` в ранее проверенном Python.

Текущее окружение: отдельная `.venv` на Python 3.12, официальная пара
PyTorch 2.10.0 / torchvision 0.25.0 с CUDA runtime 12.6. Обе модели проверены
на этом окружении при выполнении baseline и итогового эксперимента.
Данные проверки приведены в [описании предобработки](results/logs/preprocessing.md).
`requirements-verified.txt` фиксирует версии остальных установленных пакетов
на момент аудита. `requirements.txt` остаётся предварительным списком;
PyTorch/torchvision устанавливаются отдельно из CUDA-индекса. Batch=4 проверен
при дообучении, подробности приведены в отчёте этапа 7.

Проверенная команда установки CUDA-пары в существующее окружение из корня проекта:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
```

Контракт Dataset, способы запуска и проверки описаны в
[preprocessing.md](results/logs/preprocessing.md). PyTorch Dataset возвращает RGB
`uint8` в формате CHW без нормализации, метрическую глубину и маску исходного
размера; штатная модельная нормализация и внутренний resize выполняются адаптером.

## Baseline на Validation

Запрошенные модели Hugging Face скачаны в `checkpoints/dav2/` и
`checkpoints/zoedepth/`; этот каталог исключён из Git. Воссоздать их при
наличии доступа к Hugging Face можно из корня проекта после установки
`transformers==4.57.3` и `huggingface-hub==0.36.2`:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf', revision='8078d68a9c75a972131914f6afd0c1723be0da7f', local_dir='checkpoints/dav2', allow_patterns=['*.json','*.safetensors','README.md'])"
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Intel/zoedepth-nyu', revision='52ae69caf7896c927909b3ceab4249c235e16dc1', local_dir='checkpoints/zoedepth', allow_patterns=['*.json','*.safetensors','README.md'])"
```

Выполните `notebooks/02_baseline.ipynb` с ядром `.venv`: он последовательно
оценивает обе модели на Validation и сохраняет таблицы и рисунки. Веса, версии,
протокол ZoeDepth и ограничение предобучения на NYU описаны в
[model_audit.md](results/logs/model_audit.md). Запуск перезаписывает эти
производные результаты. Test при baseline не используется.

## Дообучение Depth Anything V2

Из корня проекта в PowerShell запустите обучение на CUDA:

```powershell
.\.venv\Scripts\python.exe -u -m src.train
```

Для возобновления с последней сохранённой эпохи добавьте `--resume`.
Скрипт загружает оригинальный DAV2 из `checkpoints/dav2/`. Для выбора лучшей
эпохи используется Validation AbsRel. Лучший checkpoint содержит состояния
`neck` и `head` и ревизию исходной модели. Чтобы восстановить модель,
вызовите `load_model('dav2')`, затем
`src.train.load_decoder(model, checkpoint['decoder'])`.
Скрипт обучения ожидает ранее созданный `results/metrics/baseline_validation.csv`.
Если последний checkpoint уже существует, начальный запуск остановится, чтобы
не перезаписать результаты; команда `--resume` продолжает сохранённый прогон.

Журнал, сравнение до и после обучения и графики доступны в
[ноутбуке обучения](notebooks/03_training.ipynb).

## Итоговая оценка на Test

Из корня проекта в PowerShell запустите оценку на CUDA:

```powershell
.\.venv\Scripts\python.exe -u -m src.evaluate --test-grid
```

Скрипт сверяет веса с этапом 6 и воспроизводит Validation-метрики DAV2
с checkpoint эпохи 9. Затем оценивает три состояния моделей при пяти
разрешениях RGB на 654 изображениях официального Test. Расчёт выполняется
в FP32 с постобработкой этапа 6 и утверждённой маской GT.

Детальные метрики и агрегаты записываются в [per_image.csv](results/metrics/per_image.csv)
и [summary.csv](results/metrics/summary.csv). Параметры, хеши, размеры тензоров,
время и память указаны в [журнале запуска](results/logs/evaluation_run.json).
Ноутбук [04_evaluation.ipynb](notebooks/04_evaluation.ipynb) показывает результаты.
Для трёх кадров, выбранных заранее по порядку Test manifest из разных сцен,
записываются NPZ с полями `rgb`, `gt` и `prediction`. Файлы лежат в локальном
`results/predictions/test_examples/`. RGB сохранён в размере соответствующей
конфигурации, GT и предсказание сохранены в исходном размере GT и в метрах.

## Анализ и рисунки

После получения результатов Test выполните из корня проекта:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_results.py
.\.venv\Scripts\python.exe scripts/generate_figures.py
```

Первый скрипт создаёт `results/metrics/comparison.csv` и `paired_comparison.csv`.
Второй создаёт шесть рисунков в PNG/PDF и `results/logs/figures_manifest.json`.
Для рисунков необходимы 45 архивов из `results/predictions/test_examples/`,
которые создаёт Test-оценка и которые исключены из Git. Обе команды перезаписывают
свои производные файлы. Сохранённые результаты Test при этом не меняются.

## Структура

```text
.
├── .github/workflows/build.yml # XeLaTeX и PDF-артефакт
├── configs/
│   ├── training.yaml
│   └── evaluation.yaml
├── data/                      # данные исключены из Git
├── checkpoints/               # веса исключены из Git
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_training.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── models.py
│   ├── transforms.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   └── plots.py
├── scripts/
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── audit_data.py
│   ├── analyze_results.py
│   └── generate_figures.py
├── results/
│   ├── metrics/               # итоговые таблицы разрешены в Git
│   ├── logs/
│   │   ├── environment_check.md
│   │   └── initialization_report.md
│   └── predictions/           # полные предсказания исключены из Git
├── figures/                   # рисунки статьи разрешены в Git
├── tests/
├── article.tex                 # исходный текст статьи
├── misisarticle.cls            # оригинальный класс преподавателя
├── Makefile                    # оригинальный Makefile шаблона
├── LICENSE                     # лицензия шаблона LPPL-1.3c
├── requirements.txt
├── AGENTS.md
├── PROJECT_PLAN.md
├── README.md
└── .gitignore
```

В пустых каталогах лежат `.gitkeep`. Нужные небольшие manifests данных можно
разрешить для Git на этапе их подготовки, не включая сам датасет.

## Порядок реализации

1. Инициализация — завершена.
2. Загрузка и аудит NYU Depth V2 — завершены; происхождение файлов требует независимого подтверждения.
3. Разделение по сценам и EDA — завершены: 695/100/654 изображений.
4. Dataset и общая предобработка — завершены; модельные преобразования подключены на этапе 6.
5. Метрики и loss — завершены; [протокол оценки](results/logs/metric_protocol.md).
6. Модели и baseline на Validation — завершены; [аудит моделей](results/logs/model_audit.md).
7. Однократное дообучение DAV2 завершено. Лучший checkpoint сохранён на эпохе 9.
8. Пятнадцать итоговых конфигураций на Test завершены. Проверено 9810 результатов.
9. Анализ результатов — завершён.
10. Графики для статьи — завершены.
11. Проверка воспроизводимости — завершена; [отчёт](results/logs/final_project_audit.md).
12. Шаблон и workflow подготовлены; локальная сборка прошла, GitHub Actions не запускался.
13. Статья написана; видеодемонстрация подготовлена.
14. Итоговая проверка проекта — [отчёт](results/logs/final_review.md).

Каждый этап запускается отдельным запросом пользователя. Общая реализация
размещается в `src/`, графики — в `src/plots.py`; ноутбуки вызывают эти функции.

## Демонстрация на видео

Положите исходный ролик в `data/video/input.mp4` и запустите из корня проекта
после подготовки окружения и весов:

```powershell
.\.venv\Scripts\python.exe -m scripts.video_demo
```

Нужны CUDA GPU, исходные веса DAV2 в `checkpoints/dav2/` и checkpoint
`checkpoints/dav2_finetuned_best.pth` эпохи 9. Команда перезаписывает
`results/video/depth_demo.mp4` и три кадра в `figures/video/`. Из центра видео
вырезается область 4:3; для трёх входных разрешений используется одна и та же
цветовая шкала 0–10 м. Видео не содержит GT и служит качественной иллюстрацией,
а не измерением точности; звук не переносится. Подробности — в
[отчёте](results/logs/video_demo_report.md). Видеофайл исключён из Git.

## Результаты исследования

На Test при 640×480 DAV2 Baseline получил AbsRel 0,2192, а DAV2 после
дообучения — 0,1138. Это наблюдение относится к данному набору и протоколу;
предобучение моделей на разных данных, включая возможное знакомство с NYU,
ограничивает сравнение. Все 15 конфигураций и четыре метрики приведены в
[summary.csv](results/metrics/summary.csv), попарный анализ — в
[analysis.md](results/logs/analysis.md). Основные рисунки: [метрики по
разрешению](figures/metrics_by_resolution.pdf), [эффект дообучения](figures/finetuning_improvement.pdf),
[попарное сравнение](figures/paired_improvement.pdf), [качественные примеры](figures/qualitative_examples.pdf),
[карты ошибок](figures/depth_error_examples.pdf), [архитектура](figures/architecture.pdf).

## Сборка статьи

В корне расположены исходный класс преподавателя и написанная статья `article.tex`.
Нужен XeLaTeX с пакетами класса, включая `polyglossia`, и кириллические шрифты.
На проверенном компьютере два прохода MiKTeX XeLaTeX успешно собрали статью;
на другом компьютере установите MiKTeX или TeX Live и недостающие пакеты.
В PowerShell из корня проекта:

```powershell
xelatex --version
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error article.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error article.tex
```

Ожидаемый результат — `article.pdf` в корне. Два прохода разрешают ссылки;
при ошибке проверьте `article.log`. Оригинальный `Makefile` сохранён без
изменений: по умолчанию он использует Tectonic, а цель `all` включает пример,
который в проект не перенесён; для XeLaTeX используйте команды выше.

После самостоятельной публикации через VS Code workflow `Build article PDF`
запускается при push и pull request, а также вручную через Actions → Build
article PDF → Run workflow. После успешного запуска откройте его страницу и
скачайте артефакт `article-pdf` в разделе Artifacts. Сборка использует XeLaTeX,
не требует Python, данных и весов. Реального запуска Actions ещё не было.
Подробности и ограничения: [отчёт настройки](results/logs/latex_setup_report.md).

Статья занимает семь страниц в две колонки; публикация репозитория выполняется
пользователем. Архив `figures.zip` дублирует рисунки и исключён из Git.
