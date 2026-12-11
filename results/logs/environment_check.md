# Проверка окружения — этап 1

Дата отчёта: **11.12.2026**, часовой пояс пользователя Europe/Volgograd.
Проверено текущее окружение через `python` (3.12.10). Зависимости и драйверы
не устанавливались, виртуальное окружение не создавалось. Значения свободной
памяти и места ниже — снимок состояния, они меняются во время работы.

## Фактически обнаружено

| Параметр | Результат | Способ проверки |
| --- | --- | --- |
| ОС | Windows 11 по Python; версия 10.0.26300, build 26300.9974, 64 bit, DisplayVersion 26H2 | `platform.platform()`, реестр Windows |
| Особенность имени ОС | Реестр ProductName возвращает Windows 10 Pro; это расходится с идентификацией Python | `Get-ItemProperty` |
| PowerShell | 5.1.26100.9818 | `$PSVersionTable` |
| CPU | Intel Core i7-13650HX, 20 логических процессоров | реестр CPU, `os.cpu_count()` |
| ОЗУ, всего | 33 957 859 328 байт ≈ 31.63 ГиБ | WinAPI `GlobalMemoryStatusEx` |
| ОЗУ, доступно | 13 673 304 064 байт ≈ 12.73 ГиБ | тот же вызов |
| Диск проекта, всего | 1 022 920 593 408 байт ≈ 952.67 ГиБ | `shutil.disk_usage('.')` |
| Диск проекта, свободно | 77 677 543 424 байт ≈ 72.34 ГиБ | тот же вызов |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU | `nvidia-smi --query-gpu=...` |
| VRAM | 8188 МиБ всего, 7948 МиБ свободно на снимке | `nvidia-smi` |
| NVIDIA driver | 617.42, WDDM | `nvidia-smi` |
| CUDA driver capability | NVIDIA-SMI показывает CUDA UMD Version 13.4 | `nvidia-smi` |
| CUDA Toolkit | `nvcc` не найден в PATH; наличие Toolkit вне PATH не подтверждено | `shutil.which('nvcc')` |
| Python активный | CPython 3.12.10, AMD64, MSC 1943 | `python --version`, `sys.version` |
| Другой Python | 3.13.11; launcher выбирает 3.13 по умолчанию | `py -0p`, `py -3.13 --version` |
| Git | 2.52.0.windows.1 | `git --version` |
| pip | 26.3 для Python 3.12 | `python -m pip --version` |
| PyTorch / torchvision | не установлены в проверенном Python 3.12 | `importlib.metadata` |
| CUDA из PyTorch | проверить невозможно: PyTorch отсутствует | проверка пакета перед импортом |
| Jupyter | метапакет 1.1.1; модульный CLI работает | metadata, `python -m jupyter --version` |
| Notebook | 7.6.6; команда проверки версии проходит | `python -m notebook --version` |
| JupyterLab | 4.6.7 | `python -m jupyter --version` |
| ipykernel / nbformat | 7.4.0 / 5.11.1; импорт проходит | metadata и импорт |
| `jupyter` в PATH | не найден; использовать запуск через `python -m ...` | `shutil.which('jupyter')` |

Получение Win32_OperatingSystem/Processor/VideoController через `Get-CimInstance`
завершилось ошибкой «Отказано в доступе». Нужные сведения получены без повышения
прав через WinAPI, реестр, Python и NVIDIA-SMI. `Get-PSDrive` не предоставил
полезного значения свободного места; вместо него использован `shutil.disk_usage`.
Количество физических ядер не измерено; 20 — именно логические процессоры.

## Пакеты текущего Python 3.12

| Пакет | Найденная версия |
| --- | --- |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| scipy | 1.18.1 |
| tqdm | 4.70.1 |
| PyYAML | 6.0.4 |
| jupyter | 1.1.1 |
| notebook | 7.6.6 |
| jupyterlab | 4.6.7 |
| ipykernel | 7.4.0 |
| nbformat | 5.11.1 |
| torch, torchvision, transformers, opencv-python, h5py, pytest | не найдены |

Это сведения metadata, а не утверждение о совместимости всех установленных
библиотек. Дополнительно успешно импортированы ipykernel, nbformat и yaml.
Версии пакетов Python 3.13 не проверялись. Сервер Notebook и браузер не запускались;
проверены CLI и доступность библиотек, а не интерактивная сессия.

## Предлагаемая конфигурация

Использовать отдельное `.venv` на уже установленном **Python 3.12.10 x64**.
Явно выбирать `py -3.12`, потому что launcher по умолчанию использует Python 3.13.
Кандидат базовой GPU-пары — **torch 2.10.0 + torchvision 0.25.0, CUDA runtime 12.6**:
эта пара и CUDA-индекс опубликованы в [официальной инструкции PyTorch](https://pytorch.org/get-started/previous-versions/#v2100),
а Python 3.12 входит в диапазон поддержки пары в
[матрице torchvision](https://github.com/pytorch/vision/blob/main/README.md).
Это конкретный проверенный по документации вариант, не требование использовать
самую новую версию. Torchaudio проекту не нужен.

Драйвер поддерживает CUDA-приложения более ранних версий согласно
[правилам обратной совместимости NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).
Показатель CUDA 13.4 в NVIDIA-SMI описывает драйвер; он не доказывает наличие
CUDA Toolkit 13.4 или runtime PyTorch. Для готовых CUDA wheels отдельный Toolkit
обычно не нужен; он понадобится при сборке CUDA-расширений, которая пока не планируется.
Отсутствие `nvcc` само по себе не блокирует использование таких wheels.

Окончательная совместимость **обеих моделей**, `transformers` и прочих пакетов
не установлена: модели не загружались и smoke-инференс не запускался. На этапе 6
нужно выбрать официальный backend/revision, проверить требования и загрузку
весов, подтвердить штатную предобработку и затем зафиксировать проверенные версии.
Архивированный [официальный ZoeDepth](https://github.com/isl-org/ZoeDepth) требует
особого внимания к совместимости старого кода с выбранной средой. Новые зависимости
добавлять только при подтверждённой необходимости. Текущий `requirements.txt` —
перечень предполагаемых пакетов без произвольных ограничений версий, не lock-файл.

## Пригодность оборудования

RTX 4070 Laptop GPU с около 8 ГиБ VRAM выглядит подходящим кандидатом для
последовательной оценки моделей и дообучения декодера DAV2 Small при замороженном
энкодере. Однако **batch size 4 пока не подтверждён**: память зависит от
внутреннего разрешения сети, реализации и AMP. На этапе 7 измерить пиковую память
на реальном шаге и только затем подтвердить batch. При OOM объяснить ситуацию
и согласовать корректировку, не менять экспериментальный план молча.

ОЗУ достаточно для потоковой загрузки; доступно около 12.7 ГиБ, поэтому не следует
держать одновременно все RGB, глубины и множество копий в памяти. Свободные
72.3 ГиБ позволяют планировать работу с размеченной частью, но точный бюджет
скачивания, распаковки, окружения и предсказаний нужно рассчитать на этапе 2.
Не скачивать сырой полный NYU вместо запрошенной размеченной части. Время обучения
и инференса не измерялось; гарантии скорости или завершения 15 эпох нет.

## Инструкции настройки, если окружение подготавливается вручную

Для завершения этапа 1 ручные действия **не требуются**. Следующие команды —
инструкция для будущей настройки; в этой работе они **не выполнялись**.
Рабочая директория для всех команд — корень проекта (папка с `README.md`).
Установку всех ML-зависимостей лучше выполнять после уточнения backend на этапе 6.

1. Создать локальное окружение без изменения системного Python:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe --version
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   ```

   Ожидается `.venv` и Python 3.12.10. Активация и изменение ExecutionPolicy не нужны.

2. После подтверждения указанной базовой GPU-пары установить её из официального индекса:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
   .\.venv\Scripts\python.exe -m pip check
   .\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('runtime', torch.version.cuda); print('CUDA', torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); x=torch.ones(1, device='cuda'); print(x.cpu())"
   ```

   Ожидается пара 2.10.0/0.25.0 (возможен суффикс `+cu126`), runtime 12.6,
   CUDA=True, RTX 4070 Laptop GPU, `tensor([1.])` и отсутствие конфликтов pip.
   Если установка или проверка завершилась ошибкой, сохранить полный вывод;
   не считать CUDA работоспособной и не продолжать к обучению.

3. После аудита зависимостей моделей установить предварительный список и проверить:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   .\.venv\Scripts\python.exe -m jupyter --version
   .\.venv\Scripts\python.exe -m notebook --version
   .\.venv\Scripts\python.exe -m notebook
   ```

   Ожидается разрешение зависимостей без конфликтов и открытие Notebook с
   ядром локального окружения. Проверить выбор Python 3 из `.venv` в интерфейсе.
   Это ещё не проверка работы моделей. После успешной интеграции зафиксировать
   фактические версии и revisions для воспроизведения.

## Команды и операции, действительно выполненные при инициализации

- `python --version`, `git --version`, `nvidia-smi` и его CSV-запрос модели/VRAM/драйвера.
- `py -0p`, `py -3.13 --version`, `python -m pip --version`.
- `python -m jupyter --version`, `python -m notebook --version`.
- Импорт ipykernel, nbformat, yaml; проверка пакетов через `importlib.metadata`.
- Чтение сведений об ОС/CPU из реестра, `platform`, `os.cpu_count()`.
- `GlobalMemoryStatusEx` через ctypes и `shutil.disk_usage('.')`.
- Проверка расположения команд через `shutil.which`/`Get-Command`.

Не выполнены: pip install, создание venv, загрузка данных/весов, вычисления моделей,
CUDA tensor smoke-test (PyTorch отсутствует), запуск Jupyter-сервера и действия GitHub.

Проверки каркаса описаны в [отчёте об инициализации](initialization_report.md).
Для проверки `.gitignore` использован временный локальный Git-репозиторий, затем
удалён. Постоянный `.git` в корне проекта не создавался. Первоначальная служебная
папка проверки в системном TEMP также удалена после отказа в доступе из песочницы.
