# Этап 4: Dataset и общая предобработка

## Контракт данных

`NYUDepthDataset(split, transform=None, root=...)` читает `train.csv`, `val.csv`
или `test.csv` из `data/manifests/` и обращается к исходному файлу
`data/raw/nyu_depth_v2_labeled.mat`. Размеры manifests: 695, 100, 654.
Файл открывается лениво отдельно в каждом процессе; handle не сериализуется при
Windows spawn. При fork с уже открытым у родителя handle выдаётся явная ошибка;
следует использовать spawn или закрыть dataset до fork. Закрывать handle можно
через `dataset.close()`. Весь датасет в память не загружается.

HDF5 хранит RGB как `(N,3,640,480)` и глубину как `(N,640,480)`. При чтении
оси преобразуются в RGB HWC и глубину HW. Каждый элемент выдаёт словарь:

- `rgb`: `torch.uint8`, `(3,H,W)`, RGB в диапазоне 0–255 без нормализации;
- `depth`: `torch.float32`, `(1,480,640)`, исходные значения в метрах;
- `mask`: `torch.bool`, `(1,480,640)`, конечные значения глубины `0 < d <= 10`;
- `image_id`, `scene_id`: строки из manifest.

## Преобразования

`DepthTransform(rgb_size=(640,480), training=False, flip_probability=0.5)`
принимает размер как `(ширина, высота)`. Поддерживаются 640×480, 480×360,
320×240, 160×120 и 80×60; для уменьшения RGB используется `cv2.INTER_AREA`.
Обучающее отражение включается явно `training=True` и применяется к RGB,
глубине и маске синхронно. Dataset запрещает такой transform для val/test.
Вероятность по умолчанию 0,5; генератор — PyTorch, поэтому для воспроизведения
нужно задавать seed и использовать генератор DataLoader. По умолчанию Dataset
не включает отражение: его необходимо явно запросить для Train.

При оценке GT и маска всегда сохраняют размер и значения исходного файла.
Функция `resize_prediction(prediction, reference)` приводит предсказание к двум
последним измерениям reference через `torch.nn.functional.interpolate` с
`mode='bilinear'`, `align_corners=False`. Данные reference не участвуют в калибровке.
Модельная нормализация и внутренний resize не заданы: они будут уточнены после
выбора backend на этапе 6. Для loss этапа 5 маска должна применяться на сетке
GT, например после приведения предсказания к её размеру; глубину и маску не
нужно изменять в Dataset. Согласованность этой схемы с backend проверить отдельно.

## Пример (из корня проекта)

```python
from torch.utils.data import DataLoader
from src.dataset import NYUDepthDataset
from src.transforms import DepthTransform

# Для Windows создавайте DataLoader с workers внутри if __name__ == '__main__':
dataset = NYUDepthDataset('val', DepthTransform(rgb_size=(320, 240)))
loader = DataLoader(dataset, batch_size=2, num_workers=0)
batch = next(iter(loader))
dataset.close()
```

В batch `rgb` имеет форму `(2,3,240,320)`, GT и mask — `(2,1,480,640)`.
Test не использовался для выбора гиперпараметров и checkpoint.

## Фактическое окружение и проверки

В существующую `.venv` на Python 3.12.10 установлены официальные CUDA wheels
`torch==2.10.0+cu126` и `torchvision==0.25.0+cu126` из
`https://download.pytorch.org/whl/cu126`. `torch.version.cuda` сообщает 12.6;
`torch.cuda.is_available()` вернул True, устройство — NVIDIA GeForce RTX 4070
Laptop GPU. Вычисление `x*x+1` для `[1, 2, 3]` на CUDA вернуло `[2, 5, 10]`.

Проверенные версии: numpy 2.5.5, h5py 3.16.0, opencv-python 5.1.0.95,
scipy 1.18.1, pytest 9.2.0, matplotlib 3.11.2, Pillow 13.0.0. `pip check`:
конфликтов нет. Это снимок проверенного окружения, а не утверждение о совместимости
с ещё не выбранными backend моделей; `requirements.txt` не является lock-файлом.
Глобальное окружение и настройки прокси не изменялись.

Выполнены `python -m pytest -q -p no:cacheprovider --basetemp=tests/pytest-temp`
из `.venv`: **24 passed**. В том числе проверены размеры всех выборок, реальное
содержимое RGB и GT в исходном HDF5, порядок каналов, типы, пять RGB-размеров,
неизменность GT/маски, маска и граничные значения, синхронное отражение,
билинейная интерполяция, повторное чтение и переподключение файла, сериализация,
DataLoader с двумя Windows spawn workers после чтения в родительском процессе.
Отдельно проверена реальная пачка из двух объектов для RGB 320×240, с формами
и типами, указанными выше. Тесты были запущены вне ограничений песочницы на
временные файлы. Никаких весов моделей не загружалось.
