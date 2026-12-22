# Restaurant Tycoon

Обучающая игра по дисциплине «Проектирование информационных систем». Игрок управляет рестораном семь дней: закупает продукты, составляет меню и задаёт выпуск порций. Рекомендации считают метод Беллмана, имитация отжига и симплекс-метод.

## Запуск

Из корня репозитория:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python app/src/main.py
```

Подробности по данным и экспериментам — в [app/README.md](app/README.md).

## Тесты

```bash
python -B -m pytest -p no:cacheprovider app/tests
```

## Документация

- [Постановка и алгоритмы](docs/01_analysis.md)
- [Проектирование: требования, BPMN, UML, C4, данные и риски](docs/design/README.md)
