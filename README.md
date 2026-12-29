# NEADS – автоматизирано изготвяне на графици за персонал (версия 1)

Това хранилище съдържа програмния код към дисертационния труд
„Автоматизация на управленски решения от оперативно ниво чрез самоусъвършенстващи се модели“
(Димитър Любчев, УНСС, катедра „Управление“, научен ръководител доц. Ангел Марчев).

Тук е първата версия на задачата за графици на персонала. В дисертацията тя е описана като казус „изготвяне на двуседмичен график на медицински сестри“. Кодът сравнява автоматично изготвените графици на три метода:

- **NEADS**: подобрената версия на NEAT, разработена от автора;
- **NEAT**: невроеволюционният алгоритъм NEAT в стандартната му реализация `neat-python`;
- **PSO**: метод на роя от частици, използван като независим метод за сравнение.

По избор могат да се пуснат и други методи за сравнение: генетичен алгоритъм (GA), EDA, ES, CMA-ES, CEM и PPO.

### Наименование: NEADS и Custom NEAT

В дисертацията методът се нарича **NEADS**. В програмния код е останало работното му име **Custom NEAT** (папка `custom_neat/`, ключ `neat_custom`). В резултатите той се отбелязва като `NEADS (Custom NEAT)`.

### Настройки

Настройките на NEADS са в `custom_neat/config-custom-nurse_v112.ini`, а на NEAT – в `original_neat/config-nurse_v5.ini`. Общите параметри на двата метода имат еднакви стойности. Различават се само параметрите на подобренията в NEADS: наследяване и от по-слабия родител, смесване на теглата при кръстосване, подмладяване на застоялите видове и запазване на най-добрите решения. Байесовата оптимизация на хиперпараметрите и уточняването на теглата чрез PSO не се използват, така че трите метода оценяват еднакъв брой графици.

> English summary: code accompanying the PhD thesis "Automation of operational-level management decisions through self-improving models" (UNWE, Sofia). Version 1 of the staff (nurse) rostering study, comparing NEADS (named Custom NEAT in the code), standard NEAT and PSO on a 20-nurse, 14-day instance with an equal budget of 40,000 evaluated schedules per run. Requires Python 3.11. Quick start: `pip install -r requirements.txt`, then `python main_experiments.py --config configs/quick_test.yaml`.

---

## Каква управленска задача се решава

Мениджърът трябва да състави график за 20 служители за 14 дни. Всеки ден всеки служител получава една от четири възможности: почивка, ранна смяна (E), дневна смяна (D) или късна смяна (L). Графикът трябва да спазва две групи изисквания.

1. **Правила за труда и договорите**: максимален брой смени от даден вид, граници на общото работно време, минимален и максимален брой поредни работни дни, минимален брой поредни почивни дни, максимален брой работни уикенди, предварително заявени почивни дни и забранени поредности (например след късна смяна не може да следва ранна).
2. **Цели на организацията и служителите**: да има нужния брой хора на всяка смяна и да се спазват желанията на служителите.

В тази версия всички изисквания се оценяват с наказателни точки. Нарушенията на правилата не забраняват графика, но тежат много повече от неспазените желания.

Качеството на графика се изразява с **наказателни точки**. Колкото по-малко са те, толкова по-добър е графикът. Всяко нарушение носи наказание с определена тежест. Липсата на служители на смяна тежи най-много (50 пъти тежестта, зададена във входните данни). Следват забранените поредности на смени (2000 точки на нарушение) и неспазените задължителни почивни дни (1500 точки). Тежестите са описани в началото на файла `nurse_rostering/evaluator.py`. За сравнение се използва и „нулев“ график, в който всички служители почиват.

Моделът не съставя графика наведнъж. Той го попълва клетка по клетка. При всяка стъпка невронната мрежа „вижда“ текущото състояние на графика и избира вида на смяната. Методите NEAT и NEADS търсят в процес, подобен на естествения подбор, мрежата, която води до най-добрите графици. За сравнение се използва и методът на роя от частици (PSO), който търси настройките на мрежа с фиксирана структура.

Входните данни са във файла `nurse_rostering/data/Instance3.txt`. Форматът му съвпада с този на сборника от тестови задачи за графици на персонала *Shift Scheduling Benchmark Instances* (Curtois и Qu, 2014).

---

## Структура на хранилището

| Папка / файл | Съдържание |
|---|---|
| `main_experiments.py` | **Основен файл за стартиране** на експеримента |
| `configs/experiment.yaml` | Основни настройки: методи, seeds, размер на популацията, брой поколения |
| `configs/quick_test.yaml` | Кратък тест, който завършва за около минута |
| `nurse_rostering/` | Описание на задачата: четене на данните, оценка на графика (`evaluator.py`), изграждане на графика от мрежата |
| `custom_neat/` | Реализация на NEADS (в кода: Custom NEAT) и нейните настройки (`config-custom-nurse_v112.ini`) |
| `original_neat/` | Стандартна реализация на NEAT (`neat-python`) и нейните настройки (`config-nurse_v5.ini`) |
| `genetic_algorithm/`, `swarm_optimization/`, `reinforcement_learning/` | Допълнителни методи за сравнение |
| `experiment_utils/` | Общ модул за стартиране, отпечатване и записване на резултатите. `summarize_results.py` пресмята обобщените резултати от дисертацията |
| `runs/` | Създава се автоматично. Тук се записват резултатите от всяко пускане |

---

## Инсталиране

Нужен е **Python 3.11**. Версиите на библиотеките са в `requirements.txt`.

С Anaconda (Windows):

```bash
conda create -n neads python=3.11 -y
conda activate neads
pip install -r requirements.txt
```

С обикновен Python:

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## Стартиране

Бърза проверка на инсталацията (около 1 минута, малък бюджет):

```bash
python main_experiments.py --config configs/quick_test.yaml
```

Пълен експеримент с настройките от `configs/experiment.yaml` (NEADS, NEAT и PSO; seeds от 0 до 20; 200 мрежи или частици и 200 поколения):

```bash
python main_experiments.py
```

Пълният експеримент отнема няколко часа. NEADS оценява графиците паралелно (`num_workers: 16` в `experiment.yaml`); на компютър с по-малко ядра намалете тази стойност. При еднакъв seed и еднакви настройки резултатите се повтарят.

Автоматични проверки:

```bash
cd custom_neat
python -m pytest tests
```

---

## Резултати

Всяко пускане създава папка в `runs/` с таблици, графики и точните настройки на всеки метод. Обобщението по всички seeds (най-добрият график, намерен през цялото пускане) се получава с:

```bash
python experiment_utils/summarize_results.py runs/<папка_на_пускането>
```

---

## Свързани хранилища

- [Планиране на софтуерен екип – версия 1](https://github.com/mitk0one/ga-software-team-planning)
- [Планиране на софтуерен екип – версия 2](https://github.com/mitk0one/ga-software-team-planning-v2)
- [Преместване на товари в склад](https://github.com/mitk0one/neads-warehouse-relocation)
- [Графици за персонал – версия 2](https://github.com/mitk0one/neads-staff-scheduling-v2)

---

## Използван чужд код

Папката `original_neat/` съдържа библиотеката [neat-python](https://github.com/CodeReclaimers/neat-python) (BSD 3-Clause лиценз). NEADS в `custom_neat/neat_custom/` е изграден върху нея. Вижте `THIRD_PARTY_NOTICES.md`.

## Лиценз

Собственият код на автора се разпространява под лиценз MIT (вж. `LICENSE`).

## Как да цитирате

Lyubchev, D. (2026) *NEADS – staff scheduling, version 1* [Software]. GitHub. Available at: https://github.com/mitk0one/neads-staff-scheduling-v1

## Литература

Curtois, T. and Qu, R. (2014) *Computational results on new staff scheduling benchmark instances*. Technical report. ASAP Research Group, School of Computer Science, University of Nottingham.

Stanley, K.O. and Miikkulainen, R. (2002) 'Evolving neural networks through augmenting topologies', *Evolutionary Computation*, 10(2), pp. 99–127. doi:10.1162/106365602320169811.
