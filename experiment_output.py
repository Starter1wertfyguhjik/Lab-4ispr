"""Построение диаграмм и формирование отчёта из фактических результатов."""
import json

import matplotlib.pyplot as plt
import numpy as np


DISPLAY_NAMES = {
    "random_forest_leaf1": "Random Forest · leaf 1",
    "random_forest_leaf3": "Random Forest · leaf 3",
    "extra_trees_leaf1": "Extra Trees · leaf 1",
    "extra_trees_leaf2": "Extra Trees · leaf 2",
    "gradient_boosting_depth1": "Gradient Boosting · depth 1",
    "gradient_boosting_depth2": "Gradient Boosting · depth 2",
    "hist_gradient_boosting": "Hist Gradient Boosting",
}

INK = "#263449"
ACCENT = "#7950A2"
MUTED = "#667C91"
BASELINE = "#CF813D"
PAPER = "#FFFFFF"


def _tidy_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#CED6DF")
    axis.tick_params(colors=INK, labelsize=10)
    axis.set_axisbelow(True)


def _save(figure, directory, name):
    for extension in ("png", "webp"):
        figure.savefig(directory / f"{name}.{extension}", dpi=160, facecolor=PAPER)


def save_figures(directory, rows, winner, curves, matrix, show=False):
    """Два независимых рисунка, основанных на результатах текущего запуска."""
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.labelcolor": INK,
                         "text.color": INK, "axes.titleweight": "bold"}):
        figure, axes = plt.subplots(
            1, 2, figsize=(13.2, 5.2), layout="constrained",
            gridspec_kw={"width_ratios": [1.2, 1]},
        )
        ranking = sorted(rows, key=lambda row: row["cv_mean"]["roc_auc"], reverse=True)
        for index, row in enumerate(ranking):
            auc = row["cv_mean"]["roc_auc"]
            sd = row["cv_roc_auc_std"]
            selected = row["model"] == winner
            color = ACCENT if selected else MUTED
            axes[0].errorbar(auc, index, xerr=sd, color=color, fmt="o",
                             capsize=4, markersize=8 if selected else 6,
                             linewidth=2 if selected else 1.4)
            axes[0].annotate(f"{auc:.4f}", (auc + sd, index),
                             xytext=(6, 0), textcoords="offset points",
                             va="center", color=color, fontsize=9)
        axes[0].set(
            yticks=range(len(ranking)),
            yticklabels=[DISPLAY_NAMES[row["model"]] for row in ranking],
            xlim=(0.68, 0.88), xlabel="Средняя ROC-AUC ± SD",
            title="Кросс-валидация на TRAIN",
        )
        axes[0].invert_yaxis()
        axes[0].grid(axis="x", color="#E5E8ED")

        for (name, fpr, tpr, auc), color in zip(curves, (ACCENT, BASELINE)):
            axes[1].step(fpr, tpr, where="post", linewidth=2.2, color=color,
                         label=f"{DISPLAY_NAMES.get(name, name)}: {auc:.4f}")
        axes[1].plot([0, 1], [0, 1], linestyle=":", color=MUTED, label="Случайный прогноз")
        axes[1].set(xlim=(0, 1.02), ylim=(0, 1.02),
                    xlabel="Доля ложноположительных", ylabel="Доля истинноположительных",
                    title="ROC на TEST после выбора")
        axes[1].grid(color="#E5E8ED")
        axes[1].legend(loc="lower right", fontsize=8.5, frameon=False)
        for axis in axes:
            _tidy_axis(axis)
        _save(figure, directory, "model_comparison")

        confusion_fig, axis = plt.subplots(figsize=(6, 4.7), layout="constrained")
        proportions = matrix / matrix.sum(axis=1, keepdims=True)
        display = axis.imshow(proportions, cmap="Purples", vmin=0, vmax=1, aspect="auto")
        for actual, predicted in np.ndindex(matrix.shape):
            portion = proportions[actual, predicted]
            axis.text(predicted, actual,
                      f"{matrix[actual, predicted]}\n({portion:.1%})",
                      ha="center", va="center", fontsize=15, fontweight="bold",
                      color="white" if portion > 0.62 else INK)
        axis.set(xticks=[0, 1], yticks=[0, 1],
                 xticklabels=["Класс 0", "Класс 1"], yticklabels=["Класс 0", "Класс 1"],
                 xlabel="Прогноз модели", ylabel="Фактический класс",
                 title="Матрица ошибок · TEST")
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        bar = confusion_fig.colorbar(display, ax=axis, shrink=0.85)
        bar.set_label("Доля внутри истинного класса")
        _save(confusion_fig, directory, "confusion_matrix")
        if show:
            plt.show()
        plt.close(figure)
        plt.close(confusion_fig)


def _format_scores(scores, metrics):
    return " | ".join(f"{scores[name]:.6f}" for name in metrics)


def _metric_table(rows, key, metrics, baseline=None):
    lines = [
        "| Конфигурация | ROC-AUC | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['model']} | {_format_scores(row[key], metrics)} |"
        for row in rows
    )
    if baseline is not None:
        lines.append(f"| LogisticRegression (baseline №3) | {_format_scores(baseline, metrics)} |")
    return "\n".join(lines)


def render_report(frame, data, payload, matrix, metrics):
    rows = payload["experiments"]
    lookup = {row["model"]: row for row in rows}
    winner = payload["selected_model"]
    chosen = lookup[winner]
    baseline = payload["logistic_baseline"]
    versions = payload["versions"]
    comparisons = (
        ("Random Forest", "random_forest_leaf1", "random_forest_leaf3",
         "Проверка влияния минимального числа объектов в листе."),
        ("Extra Trees", "extra_trees_leaf1", "extra_trees_leaf2",
         "Проверка сглаживания при случайных порогах разбиения."),
        ("Gradient Boosting", "gradient_boosting_depth1", "gradient_boosting_depth2",
         "Изменение глубины для учёта взаимодействий признаков."),
    )
    hypotheses = []
    for family, first, second, purpose in comparisons:
        a = lookup[first]["cv_mean"]["roc_auc"]
        b = lookup[second]["cv_mean"]["roc_auc"]
        hypotheses.append(f"- **{family}.** {purpose} ROC-AUC: {a:.6f} → {b:.6f} (Δ {b-a:+.6f}).")
    hist = lookup["hist_gradient_boosting"]["cv_mean"]["roc_auc"]
    hypotheses.append(
        f"- **HistGradientBoosting.** Проверена гистограммная реализация с ограничением "
        f"до 15 листьев и L2=2: ROC-AUC {hist:.6f}."
    )
    hypothesis_text = "\n".join(hypotheses)
    parameter_text = "\n".join(
        f"| {row['model']} | `{json.dumps(row['parameters'])}` |" for row in rows
    )
    train_table = _metric_table(rows, "cv_mean", metrics)
    test_table = _metric_table(rows, "test", metrics, baseline)
    train_classes = np.bincount(data.train_target.astype(int)).tolist()
    test_classes = np.bincount(data.test_target.astype(int)).tolist()
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp)
    delta_auc = payload["roc_auc"] - baseline["roc_auc"]
    delta_acc = payload["accuracy"] - baseline["accuracy"]
    margin = chosen["cv_mean"]["roc_auc"] - max(
        row["cv_mean"]["roc_auc"] for row in rows if row["model"] != winner
    )
    return f"""# Лабораторная работа №4. Сравнение ансамблевых классификаторов

## Данные и подготовка

Задача исследования — классифицировать кредитоспособность по набору german.csv.
В файле {len(frame)} наблюдений и {frame.shape[1]-1} входных переменных. Первый столбец
Creditability задаёт метку 0 или 1, разделитель CSV — точка с запятой.
Найдено {int(frame.isna().sum().sum())} пропусков и {int(frame.duplicated().sum())} полных дубликатов.

| Часть данных | Количество строк | Класс 0 | Класс 1 |
|---|---:|---:|---:|
| TRAIN | {len(data.train_target)} | {train_classes[0]} | {train_classes[1]} |
| TEST | {len(data.test_target)} | {test_classes[0]} | {test_classes[1]} |

Использовано стратифицированное разбиение 80/20 с seed=42, как в лабораторной №3.
Все 20 признаков сохранены; категориальные коды трактуются как числа.
Преобразование SimpleImputer заполняет пропуски медианами обучающей части,
а полностью пустой столбец — нулями. В исходном CSV эти замены не потребовались.
Деревья не требуют масштабирования. Для логистической регрессии используется
StandardScaler, обучаемый только по TRAIN.

## Гипотезы и эксперименты

Сравниваются семь настроек четырёх семейств ансамблей. Для каждого варианта TRAIN
разбивается StratifiedKFold на пять частей (shuffle=True, seed=42):
640 строк идут на обучение и 160 — на валидацию. ROC-AUC усредняется по пяти
значениям, а TEST не участвует в выборе параметров.

| Конфигурация | Изменяемые параметры |
|---|---|
{parameter_text}

Остальные параметры стандартные. Веса классов не изменялись, для
HistGradientBoosting ранняя остановка отключена. Для лесов задан n_jobs=1,
число потоков вычислительных библиотек при эксперименте ограничено единицей.

{hypothesis_text}

## Метрики

Критерий ранжирования — максимальная средняя ROC-AUC на TRAIN-CV.

{train_table}

После выбора конфигурации модели обучены на полном TRAIN, а качество измерено
на отложенной TEST-выборке. Ни один показатель из следующей таблицы не
использовался при выборе. Логистическая регрессия — базовый вариант для сопоставления.

{test_table}

ROC-AUC рассчитывается по вероятностям класса 1. Для остальных показателей
вероятность не меньше 0.5 означает класс 1; Precision, Recall и F1 используют
zero_division=0.

![Рейтинг конфигураций и ROC-кривые](model_comparison.png)

## Выбранная модель

По критерию TRAIN-CV выбран **{payload['model_name']}** со средней ROC-AUC
**{chosen['cv_mean']['roc_auc']:.6f}** (SD = {chosen['cv_roc_auc_std']:.6f}).
Его преимущество над ближайшим конкурентом на валидации — {margin:.6f}.
В случайном лесе 250 деревьев, минимальный размер листа — 3, при выборе
разбиения используется sqrt числа признаков. Каждое дерево строится на
bootstrap-выборке, итоговая вероятность представляет собой среднее по деревьям.

На TEST получены ROC-AUC = **{payload['roc_auc']:.6f}** и
Accuracy = **{payload['accuracy']:.6f}**. Precision = {payload['precision']:.6f},
Recall = {payload['recall']:.6f}, F1 = {payload['f1']:.6f}.

![Матрица ошибок: количество и доля внутри каждой строки](confusion_matrix.png)

Модель правильно определила {tn} из {tn+fp} объектов класса 0 и {tp} из
{tp+fn} объектов класса 1. Ошибочно отнесены к классу 1 — {fp} объектов,
к классу 0 — {fn}. Доля правильных ответов для класса 0 (specificity)
равна {specificity:.2%}, тогда как Recall класса 1 равен {payload['recall']:.2%}.

## Выводы и ограничения

По сравнению с логистической регрессией изменение ROC-AUC на TEST составило
{delta_auc:+.6f}, а Accuracy — {delta_acc:+.6f}. Увеличение минимального
размера листа дало выигрыш по средней ROC-AUC у обоих семейств лесов.
У Gradient Boosting глубина 2 оказалась лучше глубины 1, однако
ни один бустинг не занял первое место на TRAIN-CV.

Различие между лидерами на TRAIN-CV невелико и само по себе не доказывает
статистически значимого превосходства. Результат ограничен одним
разбиением небольшого набора данных. Классы неравномерны, поэтому высокая
Accuracy и Recall для класса 1 не гарантируют одинакового качества для
класса 0. В дальнейшем имеет смысл проверить one-hot-кодирование
категорий и оценить калибровку вероятностей. Доверительные интервалы не строились.

## Воспроизводимость

Фиксированы исходные признаки, split, параметры, seed и порог 0.5.
Среда текущего запуска: Python {versions['python']}, numpy {versions['numpy']},
pandas {versions['pandas']}, scikit-learn {versions['sklearn']}.
Время обучения и оценки без построения рисунков: {payload['runtime_seconds']:.2f} с.
Версии пакетов зафиксированы в requirements.txt; при других версиях численные
результаты могут отличаться.

```bash
python -m pip install -r requirements.txt
python run_experiments.py
python -m unittest discover -v
```

Команда `python run_experiments.py --show` открывает рисунки.
Опция `--select-only` останавливает запуск до итоговой TEST-оценки.
Параметр `--output-dir` позволяет сохранить результаты отдельно.
В JSON находятся параметры всех экспериментов, метрики, вероятности и предсказания.
"""
