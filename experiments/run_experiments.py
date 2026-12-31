
import time
import tracemalloc
import math
import pandas as pd

from src.dijkstra import dijkstra
from src.astar import astar
from src.adaptive_search import limited_search
from experiments.graph_generator import (
    make_calibration_dataset,
    make_test_dataset
)


# Параметры калибровки
ALPHA_VALUES = [0.5, 1, 2, 3]
BETA_VALUES = [0.5, 1, 2, 3]

ALPHA_FINAL = 3
BETA_FINAL = 2


# Замер времени и пикового потребления памяти
def measured_run(function):
    tracemalloc.start()
    start_time = time.perf_counter()

    result = function()

    elapsed = (time.perf_counter() - start_time) * 1000

    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    result["time_ms"] = elapsed
    result["memory_kb"] = peak_memory / 1024

    return result


# Калибровка параметров alpha и beta
def calibrate():
    print("Формирование калибровочной выборки...")

    calibration_data = make_calibration_dataset()
    calibration_results = []

    for alpha in ALPHA_VALUES:
        for beta in BETA_VALUES:
            deviations = []
            expanded_values = []
            times = []
            failed = 0

            for item in calibration_data:
                graph = item["graph"]
                start = item["start"]
                goal = item["goal"]

                optimum = dijkstra(
                    graph, start, goal
                )["length"]

                t0 = time.perf_counter()

                result = limited_search(
                    graph,
                    start,
                    goal,
                    adaptive=True,
                    alpha=alpha,
                    beta=beta
                )

                elapsed = (
                    time.perf_counter() - t0
                ) * 1000

                times.append(elapsed)
                expanded_values.append(
                    result["expanded"]
                )

                if result["found"] and optimum > 0:
                    deviation = (
                        (result["length"] - optimum)
                        / optimum
                        * 100
                    )

                    deviations.append(deviation)
                else:
                    failed += 1

            calibration_results.append({
                "alpha": alpha,
                "beta": beta,
                "Время, мс": sum(times) / len(times),
                "Раскрыто вершин": (
                    sum(expanded_values)
                    / len(expanded_values)
                ),
                "Среднее отклонение, %": (
                    sum(deviations) / len(deviations)
                    if deviations else float("nan")
                ),
                "Максимальное отклонение, %": (
                    max(deviations)
                    if deviations else float("nan")
                ),
                "Не найдено путей": failed
            })

    calibration_df = pd.DataFrame(
        calibration_results
    )

    calibration_df = calibration_df.sort_values(
        [
            "Максимальное отклонение, %",
            "Среднее отклонение, %"
        ]
    )

    calibration_df.to_csv(
        "calibration_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nРезультаты калибровки:")
    print(calibration_df.round(3).to_string(index=False))

    return calibration_df


# Проведение независимых тестовых экспериментов
def run_tests():
    print("\nФормирование тестовой выборки...")

    test_data = make_test_dataset()
    test_results = []

    for index, item in enumerate(test_data, 1):
        graph = item["graph"]
        start = item["start"]
        goal = item["goal"]

        optimum = dijkstra(
            graph, start, goal
        )["length"]

        algorithms = {
            "Дейкстра": lambda: dijkstra(
                graph, start, goal
            ),

            "A*": lambda: astar(
                graph, start, goal
            ),

            "Фиксированный K=4": lambda: limited_search(
                graph,
                start,
                goal,
                adaptive=False,
                fixed_k=4
            ),

            "Адаптивный K": lambda: limited_search(
                graph,
                start,
                goal,
                adaptive=True,
                alpha=ALPHA_FINAL,
                beta=BETA_FINAL
            )
        }

        for algorithm_name, function in algorithms.items():
            result = measured_run(function)

            if result["found"] and optimum > 0:
                deviation = (
                    (result["length"] - optimum)
                    / optimum
                    * 100
                )
            else:
                deviation = float("nan")

            test_results.append({
                "Тип графа": item["type"],
                "Размер": item["size"],
                "Seed": item["seed"],
                "Алгоритм": algorithm_name,
                "Время, мс": result["time_ms"],
                "Память, КБ": result["memory_kb"],
                "Раскрыто вершин": result["expanded"],
                "Макс. очередь": result["max_frontier"],
                "Макс. кандидатов": result["max_candidates"],
                "Среднее K": result.get("average_k"),
                "Переключения K": result.get("switches"),
                "Отклонение, %": deviation,
                "Путь найден": result["found"]
            })

        if index % 4 == 0:
            print(
                f"Обработано графов: {index} "
                f"из {len(test_data)}"
            )

    results_df = pd.DataFrame(test_results)

    # Итоговое сравнение алгоритмов
    summary = (
        results_df
        .groupby("Алгоритм")
        .agg({
            "Время, мс": "mean",
            "Память, КБ": "mean",
            "Раскрыто вершин": "mean",
            "Отклонение, %": "mean",
            "Путь найден": "sum"
        })
        .reset_index()
    )

    # Сравнение по типам графов
    by_type = (
        results_df
        .groupby(["Тип графа", "Алгоритм"])
        .agg({
            "Время, мс": "mean",
            "Раскрыто вершин": "mean",
            "Отклонение, %": "mean"
        })
        .reset_index()
    )

    # Сравнение по размерам графов
    by_size = (
        results_df
        .groupby(["Размер", "Алгоритм"])
        .agg({
            "Время, мс": "mean",
            "Раскрыто вершин": "mean",
            "Отклонение, %": "mean"
        })
        .reset_index()
    )

    # Сохранение таблиц
    results_df.to_csv(
        "test_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_csv(
        "summary_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    by_type.to_csv(
        "comparison_by_type.csv",
        index=False,
        encoding="utf-8-sig"
    )

    by_size.to_csv(
        "comparison_by_size.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nОбщее сравнение алгоритмов:")
    print(summary.round(3).to_string(index=False))

    print("\nСравнение по типам графов:")
    print(by_type.round(3).to_string(index=False))

    print("\nСравнение по размерам:")
    print(by_size.round(3).to_string(index=False))


# Основной запуск экспериментов
if __name__ == "__main__":
    calibrate()
    run_tests()
