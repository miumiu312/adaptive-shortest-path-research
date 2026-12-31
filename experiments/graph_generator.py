
from src.graph import generate_graph, GRAPH_TYPES, SIZES


# Формирование набора графов для экспериментов
def make_dataset(seeds):
    dataset = []

    for graph_type, (obstacle_rate, diagonal_probability) in GRAPH_TYPES.items():
        for n in SIZES:
            for seed in seeds:
                graph, start, goal = generate_graph(
                    n,
                    obstacle_rate,
                    diagonal_probability,
                    seed
                )

                dataset.append({
                    "type": graph_type,
                    "size": n,
                    "seed": seed,
                    "graph": graph,
                    "start": start,
                    "goal": goal
                })

    return dataset


# Создание калибровочной выборки
def make_calibration_dataset():
    return make_dataset([100, 101])


# Создание независимой тестовой выборки
def make_test_dataset():
    return make_dataset([200, 201, 202])
