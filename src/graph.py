
import math
import random
from collections import defaultdict


# Размеры графов для экспериментов
SIZES = [100, 150, 200]

# Типы графов:
# препятствия и вероятность добавления диагональных ребер
GRAPH_TYPES = {
    "Обычный": (0.00, 0.00),
    "Смешанный": (0.08, 0.25),
    "Плотный": (0.00, 0.55),
    "С препятствиями": (0.18, 0.10)
}


# Создание взвешенного графа
def generate_graph(n, obstacle_rate, diagonal_probability, seed):
    rng = random.Random(seed)

    blocked = set()

    # Генерация препятствий
    for r in range(n):
        for c in range(n):
            if rng.random() < obstacle_rate:
                blocked.add((r, c))

    start = (0, 0)
    goal = (n - 1, n - 1)

    # Сохраняем гарантированный маршрут
    for c in range(n):
        blocked.discard((0, c))

    for r in range(n):
        blocked.discard((r, n - 1))

    graph = defaultdict(list)

    # Добавление свободных вершин
    for r in range(n):
        for c in range(n):
            if (r, c) not in blocked:
                graph[(r, c)]

    # Добавление взвешенного ребра
    def add_edge(a, b):
        distance = math.dist(a, b)
        weight = distance * rng.uniform(1.0, 1.2)

        graph[a].append((b, weight))
        graph[b].append((a, weight))

    # Формирование связей между вершинами
    for r, c in list(graph.keys()):

        # Горизонтальные и вертикальные ребра
        for dr, dc in [(1, 0), (0, 1)]:
            nr, nc = r + dr, c + dc
            neighbor = (nr, nc)

            if neighbor in graph:
                add_edge((r, c), neighbor)

        # Диагональные ребра
        for dr, dc in [(1, 1), (1, -1)]:
            nr, nc = r + dr, c + dc
            neighbor = (nr, nc)

            if neighbor in graph and rng.random() < diagonal_probability:
                add_edge((r, c), neighbor)

    return dict(graph), start, goal


# Эвристическая оценка расстояния до цели
def heuristic(a, b):
    return math.dist(a, b)
