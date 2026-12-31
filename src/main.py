
from src.graph import generate_graph
from src.dijkstra import dijkstra
from src.astar import astar
from src.adaptive_search import limited_search


# Параметры тестового графа
SIZE = 100
OBSTACLE_RATE = 0.08
DIAGONAL_PROBABILITY = 0.25
SEED = 100


# Генерация графа
graph, start, goal = generate_graph(
    SIZE,
    OBSTACLE_RATE,
    DIAGONAL_PROBABILITY,
    SEED
)


# Запуск алгоритмов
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
        adaptive=True
    )
}


# Сравнение результатов
print("Сравнение алгоритмов поиска")
print("-" * 60)

for name, function in algorithms.items():
    result = function()

    print(f"\nАлгоритм: {name}")
    print(f"Путь найден: {result['found']}")
    print(f"Длина пути: {result['length']}")
    print(f"Раскрыто вершин: {result['expanded']}")
    print(f"Максимальная очередь: {result['max_frontier']}")
    print(f"Максимум кандидатов: {result['max_candidates']}")

    if "average_k" in result:
        print(f"Среднее K: {result['average_k']}")
        print(f"Переключения K: {result['switches']}")
