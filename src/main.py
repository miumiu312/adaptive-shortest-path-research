
# Главный модуль проекта для демонстрации работы алгоритмов поиска.

from src.graph import generate_graph
from src.dijkstra import dijkstra
from src.astar import astar
from src.adaptive_search import limited_search


# Параметры демонстрационного графа
SIZE = 100
OBSTACLE_RATE = 0.08
DIAGONAL_PROBABILITY = 0.25
SEED = 100

# Параметры адаптивного поиска
ALPHA = 3
BETA = 2
FIXED_K = 4


def print_results(name, result):
    # Вывод результатов выполнения алгоритма
    print(f"\nАлгоритм: {name}")
    print(f"Путь найден: {result['found']}")
    print(f"Длина пути: {result['length']}")
    print(f"Раскрыто вершин: {result['expanded']}")
    print(f"Максимальный размер очереди: {result['max_frontier']}")
    print(f"Максимальное количество кандидатов: {result['max_candidates']}")


def main():
    # Создание тестового графа
    graph = generate_graph(
        size=SIZE,
        obstacle_rate=OBSTACLE_RATE,
        diagonal_probability=DIAGONAL_PROBABILITY,
        seed=SEED,
    )

    # Начальная и конечная вершины
    start = (0, 0)
    goal = (SIZE - 1, SIZE - 1)

    print("Исследование алгоритмов поиска кратчайшего пути")
    print(f"Размер графа: {SIZE}")
    print(f"Вероятность препятствий: {OBSTACLE_RATE}")
    print(f"Вероятность диагональных рёбер: {DIAGONAL_PROBABILITY}")
    print(f"Начальная вершина: {start}")
    print(f"Конечная вершина: {goal}")

    # Поиск алгоритмом Дейкстры
    result_dijkstra = dijkstra(graph, start, goal)
    print_results("Дейкстра", result_dijkstra)

    # Поиск алгоритмом A*
    result_astar = astar(graph, start, goal)
    print_results("A*", result_astar)

    # Поиск с фиксированным значением K
    result_fixed = limited_search(
        graph,
        start,
        goal,
        adaptive=False,
        fixed_k=FIXED_K,
    )
    print_results(f"Поиск с фиксированным K={FIXED_K}", result_fixed)

    # Адаптивный поиск
    result_adaptive = limited_search(
        graph,
        start,
        goal,
        adaptive=True,
        alpha=ALPHA,
        beta=BETA,
    )
    print_results("Адаптивный поиск", result_adaptive)

    # Сравнение длины найденных путей
    print("\nСравнение результатов")
    print(f"Дейкстра: {result_dijkstra['length']}")
    print(f"A*: {result_astar['length']}")
    print(f"Фиксированный K: {result_fixed['length']}")
    print(f"Адаптивный поиск: {result_adaptive['length']}")


if __name__ == "__main__":
    main()
