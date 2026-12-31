
import heapq

from src.graph import heuristic


# Поиск кратчайшего пути алгоритмом A*
def astar(graph, start, goal):
    counter = 0

    distances = {start: 0.0}

    # Приоритет определяется суммой g и h
    queue = [
        (heuristic(start, goal), 0.0, counter, start)
    ]

    closed = set()
    expanded = 0

    max_queue = 1
    max_candidates = 0

    while queue:
        _, current_g, _, current = heapq.heappop(queue)

        # Пропуск уже обработанных вершин
        if current in closed:
            continue

        # Пропуск устаревших записей очереди
        if current_g > distances.get(current, float("inf")) + 1e-12:
            continue

        # Цель достигнута
        if current == goal:
            return {
                "found": True,
                "length": current_g,
                "expanded": expanded,
                "expanded_states": expanded,
                "max_frontier": max_queue,
                "max_candidates": max_candidates
            }

        closed.add(current)
        expanded += 1

        candidates = []

        # Обработка соседних вершин
        for neighbor, weight in graph[current]:
            if neighbor in closed:
                continue

            new_g = current_g + weight

            if new_g < distances.get(neighbor, float("inf")):
                distances[neighbor] = new_g

                score = new_g + heuristic(neighbor, goal)

                candidates.append(
                    (score, new_g, neighbor)
                )

        max_candidates = max(max_candidates, len(candidates))

        # Добавление кандидатов в очередь
        for score, new_g, neighbor in candidates:
            counter += 1

            heapq.heappush(
                queue,
                (score, new_g, counter, neighbor)
            )

        max_queue = max(max_queue, len(queue))

    # Путь не найден
    return {
        "found": False,
        "length": float("inf"),
        "expanded": expanded,
        "expanded_states": expanded,
        "max_frontier": max_queue,
        "max_candidates": max_candidates
    }
