
import heapq
import itertools
import math

from src.graph import heuristic


LOW = 0.0009
HIGH = 0.0045

K_START = 4
K_MIN = 1
K_MAX = 12

MAX_K_CHANGE = 3

ALPHA_FINAL = 3
BETA_FINAL = 2


def calculate_heuristic(start, goal):
    # Для координатных вершин используется евклидово расстояние.
    # Для остальных идентификаторов используется нулевая эвристика.

    if not isinstance(start, (tuple, list)):
        return 0.0

    if not isinstance(goal, (tuple, list)):
        return 0.0

    if len(start) != 2 or len(goal) != 2:
        return 0.0

    if not all(
        isinstance(value, (int, float))
        for value in (*start, *goal)
    ):
        return 0.0

    return heuristic(start, goal)


def get_neighbors(graph, node):
    # Получение соседей независимо от формата хранения графа.

    neighbors = graph.get(node, {})

    if isinstance(neighbors, dict):
        return neighbors.items()

    if isinstance(neighbors, (list, tuple)):
        result = []

        for edge in neighbors:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise ValueError(
                    f"Некорректное описание ребра для вершины {node}: {edge}"
                )

            neighbor, weight = edge
            result.append((neighbor, weight))

        return result

    raise TypeError(
        f"Неподдерживаемый формат списка соседей вершины {node}"
    )


def update_k(
    current_k,
    gap,
    alpha=ALPHA_FINAL,
    beta=BETA_FINAL
):
    # Изменение размера поискового набора K.

    if gap < LOW:
        new_k = current_k + min(alpha, MAX_K_CHANGE)

    elif gap > HIGH:
        new_k = current_k - min(beta, MAX_K_CHANGE)

    else:
        new_k = current_k

    return max(K_MIN, min(K_MAX, new_k))


def limited_search(
    graph,
    start,
    goal,
    adaptive=False,
    alpha=ALPHA_FINAL,
    beta=BETA_FINAL,
    fixed_k=4
):
    # Проверка наличия начальной и конечной вершин.

    if start not in graph or goal not in graph:
        return {
            "found": False,
            "length": math.inf,
            "path": [],
            "expanded": 0,
            "expanded_states": [],
            "max_frontier": 0,
            "max_candidates": 0,
            "average_k": 0.0,
            "switches": 0,
            "expanded_steps": []
        }

    # Обработка совпадающих начальной и конечной вершин.

    if start == goal:
        return {
            "found": True,
            "length": 0.0,
            "path": [start],
            "expanded": 0,
            "expanded_states": [],
            "max_frontier": 1,
            "max_candidates": 0,
            "average_k": float(
                K_START if adaptive else fixed_k
            ),
            "switches": 0,
            "expanded_steps": []
        }

    counter = itertools.count()

    main_queue = []
    reserve_queue = []

    distances = {start: 0.0}
    parents = {start: None}

    initial_h = calculate_heuristic(start, goal)

    heapq.heappush(
        main_queue,
        (initial_h, 0.0, next(counter), start)
    )

    # Начальное значение K.

    current_k = (
        K_START
        if adaptive
        else max(K_MIN, min(K_MAX, fixed_k))
    )

    expanded_states = []
    expanded_set = set()
    expanded_steps = []

    expanded = 0
    max_frontier = 1
    max_candidates = 0

    switches = 0
    k_history = []

    while main_queue or reserve_queue:

        # Возвращение резервных кандидатов в основной поиск.

        if not main_queue:
            activated = 0

            while reserve_queue and activated < current_k:
                candidate = heapq.heappop(reserve_queue)

                score, distance, _, node = candidate

                if distance != distances.get(node, math.inf):
                    continue

                if node in expanded_set:
                    continue

                heapq.heappush(
                    main_queue,
                    (
                        score,
                        distance,
                        next(counter),
                        node
                    )
                )

                activated += 1

        if not main_queue:
            break

        score, current_distance, _, current = heapq.heappop(
            main_queue
        )

        # Пропуск устаревших записей очереди.

        if current_distance != distances.get(
            current,
            math.inf
        ):
            continue

        if current in expanded_set:
            continue

        expanded_set.add(current)
        expanded_states.append(current)
        expanded += 1

        k_history.append(current_k)

        expanded_steps.append({
            "step": expanded,
            "vertex": current,
            "k": current_k,
            "frontier": len(main_queue) + len(reserve_queue)
        })

        # Проверка достижения целевой вершины.

        if current == goal:
            path = []
            node = goal

            while node is not None:
                path.append(node)
                node = parents[node]

            path.reverse()

            average_k = (
                sum(k_history) / len(k_history)
                if k_history
                else 0.0
            )

            return {
                "found": True,
                "length": current_distance,
                "path": path,
                "expanded": expanded,
                "expanded_states": expanded_states,
                "max_frontier": max_frontier,
                "max_candidates": max_candidates,
                "average_k": average_k,
                "switches": switches,
                "expanded_steps": expanded_steps
            }

        candidates = []

        # Получение соседей текущей вершины.

        for neighbor, weight in get_neighbors(graph, current):

            if weight < 0:
                raise ValueError(
                    "Алгоритм не поддерживает отрицательные веса рёбер."
                )

            new_distance = current_distance + weight

            if new_distance >= distances.get(
                neighbor,
                math.inf
            ):
                continue

            distances[neighbor] = new_distance
            parents[neighbor] = current

            estimate = calculate_heuristic(neighbor, goal)
            candidate_score = new_distance + estimate

            candidates.append((
                candidate_score,
                new_distance,
                next(counter),
                neighbor
            ))

        candidates.sort(key=lambda item: item[0])

        max_candidates = max(
            max_candidates,
            len(candidates)
        )

        if not candidates:
            max_frontier = max(
                max_frontier,
                len(main_queue) + len(reserve_queue)
            )
            continue

        # Адаптация K на основе разницы двух лучших оценок.

        if adaptive and len(candidates) >= 2:
            first_score = candidates[0][0]
            second_score = candidates[1][0]

            gap = (
                (second_score - first_score)
                / max(abs(first_score), 1e-12)
            )

            new_k = update_k(
                current_k,
                gap,
                alpha,
                beta
            )

            if new_k != current_k:
                switches += 1
                current_k = new_k

        # Распределение кандидатов между двумя очередями.

        selected_count = min(
            current_k,
            len(candidates)
        )

        for index, candidate in enumerate(candidates):

            score, distance, _, node = candidate

            queue_item = (
                score,
                distance,
                next(counter),
                node
            )

            if index < selected_count:
                heapq.heappush(
                    main_queue,
                    queue_item
                )
            else:
                heapq.heappush(
                    reserve_queue,
                    queue_item
                )

        max_frontier = max(
            max_frontier,
            len(main_queue) + len(reserve_queue)
        )

    # Формирование результата, если путь не найден.

    average_k = (
        sum(k_history) / len(k_history)
        if k_history
        else 0.0
    )

    return {
        "found": False,
        "length": math.inf,
        "path": [],
        "expanded": expanded,
        "expanded_states": expanded_states,
        "max_frontier": max_frontier,
        "max_candidates": max_candidates,
        "average_k": average_k,
        "switches": switches,
        "expanded_steps": expanded_steps
    }
