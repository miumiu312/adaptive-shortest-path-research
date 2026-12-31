
import heapq
import math

from src.graph import heuristic


# Основные параметры адаптивного поиска
LOW = 0.0009
HIGH = 0.0045

K_START = 4
K_MIN = 1
K_MAX = 12

MAX_K_CHANGE = 3

ALPHA_FINAL = 3
BETA_FINAL = 2


# Изменение K в зависимости от разницы оценок кандидатов
def update_k(current_k, gap, alpha=ALPHA_FINAL, beta=BETA_FINAL):
    if gap > HIGH:
        change = max(
            1,
            math.ceil(alpha * (gap / HIGH - 1))
        )

        change = min(change, MAX_K_CHANGE)

        return min(K_MAX, current_k + change)

    if gap < LOW:
        change = max(
            1,
            math.ceil(beta * (1 - gap / LOW))
        )

        change = min(change, MAX_K_CHANGE)

        return max(K_MIN, current_k - change)

    return current_k


# Ограниченный поиск с фиксированным или адаптивным K
def limited_search(
    graph,
    start,
    goal,
    adaptive=False,
    alpha=ALPHA_FINAL,
    beta=BETA_FINAL,
    fixed_k=4
):
    counter = 0

    current_k = K_START if adaptive else fixed_k

    distances = {start: 0.0}
    closed = set()

    main_queue = [
        (heuristic(start, goal), 0.0, counter, start)
    ]

    reserve_queue = []

    expanded = 0
    max_frontier = 1
    max_candidates = 0

    k_sum = 0
    k_steps = 0
    switches = 0
    expanded_steps = 0

    while main_queue or reserve_queue:

        # Возвращаем отложенные варианты,
        # если основной список закончился
        if not main_queue:
            activated = 0

            while reserve_queue and activated < current_k:
                item = heapq.heappop(reserve_queue)

                score, g_value, _, node = item

                if node in closed:
                    continue

                if g_value > distances.get(
                    node, float("inf")
                ) + 1e-12:
                    continue

                counter += 1

                heapq.heappush(
                    main_queue,
                    (score, g_value, counter, node)
                )

                activated += 1

        if not main_queue:
            break

        _, current_g, _, current = heapq.heappop(main_queue)

        if current in closed:
            continue

        if current_g > distances.get(
            current, float("inf")
        ) + 1e-12:
            continue

        # Цель достигнута
        if current == goal:
            return {
                "found": True,
                "length": current_g,
                "expanded": expanded,
                "expanded_states": expanded,
                "max_frontier": max_frontier,
                "max_candidates": max_candidates,
                "average_k": (
                    k_sum / k_steps if k_steps else current_k
                ),
                "switches": switches,
                "expanded_steps": expanded_steps
            }

        closed.add(current)
        expanded += 1

        candidates = []

        # Формирование списка соседних кандидатов
        for neighbor, weight in graph[current]:
            if neighbor in closed:
                continue

            new_g = current_g + weight

            if new_g < distances.get(
                neighbor, float("inf")
            ):
                score = new_g + heuristic(neighbor, goal)

                candidates.append(
                    (score, new_g, neighbor)
                )

        candidates.sort(key=lambda item: item[0])

        max_candidates = max(
            max_candidates, len(candidates)
        )

        if not candidates:
            continue

        old_k = current_k

        # Адаптивное изменение параметра K
        if adaptive and len(candidates) >= 2:
            first_score = candidates[0][0]
            second_score = candidates[1][0]

            gap = (
                (second_score - first_score)
                / max(abs(first_score), 1e-12)
            )

            # При большом разрыве выбираем
            # только лучшего кандидата
            if gap > HIGH:
                selected_count = 1
            else:
                selected_count = min(
                    current_k, len(candidates)
                )

            current_k = update_k(
                current_k, gap, alpha, beta
            )

        else:
            selected_count = min(
                current_k, len(candidates)
            )

        selected = candidates[:selected_count]
        rejected = candidates[selected_count:]

        # Добавление выбранных вариантов
        for score, new_g, neighbor in selected:
            distances[neighbor] = new_g

            counter += 1

            heapq.heappush(
                main_queue,
                (score, new_g, counter, neighbor)
            )

        # Остальные варианты отправляем в резерв
        for score, new_g, neighbor in rejected:
            distances[neighbor] = new_g

            counter += 1

            heapq.heappush(
                reserve_queue,
                (score, new_g, counter, neighbor)
            )

        # Сбор статистики адаптации
        if adaptive:
            k_sum += old_k
            k_steps += 1
            expanded_steps += 1

            if current_k != old_k:
                switches += 1

        max_frontier = max(
            max_frontier, len(main_queue)
        )

    # Путь не найден
    return {
        "found": False,
        "length": float("inf"),
        "expanded": expanded,
        "expanded_states": expanded,
        "max_frontier": max_frontier,
        "max_candidates": max_candidates,
        "average_k": (
            k_sum / k_steps if k_steps else current_k
        ),
        "switches": switches,
        "expanded_steps": expanded_steps
    }
