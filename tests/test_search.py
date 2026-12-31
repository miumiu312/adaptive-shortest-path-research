
import unittest

from src.dijkstra import dijkstra
from src.astar import astar
from src.adaptive_search import limited_search


class TestSearchAlgorithms(unittest.TestCase):

    # Проверка алгоритма Дейкстры
    def test_dijkstra(self):
        graph = {
            0: [(1, 2), (2, 5)],
            1: [(0, 2), (2, 1), (3, 4)],
            2: [(0, 5), (1, 1), (3, 2)],
            3: [(1, 4), (2, 2)]
        }

        result = dijkstra(graph, 0, 3)

        self.assertTrue(result["found"])
        self.assertEqual(result["length"], 5)

    # Проверка алгоритма A*
    def test_astar(self):
        graph = {
            0: [(1, 2), (2, 5)],
            1: [(0, 2), (2, 1), (3, 4)],
            2: [(0, 5), (1, 1), (3, 2)],
            3: [(1, 4), (2, 2)]
        }

        result = astar(graph, 0, 3)

        self.assertTrue(result["found"])
        self.assertEqual(result["length"], 5)

    # Проверка адаптивного поиска
    def test_adaptive_search(self):
        graph = {
            0: [(1, 2), (2, 5)],
            1: [(0, 2), (2, 1), (3, 4)],
            2: [(0, 5), (1, 1), (3, 2)],
            3: [(1, 4), (2, 2)]
        }

        result = limited_search(
            graph,
            0,
            3,
            adaptive=True
        )

        self.assertTrue(result["found"])
        self.assertGreater(result["length"], 0)

    # Проверка ограниченного поиска с фиксированным K
    def test_fixed_k_search(self):
        graph = {
            0: [(1, 2), (2, 5)],
            1: [(0, 2), (2, 1), (3, 4)],
            2: [(0, 5), (1, 1), (3, 2)],
            3: [(1, 4), (2, 2)]
        }

        result = limited_search(
            graph,
            0,
            3,
            adaptive=False,
            fixed_k=4
        )

        self.assertTrue(result["found"])
        self.assertGreater(result["length"], 0)

    # Проверка графа без пути к цели
    def test_no_path(self):
        graph = {
            0: [(1, 2)],
            1: [(0, 2)],
            2: []
        }

        result = dijkstra(graph, 0, 2)

        self.assertFalse(result["found"])


if __name__ == "__main__":
    unittest.main()
