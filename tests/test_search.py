
import unittest

from src.dijkstra import dijkstra
from src.astar import astar
from src.adaptive_search import limited_search


class TestSearchAlgorithms(unittest.TestCase):

    # Общий тестовый граф с координатными вершинами
    def setUp(self):
        self.graph = {
            (0, 0): [((1, 0), 2), ((0, 1), 5)],
            (1, 0): [((0, 0), 2), ((0, 1), 1), ((1, 1), 4)],
            (0, 1): [((0, 0), 5), ((1, 0), 1), ((1, 1), 2)],
            (1, 1): [((1, 0), 4), ((0, 1), 2)]
        }

        self.start = (0, 0)
        self.goal = (1, 1)

    # Проверка алгоритма Дейкстры
    def test_dijkstra(self):
        result = dijkstra(
            self.graph,
            self.start,
            self.goal
        )

        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["length"], 5)

    # Проверка алгоритма A*
    def test_astar(self):
        result = astar(
            self.graph,
            self.start,
            self.goal
        )

        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["length"], 5)

    # Проверка адаптивного поиска
    def test_adaptive_search(self):
        result = limited_search(
            self.graph,
            self.start,
            self.goal,
            adaptive=True
        )

        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["length"], 5)

    # Проверка ограниченного поиска с фиксированным K
    def test_fixed_k_search(self):
        result = limited_search(
            self.graph,
            self.start,
            self.goal,
            adaptive=False,
            fixed_k=4
        )

        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["length"], 5)

    # Проверка ситуации, когда путь отсутствует
    def test_no_path(self):
        graph = {
            0: [(1, 2)],
            1: [(0, 2)],
            2: []
        }

        result = dijkstra(graph, 0, 2)

        self.assertFalse(result["found"])

    # Проверка адаптивного поиска при отсутствии пути
    def test_adaptive_no_path(self):
        graph = {
            0: [(1, 2)],
            1: [(0, 2)],
            2: []
        }

        result = limited_search(
            graph,
            0,
            2,
            adaptive=True
        )

        self.assertFalse(result["found"])


if __name__ == "__main__":
    unittest.main()
