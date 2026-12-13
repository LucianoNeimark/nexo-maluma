import unittest

from nexo.placement import Link, Node, choose_pair


class PlacementTests(unittest.TestCase):
    def test_respects_direction_and_memory_even_when_reverse_is_faster(self):
        a, b = Node("a", 7, 1), Node("b", 3, 10)
        links = {("a", "b"): Link(50, 10), ("b", "a"): Link(1, 100)}
        self.assertEqual(choose_pair([a, b], links, 7, 3, 10), (a, b))
        del links["a", "b"]
        with self.assertRaises(ValueError):
            choose_pair([a, b], links, 7, 3, 10)

    def test_time_tradeoff(self):
        a, b, c = (Node(n, 10_000_000, v) for n, v in (("a", 1), ("b", 2), ("c", 1)))
        links = {("a", "b"): Link(4, 8), ("a", "c"): Link(1, 80)}
        # b saves 5 ms of compute on 10 MB but pays 3 ms extra RTT and 0.9 ms/kB.
        self.assertEqual(choose_pair([a, b, c], links, 1, 10_000_000, 2000), (a, b))
        self.assertEqual(choose_pair([a, b, c], links, 1, 10_000_000, 3000), (a, c))
        self.assertEqual(choose_pair([a, b, c], links, 1, 100, 0), (a, c))

    def test_ties_and_distinct_workers(self):
        a, b = Node("a", 10, 1), Node("b", 10, 1)
        links = {("b", "a"): Link(1, 8), ("a", "b"): Link(1, 8)}
        self.assertEqual(choose_pair([b, a], links, 1, 1, 1), (a, b))
        for edges in ({}, {("a", "a"): Link(0, 8)}):
            with self.assertRaises(ValueError):
                choose_pair([a, b], edges, 1, 1, 1)

    def test_rejects_invalid_inputs(self):
        a, b = Node("a", 10, 1), Node("b", 10, 1)
        for bad in (Link(-1, 1), Link(float("nan"), 1), Link(0, 0), Link(1, float("inf"))):
            with self.subTest(link=bad), self.assertRaises(ValueError):
                choose_pair([a, b], {("a", "b"): bad}, 1, 1, 1)
        links = {("a", "b"): Link(0, 1)}
        for bad in (a, Node("b", -1, 1), Node("b", 1, 0), Node("b", 1, float("nan"))):
            with self.subTest(node=bad), self.assertRaises(ValueError):
                choose_pair([a, bad], links, 1, 1, 1)
        for size in (-1, 1.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                choose_pair([a, b], links, 1, 1, size)
