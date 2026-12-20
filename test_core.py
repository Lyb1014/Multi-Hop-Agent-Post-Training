"""Synthetic tests. No study observations or external dependencies."""

import unittest
from metrics import answer_scores, parse_action
from reward import coverage, proposed, advantages, well_formed


class CoreTests(unittest.TestCase):
    def test_graph(self):
        slots = [("E0", "E1"), ("E1", "E2"), ("E2", "E3")]
        graph = [dict(id=i, entity_slots=s) for i, s in enumerate(slots)]
        names = {"E" + str(i): str(i) for i in range(4)}
        self.assertEqual(coverage(graph, names, {0: 1, 2: 1}), (1 / 3, 1 / 3))
        self.assertEqual(coverage(graph, names, {0: 1, 1: 1, 2: 1}), (1, 0))
        del names["E1"]
        self.assertEqual(coverage(graph, names, {0: 1, 1: 1, 2: 1}), (0, 1 / 3))

    def test_bounds(self):
        self.assertAlmostEqual(proposed(1, 1, 0, 1), 0.9)
        self.assertLess(proposed(0, 1, 0, 1), proposed(1, 0, 0, 0))
        with self.assertRaises(ValueError):
            proposed(1, 0.8, 0.8, 1)

    def test_advantages(self):
        self.assertEqual(advantages([0.2] * 8), [0.0] * 8)
        a = advantages([0, 0.1, 0.4, 1])
        for x, y in zip(a, advantages([0.1, 0.2, 0.5, 1.1])):
            self.assertAlmostEqual(x, y)

    def test_protocol(self):
        self.assertEqual(well_formed("Answer: X\nEvidence: Y [3]"), 1)
        self.assertEqual(well_formed("Answer:\nEvidence: Y"), 0)
        self.assertEqual(
            answer_scores("The Aegean Sea.", "aegean sea")["exact_match"], 1
        )
        self.assertEqual(parse_action("Answer: X")[0], "answer")
        with self.assertRaises(ValueError):
            parse_action("<tool_call>oops")


if __name__ == "__main__":
    unittest.main()
