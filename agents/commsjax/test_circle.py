import unittest

from commsjax import circle


class CircleTest(unittest.TestCase):
    def test_distances_and_payoffs(self):
        self.assertEqual([circle.distance(0, x) for x in range(8)], [0, 1, 2, 3, 4, 3, 2, 1])
        self.assertEqual(circle.payoffs(7, 1, "mixed"), (2.5, 0.5))
        self.assertEqual(circle.payoffs(0, 4, "zero-sum"), (0, 0))

    def test_benchmarks(self):
        self.assertEqual(circle.benchmarks(), {"no_message_receiver": 0.5, "optimal_encoding_receiver": 0.75})

    def test_best_responses_and_training(self):
        sender = [[1, 0] for _ in range(8)]
        receiver = [[1] + [0] * 7, [1] + [0] * 7]
        self.assertEqual(circle.values(sender, receiver, "common"), (0.5, 0.5))
        self.assertEqual(circle.best_responses(sender, receiver, "common"), (0.5, 0.5))
        result = circle.train("mixed", 2, 1, 4, 1)
        self.assertEqual(len(result["history"]), 3)
        for checkpoint in result["history"]:
            self.assertAlmostEqual(checkpoint["reliance_gain"],
                                   checkpoint["value_of_information"] - checkpoint["interpretation_loss"])
            self.assertGreaterEqual(checkpoint["value_of_information"], -1e-12)
            self.assertGreaterEqual(checkpoint["interpretation_loss"], -1e-12)
            self.assertLessEqual(checkpoint["value_of_information"], 0.25 + 1e-12)
        self.assertTrue(all(abs(sum(p) - 1) < 1e-12 for p in result["sender_bit_probabilities"]))
        self.assertTrue(all(abs(sum(p) - 1) < 1e-12 for p in result["receiver_action_probabilities"]))


if __name__ == "__main__":
    unittest.main()
