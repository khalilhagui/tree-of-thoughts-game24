import unittest
from fractions import Fraction

from src.evaluator import AttemptStatus, evaluate_attempt
from src.game24 import validate_expression


class Game24ValidationTests(unittest.TestCase):
    def test_valid_operations_and_division(self):
        self.assertTrue(validate_expression("(10 - 4) * (13 - 9)", [4, 9, 10, 13]).valid)
        self.assertTrue(validate_expression("8 / (3 - 8 / 3)", [3, 3, 8, 8]).valid)

    def test_rejects_wrong_number_usage(self):
        result = validate_expression("6 * 4", [1, 2, 3, 4])
        self.assertEqual(result.reason, "number_usage_mismatch")

    def test_rejects_wrong_result(self):
        self.assertEqual(validate_expression("1 + 2 + 3 + 4", [1, 2, 3, 4]).reason, "wrong_result")

    def test_negative_intermediate_is_allowed(self):
        self.assertTrue(validate_expression("(1 - 3) * (4 - 16)", [1, 3, 4, 16]).valid)

    def test_rejects_division_by_zero_and_syntax(self):
        self.assertEqual(validate_expression("1 / (2 - 2)", [1, 2, 2, 3]).reason, "division_by_zero")
        self.assertEqual(validate_expression("__import__('os')", [1, 2, 3, 4]).reason, "invalid_expression")

    def test_fraction_precision(self):
        result = validate_expression("(1 / 3) * 72", [1, 3, 72, 1])
        self.assertEqual(result.value, Fraction(24))

    def test_rejects_floats_and_unsupported_operators(self):
        self.assertEqual(validate_expression("24.0", [24], 24).reason, "invalid_expression")
        self.assertEqual(validate_expression("2 ** 10", [2, 10, 3, 4], 24).reason, "invalid_expression")

    def test_repeated_numbers_must_match_exactly(self):
        self.assertTrue(validate_expression("8 / (3 - 8 / 3)", [3, 3, 8, 8]).valid)
        self.assertEqual(
            validate_expression("8 / (3 - 8 / 3)", [3, 8, 8, 8]).reason,
            "number_usage_mismatch",
        )

    def test_evaluator_distinguishes_attempt_outcomes(self):
        valid = evaluate_attempt("(10 - 4) * (13 - 9)", [4, 9, 10, 13])
        wrong = evaluate_attempt("1 + 2 + 3 + 4", [1, 2, 3, 4])
        invalid = evaluate_attempt("__import__('os')", [1, 2, 3, 4])
        failed = evaluate_attempt(None, [1, 2, 3, 4])

        self.assertEqual(valid.status, AttemptStatus.VALID)
        self.assertEqual(wrong.status, AttemptStatus.WRONG_RESULT)
        self.assertEqual(invalid.status, AttemptStatus.INVALID_EXPRESSION)
        self.assertEqual(failed.status, AttemptStatus.FAILED_ATTEMPT)


if __name__ == "__main__":
    unittest.main()
