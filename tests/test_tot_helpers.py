from __future__ import annotations

from fractions import Fraction

from src.tot_solver import (
    _parse_rating,
    _pairings_for_equation,
    _remove_pair_exact,
    parse_candidate_equations,
    reconstruct_expression_from_history,
)


def test_parse_candidate_equations_filters_invalid_and_keeps_exact_rationals() -> None:
    text = """
    - 8 / 3 = 8/3
    * 6 - 1 = 5
    1. 10 + 14 = 24
    2. 2 + 2 = 99
    not an equation
    """
    parsed = parse_candidate_equations(text)
    assert [(a, op, b, res) for a, op, b, res, _ in parsed] == [
        (Fraction(8), "/", Fraction(3), Fraction(8, 3)),
        (Fraction(6), "-", Fraction(1), Fraction(5)),
        (Fraction(10), "+", Fraction(14), Fraction(24)),
    ]


def test_remove_pair_exact_duplicate_operands_and_missing_values() -> None:
    pool = (Fraction(3), Fraction(3), Fraction(8), Fraction(1))

    remaining = _remove_pair_exact(pool, Fraction(3), Fraction(3))
    assert remaining == (Fraction(1), Fraction(8))

    # Two 3s are enough to remove (3, 3), leaving (8,).
    assert _remove_pair_exact((Fraction(3), Fraction(3), Fraction(8)), Fraction(3), Fraction(3)) == (
        Fraction(8),
    )
    # Only one 3 is available here, so removing (3, 3) must fail.
    assert _remove_pair_exact((Fraction(3), Fraction(8)), Fraction(3), Fraction(3)) is None
    # Unavailable operand must fail.
    assert _remove_pair_exact(pool, Fraction(9), Fraction(1)) is None


def test_pairings_for_equation_reversed_subtraction_and_division() -> None:
    sub_pairs = _pairings_for_equation(Fraction(6), "-", Fraction(2), include_reverse_orderings=True)
    assert sub_pairs == [
        (Fraction(6), "-", Fraction(2)),
        (Fraction(2), "-", Fraction(6)),
    ]

    div_pairs = _pairings_for_equation(Fraction(6), "/", Fraction(2), include_reverse_orderings=True)
    assert div_pairs == [
        (Fraction(6), "/", Fraction(2)),
        (Fraction(2), "/", Fraction(6)),
    ]

    # Identical operands should not duplicate the pair.
    same_pairs = _pairings_for_equation(Fraction(4), "-", Fraction(4), include_reverse_orderings=True)
    assert same_pairs == [(Fraction(4), "-", Fraction(4))]


def test_reconstruct_expression_duplicate_intermediate_value_collision() -> None:
    """Valid 4-operand derivation ([6, 6, 6, 18]) where two steps yield 12.

    Step 1: 6 + 6 = 12
    Step 2: 18 - 6 = 12
    Step 3: 12 + 12 = 24
    FIFO pool reconstruction must keep both (6 + 6) and (18 - 6).
    """
    history = (
        "6 + 6 = 12",
        "18 - 6 = 12",
        "12 + 12 = 24",
    )
    expr = reconstruct_expression_from_history(history)
    assert expr == "((6 + 6) + (18 - 6))"


def test_parse_rating_strict_and_negation_safe() -> None:
    assert _parse_rating("sure") == "sure"
    assert _parse_rating("Maybe.") == "maybe"
    assert _parse_rating("impossible") == "impossible"
    assert _parse_rating("not sure") == "impossible"
    assert _parse_rating("sure or maybe") == "impossible"
