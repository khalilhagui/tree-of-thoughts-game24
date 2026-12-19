from src.evaluator import (
    AttemptStatus,
    evaluate_attempt,
    success_rate_mean_std,
    summarize_attempts,
)


def test_attempt_statuses():
    valid = evaluate_attempt("(10 - 4) * (13 - 9)", [4, 9, 10, 13])
    wrong = evaluate_attempt("1 + 2 + 3 + 4", [1, 2, 3, 4])
    failed = evaluate_attempt(None, [1, 2, 3, 4])

    assert valid.status == AttemptStatus.VALID
    assert wrong.status == AttemptStatus.WRONG_RESULT
    assert failed.status == AttemptStatus.FAILED_ATTEMPT


def test_summary_and_seed_statistics():
    summary = summarize_attempts(
        [True, False, True],
        [1.0, 2.0, 3.0],
        [10, None, 30],
        [5, 6, None],
    )

    assert summary.total == 3
    assert summary.successful == 2
    assert summary.failed == 1
    assert summary.success_rate == 66.66666666666666
    assert summary.mean_elapsed_seconds == 2.0
    assert summary.mean_prompt_tokens == 20.0
    assert summary.mean_completion_tokens == 5.5

    mean_rate, spread = success_rate_mean_std([40.0, 50.0, 60.0])
    assert mean_rate == 50.0
    assert spread == 8.16496580927726
