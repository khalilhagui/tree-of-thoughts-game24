import pytest

from src.cot_solver import build_cot_prompt, extract_final_expression, solve_cot
from src.tot_solver import solve_tot


def test_cot_prompt_and_extraction():
    prompt = build_cot_prompt([4, 9, 10, 13])
    assert "4 9 10 13" in prompt
    assert extract_final_expression("Reasoning text\nFinal expression: (10-4)*(13-9)=24") == "(10-4)*(13-9)"
    assert extract_final_expression("No marked result") is None


def test_core_solvers_remain_student_implemented():
    with pytest.raises(NotImplementedError, match="student"):
        solve_cot([4, 9, 10, 13])
    with pytest.raises(NotImplementedError, match="student"):
        solve_tot([4, 9, 10, 13])
