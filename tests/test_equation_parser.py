"""Tests for the equation parser and solver."""

from src.equation_parser import (
    predictions_to_characters,
    build_equation_string,
    validate_equation,
    solve_equation,
    translate_for_sympy,
    process_predictions,
)
import config


# ── predictions_to_characters ──────────────────────────────────────────────────


def test_predictions_to_characters_digits():
    result = predictions_to_characters([0, 1, 2, 3], config.LABEL_MAP)
    assert result == ["0", "1", "2", "3"]


def test_predictions_to_characters_operators():
    result = predictions_to_characters([10, 11, 12, 13], config.LABEL_MAP)
    assert result == ["+", "-", "*", "/"]


def test_predictions_to_characters_unknown():
    result = predictions_to_characters([99], config.LABEL_MAP)
    assert result == ["?"]


def test_predictions_to_characters_empty():
    assert predictions_to_characters([], config.LABEL_MAP) == []


# ── build_equation_string ──────────────────────────────────────────────────────


def test_build_simple_addition():
    assert build_equation_string(["3", "+", "5"]) == "3+5"


def test_build_multi_digit():
    assert build_equation_string(["1", "2", "+", "3"]) == "12+3"


def test_build_context_repair_low_confidence():
    # Lone digit between digits with low confidence -> repaired to "+"
    result = build_equation_string(["3", "7", "5"], confidences=[0.95, 0.4, 0.95])
    assert result == "3+5"


def test_build_no_repair_high_confidence():
    result = build_equation_string(["3", "7", "5"], confidences=[0.95, 0.95, 0.95])
    assert result == "375"


def test_build_consecutive_operators_kept_higher_confidence():
    result = build_equation_string(
        ["3", "+", "*", "5"], confidences=[0.9, 0.8, 0.5, 0.9]
    )
    assert result == "3+5"


def test_build_empty_parens_removed():
    assert build_equation_string(["(", ")"]) == ""


def test_build_no_confidences():
    assert build_equation_string(["4", "*", "2"]) == "4*2"


# ── validate_equation ─────────────────────────────────────────────────────────


def test_validate_rejects_empty_equation():
    valid, error = validate_equation("")
    assert not valid
    assert "Empty" in error


def test_validate_accepts_basic_expression():
    valid, error = validate_equation("12+3*(4-1)")
    assert valid
    assert error == ""


def test_validate_rejects_no_digits():
    valid, _ = validate_equation("++")
    assert not valid


def test_validate_rejects_start_with_plus():
    valid, _ = validate_equation("+3")
    assert not valid


def test_validate_rejects_end_with_operator():
    valid, _ = validate_equation("3+")
    assert not valid


def test_validate_rejects_consecutive_operators():
    valid, _ = validate_equation("3**5")
    assert not valid


def test_validate_unbalanced_extra_close():
    valid, msg = validate_equation("3+5)")
    assert not valid
    assert "Unbalanced" in msg


def test_validate_unbalanced_unclosed():
    valid, msg = validate_equation("(3+5")
    assert not valid
    assert "Unbalanced" in msg


def test_validate_division_by_zero():
    valid, msg = validate_equation("5/0")
    assert not valid
    assert "Division by zero" in msg


def test_validate_allows_unary_minus():
    valid, _ = validate_equation("-3+5")
    assert valid


def test_validate_nested_parentheses():
    valid, _ = validate_equation("((2+3))*4")
    assert valid


# ── solve_equation ─────────────────────────────────────────────────────────────


def test_solve_addition():
    assert solve_equation("3+5") == "8"


def test_solve_subtraction():
    assert solve_equation("10-3") == "7"


def test_solve_multiplication():
    assert solve_equation("4*5") == "20"


def test_solve_division_integer():
    assert solve_equation("10/2") == "5"


def test_solve_division_float():
    assert solve_equation("7/2") == "3.5"


def test_solve_parentheses():
    assert solve_equation("(2+3)*4") == "20"


def test_solve_complex():
    assert solve_equation("(10-2)*(3+1)") == "32"


def test_solve_invalid_returns_error():
    result = solve_equation("")
    assert result.startswith("Error:")


def test_solve_division_by_zero():
    result = solve_equation("10/0")
    assert result.startswith("Error:")


def test_solve_large_number():
    assert solve_equation("999+1") == "1000"


def test_solve_negative_result():
    assert solve_equation("3-10") == "-7"


# ── translate_for_sympy ────────────────────────────────────────────────────────


def test_translate_unicode_multiply():
    assert translate_for_sympy("3\u00d75") == "3*5"


def test_translate_unicode_divide():
    assert translate_for_sympy("10\u00f72") == "10/2"


def test_translate_x_to_multiply():
    assert translate_for_sympy("3x5") == "3*5"


# ── process_predictions (integration) ─────────────────────────────────────────


def test_process_full_pipeline():
    result = process_predictions([3, 10, 5], label_map=config.LABEL_MAP)
    assert result["equation"] == "3+5"
    assert result["answer"] == "8"
    assert result["valid"] is True
    assert result["error"] is None


def test_process_invalid_equation():
    result = process_predictions([10, 10], label_map=config.LABEL_MAP)
    assert result["valid"] is False
    assert result["answer"].startswith("Error:")
