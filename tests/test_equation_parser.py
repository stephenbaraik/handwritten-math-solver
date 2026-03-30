from src.equation_parser import solve_equation, validate_equation


def test_validate_rejects_empty_equation():
    valid, error = validate_equation("")
    assert not valid
    assert "Empty equation" in error


def test_validate_accepts_basic_expression():
    valid, error = validate_equation("12+3*(4-1)")
    assert valid
    assert error == ""


def test_solve_equation_integer_result():
    assert solve_equation("(2+3)*4") == "20"


def test_solve_equation_float_result():
    assert solve_equation("7/2") == "3.5"


def test_solve_equation_rejects_division_by_zero():
    result = solve_equation("10/0")
    assert result.startswith("Error:")
