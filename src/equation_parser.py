"""
Equation Parser & Solver.

Converts model predictions to characters, builds an equation string,
validates it, and evaluates it using sympy.
"""

import re
import json

from sympy import sympify
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_label_map(path: str = None) -> dict:
    """Load label map from JSON file. Returns {int_index: str_character}."""
    if path is None:
        path = config.LABEL_MAP_PATH

    if os.path.isfile(path):
        with open(path, "r") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}

    # Fallback to config
    return dict(config.LABEL_MAP)


def predictions_to_characters(predictions: list, label_map: dict = None) -> list:
    """
    Convert list of class indices to characters.

    Args:
        predictions: list of int class indices
        label_map: {int: str} mapping, loaded from file if None

    Returns:
        list of str characters
    """
    if label_map is None:
        label_map = load_label_map()
    return [label_map.get(p, "?") for p in predictions]


def build_equation_string(characters: list,
                          confidences: list = None) -> str:
    """
    Join predicted characters into an equation string.

    Applies confidence-weighted context repair:
      - A lone digit between two digit groups with low confidence is likely
        a misrecognized operator (e.g., '+' misread as '7').
      - Consecutive operators are collapsed (keeps the one with higher confidence).
      - Empty parentheses are removed.

    Example: ["1", "2", "+", "3"] -> "12+3"
    """
    chars = list(characters)
    confs = list(confidences) if confidences else [1.0] * len(chars)

    operators = {"+", "-", "*", "/"}

    # Pass 1: Detect a lone digit sitting between digit groups with low
    # confidence — likely a misrecognized operator
    for i in range(1, len(chars) - 1):
        if (chars[i].isdigit()
                and chars[i - 1].isdigit()
                and chars[i + 1].isdigit()
                and confs[i] < 0.85):
            chars[i] = "+"

    # Pass 2: If two operators appear consecutively, keep the higher-confidence one
    i = 0
    while i < len(chars) - 1:
        if chars[i] in operators and chars[i + 1] in operators:
            if confs[i] >= confs[i + 1]:
                chars.pop(i + 1)
                confs.pop(i + 1)
            else:
                chars.pop(i)
                confs.pop(i)
        else:
            i += 1

    # Pass 3: Remove empty parentheses "()"
    result = "".join(chars)
    while "()" in result:
        result = result.replace("()", "")

    return result


def validate_equation(equation: str) -> tuple:
    """
    Basic validation of the equation string.

    Returns:
        (is_valid: bool, error_message: str)
    """
    if not equation or not equation.strip():
        return False, "Empty equation."

    # Must contain at least one digit
    if not re.search(r"\d", equation):
        return False, "Equation must contain at least one digit."

    # Cannot start or end with a binary operator
    binary_ops = {"+", "*", "/"}
    if equation[0] in binary_ops:
        return False, f"Equation cannot start with '{equation[0]}'."
    if equation[-1] in {"+", "-", "*", "/"}:
        return False, f"Equation cannot end with '{equation[-1]}'."

    # No consecutive binary operators (allow unary minus like "3+-2" -> "3+(-2)")
    if re.search(r"[+*/]{2,}", equation):
        return False, "Consecutive operators detected."
    if re.search(r"[+*/]\s*[+*/]", equation):
        return False, "Consecutive operators detected."

    # Balanced parentheses
    depth = 0
    for ch in equation:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth < 0:
            return False, "Unbalanced parentheses (extra closing)."
    if depth != 0:
        return False, "Unbalanced parentheses (unclosed)."

    # No division by zero patterns like "/0" at end or "/0+" etc.
    if re.search(r"/\s*0(?!\d)", equation):
        return False, "Division by zero detected."

    return True, ""


def translate_for_sympy(equation: str) -> str:
    """
    Translate display symbols to Python/sympy compatible operators.
    """
    # The model already outputs *, /, +, - which are valid Python
    # But handle edge cases
    result = equation.replace("×", "*").replace("÷", "/").replace("x", "*")
    return result


def solve_equation(equation: str) -> str:
    """
    Evaluate a math equation string and return the result.

    Handles:
        - Simple arithmetic: "3+5" -> "8"
        - Expressions with parentheses: "(2+3)*4" -> "20"
        - Decimal results: "7/2" -> "3.5"

    Returns:
        Result as a string, or an error message prefixed with "Error:"
    """
    # Validate first
    is_valid, error_msg = validate_equation(equation)
    if not is_valid:
        return f"Error: {error_msg}"

    # Translate to sympy-compatible format
    expr_str = translate_for_sympy(equation)

    try:
        transformations = standard_transformations + (
            implicit_multiplication_application,
        )
        result = parse_expr(expr_str, transformations=transformations)
        # Evaluate to a numerical value
        evaluated = float(result.evalf())

        # Format: show as integer if whole number, otherwise float
        if evaluated == int(evaluated) and abs(evaluated) < 1e15:
            return str(int(evaluated))
        else:
            # Round to avoid floating point artifacts
            return str(round(evaluated, 6))

    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error: Could not evaluate '{equation}' — {str(e)}"


def process_predictions(
    predictions: list, confidences: list = None, label_map: dict = None
) -> dict:
    """
    Full post-processing pipeline: predictions -> characters -> equation -> answer.

    Args:
        predictions:  list of int class indices
        confidences:  optional list of float confidence scores
        label_map:    optional label map dict

    Returns:
        dict with keys: characters, equation, answer, valid, error
    """
    characters = predictions_to_characters(predictions, label_map)
    equation = build_equation_string(characters, confidences)
    is_valid, error_msg = validate_equation(equation)
    answer = solve_equation(equation) if is_valid else f"Error: {error_msg}"

    return {
        "characters": characters,
        "equation": equation,
        "answer": answer,
        "valid": is_valid,
        "error": error_msg if not is_valid else None,
    }
