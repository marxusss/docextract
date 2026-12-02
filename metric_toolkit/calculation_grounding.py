"""Verify arithmetic proofs using cited operands and bounded exact arithmetic."""

import ast
import re
from fractions import Fraction
from operator import add, mul, sub, truediv
from string import ascii_lowercase

from .answer_values import iter_quantities, normalize_quantity
from .config import FinancialConfig
from .financial import decimal_value
from .quantity_grounding import monetary_unit, numeric_supported
from .response_schema import leaves


def _decimal_leaf(value, *, unit_scale=1, unit_declared=False):
    """Parse a numeric leaf, accepting one currency marker and one display scale.

    A metric without a declared unit accepts answers such as "$8.738 billion"
    as the bare amount 8.738, which is the value the calculation formula is
    expressed in. A metric with a declared unit converts an explicit display
    scale into that unit (for example "$8.738 billion" is 8738 in USD millions).
    """
    if isinstance(value, str):
        quantity = normalize_quantity(value)
        if quantity is None:
            raise ValueError("invalid decimal")
        amount, value_scale, _kind, _currency = quantity
        if value_scale is not None and unit_declared:
            return amount * Fraction(value_scale, 1) / unit_scale
        return amount
    return decimal_value(value)


_NEGATIVE_DIRECTION = re.compile(
    r"\b(?:decreas(?:e|ed|es|ing)?|drop(?:s|ped|ping)?|fell|fall(?:s|ing)?|"
    r"declin(?:e|ed|es|ing)?|down|lower(?:ed|s|ing)?|reduc(?:e|ed|es|ing|tion|tions)?)\b",
    re.I,
)
_POSITIVE_DIRECTION = re.compile(
    r"\b(?:increas(?:e|ed|es|ing)?|grow(?:s|n|ing|th)?|grew|ros(?:e|en)|"
    r"ris(?:e|en|ing)|up(?!\s+to\b)|higher|gain(?:ed|s)?)\b",
    re.I,
)


def _direction_before(text, position, window=40):
    """Return -1 or 1 for the nearest direction word preceding a quantity."""
    prefix = text[max(0, position - window) : position]
    nearest = None
    for pattern, sign in ((_NEGATIVE_DIRECTION, -1), (_POSITIVE_DIRECTION, 1)):
        for match in pattern.finditer(prefix):
            if nearest is None or match.end() > nearest[0]:
                nearest = (match.end(), sign)
    return nearest[1] if nearest else 0


def _direction_after(text, position, window=25):
    """Return -1 or 1 for the nearest direction word following a quantity."""
    suffix = text[position : position + window]
    nearest = None
    for pattern, sign in ((_NEGATIVE_DIRECTION, -1), (_POSITIVE_DIRECTION, 1)):
        for match in pattern.finditer(suffix):
            if nearest is None or match.start() < nearest[0]:
                nearest = (match.start(), sign)
    return nearest[1] if nearest else 0


def _prose_calculation_targets(text, *, unit_scale, unit_declared):
    """Signed quantities a prose answer states, using nearby direction words."""
    targets = set()
    for position, quote, _quantity in iter_quantities(text):
        try:
            amount = _decimal_leaf(quote, unit_scale=unit_scale, unit_declared=unit_declared)
        except (ValueError, ArithmeticError, TypeError):
            continue
        direction = _direction_before(text, position) or _direction_after(
            text, position + len(quote)
        )
        if direction == 0 and amount >= 0:
            continue
        if direction < 0 and amount > 0:
            amount = -amount
        elif direction > 0 and amount < 0:
            amount = abs(amount)
        targets.add(amount)
    return targets


def _bounded_fraction(value, limit):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > limit:
        raise ValueError("calculation exceeds arithmetic resource budget")
    return value


def _calculation_result(
    proof,
    evidence,
    pages,
    path,
    *,
    monetary=False,
    currency=None,
    require_explicit_currency=False,
    financial=None,
):
    """Check a bounded arithmetic proof over cited operands; never execute code."""
    financial = financial or FinancialConfig()
    limit = financial.arithmetic_max_bits
    if not isinstance(proof, dict) or set(proof) != {
        "path",
        "operands",
        "formula",
        "decimal_places",
    }:
        raise ValueError("invalid calculation proof")
    operands, formula = proof["operands"], proof["formula"]
    if (
        not isinstance(operands, list)
        or not 1 <= len(operands) <= financial.max_calculation_operands
    ):
        raise ValueError("invalid calculation operands")
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("invalid calculation formula")
    values = []
    for operand in operands:
        if (
            not isinstance(operand, dict)
            or not {"value", "evidence_index"} <= set(operand)
            or set(operand) - {"value", "evidence_index", "name"}
        ):
            raise ValueError("invalid operand")
        if "name" in operand and (
            not isinstance(operand["name"], str) or not operand["name"].strip()
        ):
            raise ValueError("invalid operand name")
        index = operand["evidence_index"]
        if type(index) is not int or not 0 <= index < len(evidence):
            raise ValueError("invalid operand citation index")
        item = evidence[index]
        number = decimal_value(operand["value"])
        digits = number.as_tuple()
        if len(digits.digits) + abs(digits.exponent) > limit:
            raise ValueError("calculation operand exceeds arithmetic resource budget")
        rational = _bounded_fraction(Fraction(number), limit)
        if not numeric_supported(
            number,
            evidence,
            pages,
            monetary=monetary,
            currency=currency,
            require_explicit_currency=require_explicit_currency,
            selected_item=item,
        ):
            raise ValueError("calculation operand is not supported by its citation")
        values.append(rational)
    variables = dict(zip(ascii_lowercase, values))
    operations = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv}
    used = set()

    def evaluate(node):
        if isinstance(node, ast.Name) and node.id in variables:
            used.add(node.id)
            return variables[node.id]
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and node.value in (1, 2, 100, 1000, 1000000, 1000000000)
        ):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            value = operations[type(node.op)](evaluate(node.left), evaluate(node.right))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"abs", "mean", "min", "max"}
            and node.args
            and not node.keywords
        ):
            args = [evaluate(arg) for arg in node.args]
            if node.func.id == "abs" and len(args) == 1:
                value = abs(args[0])
            elif node.func.id == "mean":
                value = sum(args) / len(args)
            elif node.func.id == "min":
                value = min(args)
            elif node.func.id == "max":
                value = max(args)
            else:
                raise ValueError("invalid formula function arguments")
        else:
            raise ValueError("unsupported arithmetic expression")
        return _bounded_fraction(value, limit)

    try:
        expression = ast.parse(formula.strip(), mode="eval")
        result = evaluate(expression.body)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid arithmetic expression") from exc
    if used != variables.keys():
        raise ValueError("unused calculation operand")
    precision = proof["decimal_places"]
    if precision is not None:
        if type(precision) is not int or precision < 0:
            raise ValueError("invalid calculation precision")
        if precision > limit:
            raise ValueError("calculation precision exceeds arithmetic resource budget")
        scale = 10**precision
        _bounded_fraction(Fraction(scale), limit)
        return _bounded_fraction(Fraction(round(result * scale), scale), limit)
    return result


def _verified_calculations(value, metric, evidence, pages, calculations, financial):
    if calculations is None or calculations == []:
        return set()
    if not metric.get("allow_calculation") or not isinstance(calculations, list):
        raise ValueError("calculations not allowed")
    expected = dict(leaves(value))
    unit = metric.get("unit", "")
    currency, scale = monetary_unit(unit)
    unit_declared = bool(unit)
    paths = set()
    for proof in calculations:
        if not isinstance(proof, dict):
            raise ValueError("invalid calculation proof")
        path = proof.get("path")
        if not isinstance(path, str) or path in paths or path not in expected:
            raise ValueError("invalid or duplicate calculation path")
        target = expected[path]
        try:
            targets = {_decimal_leaf(target, unit_scale=scale, unit_declared=unit_declared)}
        except (ValueError, ArithmeticError, TypeError):
            targets = (
                _prose_calculation_targets(target, unit_scale=scale, unit_declared=unit_declared)
                if isinstance(target, str)
                else set()
            )
            if not targets:
                raise ValueError(
                    "calculation path does not identify a numeric value: " + (path or "<root>")
                ) from None
        result = _calculation_result(
            proof,
            evidence,
            pages,
            path,
            monetary=bool(currency) and "/" not in unit,
            currency=currency,
            require_explicit_currency=metric.get("require_explicit_currency", False),
            financial=financial,
        )
        if result not in {candidate * scale for candidate in targets}:
            raise ValueError("calculation result differs from answer")
        paths.add(path)
    return paths
