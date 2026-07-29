# -*- coding: utf-8 -*-
"""Tests for computed boundary indicators (e.g. djycjjkj = puxtfhyc - ...)."""
import numpy as np

from src.modeling.long_term.boundary_predictor import _parse_computed_formula


class TestParseComputedFormula:
    def test_simple_subtraction(self):
        terms = _parse_computed_formula("a - b - c - d - e")
        assert terms == [(1, "a"), (-1, "b"), (-1, "c"), (-1, "d"), (-1, "e")]

    def test_mixed_signs(self):
        terms = _parse_computed_formula("a - b + c - d")
        assert terms == [(1, "a"), (-1, "b"), (+1, "c"), (-1, "d")]

    def test_single_term(self):
        terms = _parse_computed_formula("a")
        assert terms == [(1, "a")]

    def test_extra_whitespace(self):
        terms = _parse_computed_formula("  a   -   b  ")
        assert terms == [(1, "a"), (-1, "b")]

    def test_real_formula(self):
        terms = _parse_computed_formula(
            "puxtfhyc - pugfzclyc - pufdzclyc - puwld - pugdcl"
        )
        assert terms == [
            (1, "puxtfhyc"),
            (-1, "pugfzclyc"),
            (-1, "pufdzclyc"),
            (-1, "puwld"),
            (-1, "pugdcl"),
        ]
