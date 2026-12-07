from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mineru.model.mfr import utils as mfr_utils
from mineru.model.mfr.pp_formulanet.processors import UniMERNetDecode


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\mathring \mathrm { A }", r"\mathring{\mathrm { A }}"),
        (r"\mathring\mathrm{A}", r"\mathring{\mathrm{A}}"),
        (r"\mathring{\mathrm{A}}", r"\mathring{\mathrm{A}}"),
        (r"\mathring {\mathrm{A}}", r"\mathring {\mathrm{A}}"),
        (r"\mathring A", r"\mathring A"),
        (r"\mathrm{A}", r"\mathrm{A}"),
    ],
)
def test_fix_mathring_font_arguments_is_narrow_and_idempotent(source: str, expected: str) -> None:
    """验证 mathring 只修复未分组 mathrm 参数，并保持合法输入幂等。"""
    fixed = mfr_utils.fix_mathring_font_arguments(source)

    assert fixed == expected
    assert mfr_utils.fix_mathring_font_arguments(fixed) == expected


def test_fix_mathring_font_arguments_repairs_multiple_occurrences() -> None:
    """验证同一公式中的多个未分组 mathring 参数均会修复。"""
    source = r"\mathring \mathrm{A} + \mathring\mathrm { B }"

    assert mfr_utils.fix_mathring_font_arguments(source) == (r"\mathring{\mathrm{A}} + \mathring{\mathrm { B }}")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\left x \right y", r"\left x \right y"),
        (r"\Dot{x}", r"\Dot{x}"),
        (r"{x", r"{x"),
        (r"\upalpha + \emph{x}", r"\alpha + {x}"),
    ],
)
def test_pp_formulanet_latex_repairs_preserve_current_output(source: str, expected: str) -> None:
    """验证 PP-FormulaNet 保留分隔符、命令和大括号的既有修复行为。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected


def test_pp_formulanet_fix_latex_uses_shared_mathring_repair() -> None:
    """验证 PP-FormulaNet 的真实 processor 入口应用共享修复。"""
    source = r"R , { \mathring \mathrm { A } }"

    tokenizer = SimpleNamespace(decode=lambda token_ids, skip_special_tokens: source)
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert UniMERNetDecode.token2str(processor, [np.array([0, 7, 2, 1])]) == [r"R , { \mathring{\mathrm { A }} }"]


def test_latex_rm_whitespace_name_is_removed() -> None:
    """验证旧职责不符名称不再作为兼容入口保留。"""
    assert not hasattr(mfr_utils, "latex_rm_whitespace")


@pytest.mark.parametrize(
    "source",
    [
        r"\frac{\left( \sum_{n \rightarrow \infty} a_n \right)}{2}",
        r"\sqrt{\left( \lim_{x \rightarrow 0} f(x) \right)}",
        r"{a \leftarrow {b \rightarrow c}}",
        r"\frac{\left[ x \leftrightarrow {y} \right]}{2}",
        r"x^{A \rightleftharpoons {B}}",
    ],
)
def test_left_right_pairs_ignore_arrow_commands(source: str) -> None:
    """验证 \\rightarrow 等箭头命令不会被当作 \\right 截断并移动。"""
    assert mfr_utils.fix_left_right_pairs(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\frac{\left( a {b \right) c} d}{2}", r"\frac{\left( a {b  c} d\right)}{2}"),
        (r"x^{\left( a {b \right)}} + y", r"x^{\left( a {b }\right)} + y"),
        (r"\frac{\left\{ a {b \right\} c}}{2}", r"\frac{\left\{ a {b  c}\right\}}{2}"),
        (r"\frac{\left\langle a {b \right\rangle c}}{2}", r"\frac{\left\langle a {b  c}\right\rangle}{2}"),
        (r"{\left( a} b \right)", r"{\left( a\right)} b "),
    ],
)
def test_left_right_pairs_move_right_to_end_of_left_group(source: str, expected: str) -> None:
    """验证跨组 \\right 及其完整分隔符被移到 \\left 所在组的结束位置。"""
    assert mfr_utils.fix_left_right_pairs(source) == expected


def test_pp_formulanet_decode_keeps_arrow_inside_delimited_group() -> None:
    """验证真实 processor 入口不会把 \\rightarrow 截成 rrow 并把 \\righta 追加到公式末尾。"""
    source = r"\frac { \left( \lim _ { n \rightarrow \infty } a _ { n } \right) } { 2 }"

    tokenizer = SimpleNamespace(decode=lambda token_ids, skip_special_tokens: source)
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert UniMERNetDecode.token2str(processor, [np.array([0, 7, 2, 1])]) == [source]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\left( x \rightarrow y", r"( x \rightarrow y"),
        (r"\left[ a \leftarrow b \right] \right)", r"[ a \leftarrow b ] )"),
    ],
)
def test_unbalanced_left_right_removal_keeps_arrow_commands(source: str, expected: str) -> None:
    """验证 left/right 数量不平衡时只删除定界命令，不把箭头命令截成 arrow。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected
