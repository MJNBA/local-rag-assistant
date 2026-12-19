# -*- coding: utf-8 -*-
from src.agent import _safe_math, run_tool


def test_calculator_basic():
    assert run_tool("calculator", {"expression": "(3+5)*2"}) == "16"


def test_calculator_division():
    assert run_tool("calculator", {"expression": "1/2"}) == "0.5"


def test_calculator_rejects_illegal():
    assert run_tool("calculator", {"expression": "1; import os"}).startswith("错误")


def test_calculator_rejects_power():
    # 幂运算不在 AST 白名单内，9**9**9 不应触发超大整数计算
    assert run_tool("calculator", {"expression": "9**9**9"}).startswith("错误")


def test_current_time_tool():
    assert run_tool("current_time", {}).count("-") == 2


def test_unknown_tool():
    assert run_tool("nonexistent", {}).startswith("未知工具")
