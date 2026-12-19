# -*- coding: utf-8 -*-
from src.agent import parse_action, run_tool


def test_parse_action_tool():
    action = parse_action('{"action":"tool","name":"calculator","args":{"expression":"(3+5)*2"}}')
    assert action["action"] == "tool"
    assert action["name"] == "calculator"


def test_parse_action_answer():
    action = parse_action("这是一段普通回答")
    assert action["action"] == "answer"


def test_calculator_tool():
    assert run_tool("calculator", {"expression": "(3+5)*2"}) == "16"


def test_calculator_rejects_illegal():
    assert run_tool("calculator", {"expression": "1; import os"}).startswith("错误")


def test_current_time_tool():
    assert run_tool("current_time", {}).count("-") == 2
