"""Ережелер модулінің тесттері."""
from src import rules as R


def test_valid_input_has_no_errors(normal):
    assert R.validation_rules(normal) == []


def test_impossible_age_caught_by_R1(normal):
    errors = R.validation_rules({**normal, "age": 250})
    assert [e["id"] for e in errors] == ["R1"]


def test_impossible_bmi_caught_by_R2(normal):
    errors = R.validation_rules({**normal, "bmi": 250})
    assert errors[0]["id"] == "R2"


def test_wrong_type_caught(normal):
    errors = R.validation_rules({**normal, "children": "екі"})
    assert errors[0]["id"] == "R3"


def test_minor_is_refused_R7(normal):
    decision, rule = R.hard_rules({**normal, "age": 16})
    assert decision == "бас тарту" and rule["id"] == "R7"


def test_elderly_goes_to_review_R8(normal):
    decision, rule = R.hard_rules({**normal, "age": 70})
    assert decision == "маманның тексеруі қажет" and rule["id"] == "R8"


def test_package_thresholds_R11():
    assert R.choose_package(5_000) == "Базалық"
    assert R.choose_package(7_000) == "Стандарт"
    assert R.choose_package(25_000) == "Премиум"


def test_near_boundary_R12():
    assert R.near_boundary(19_500) == 20_000
    assert R.near_boundary(12_000) is None


def test_discount_is_capped_R18(normal):
    a = {**normal, "smoker": "no", "bmi": 22, "children": 3}      # 10% + 5% + 5% = 20%
    total, rules = R.discount_rules(a)
    assert total == R.MAX_DISCOUNT
    assert "R18" in [r["id"] for r in rules]


def test_at_least_15_rules():
    assert len(R.RULES) >= 15
    groups = {g for g, _, _ in R.RULES.values()}
    assert groups == {"тексеру", "қатаң", "кейінгі"}
