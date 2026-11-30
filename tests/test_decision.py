"""Гибридті шешім модулі мен модельдің тесттері."""
import pytest

from src.decision import InvalidInput, decide, explain, feature_impacts


def test_normal_case_gets_decision(normal):
    res = decide(normal)
    assert res["decision"] in ("мақұлдау", "маманның тексеруі қажет")
    assert res["predicted_cost"] > 0
    assert res["package"] in ("Базалық", "Стандарт", "Премиум")


def test_smoker_costs_more_than_non_smoker(normal):
    smoker = decide({**normal, "smoker": "yes"})["predicted_cost"]
    non_smoker = decide({**normal, "smoker": "no"})["predicted_cost"]
    assert smoker > non_smoker * 2


def test_fairness_sex_does_not_change_result(normal):
    """«Қиын жер»: тек жынысы басқа екі клиент бірдей шешім алуы керек."""
    female = decide({**normal, "sex": "female"})
    male = decide({**normal, "sex": "male"})
    no_sex = decide({k: v for k, v in normal.items() if k != "sex"})
    assert female == male == no_sex


def test_fairness_on_many_clients():
    for age in (20, 40, 60):
        for smoker in ("yes", "no"):
            a = {"age": age, "bmi": 30.0, "children": 1, "smoker": smoker, "region": "southeast"}
            assert decide({**a, "sex": "male"}) == decide({**a, "sex": "female"})


def test_minor_refused_without_model(normal):
    res = decide({**normal, "age": 15})
    assert res["decision"] == "бас тарту"
    assert res["predicted_cost"] is None        # модельге жіберілмеді


def test_impossible_value_raises(normal):
    with pytest.raises(InvalidInput) as exc:
        decide({**normal, "age": 250})
    assert exc.value.errors[0]["id"] == "R1"


def test_missing_field_raises(normal):
    data = {k: v for k, v in normal.items() if k != "bmi"}
    with pytest.raises(InvalidInput):
        decide(data)


def test_smoker_gets_quit_recommendation_R19(normal):
    res = decide({**normal, "smoker": "yes"})
    assert any(r["id"] == "R19" for r in res["fired_rules"])


def test_explain_returns_rules_and_features(normal):
    ex = explain({**normal, "smoker": "yes", "bmi": 33.0})
    assert ex["fired_rules"] and ex["top_features"]
    assert ex["top_features"][0]["feature"] == "smoker"     # ең әсерлі белгі — темекі


def test_sex_not_among_features(normal):
    names = [f["feature"] for f in feature_impacts(normal, top=10)]
    assert "sex" not in names
