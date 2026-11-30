"""Гибридті шешім модулі: алдын ала ережелер → ML моделі → кейінгі ережелер."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import rules as R
from src.train import FEATURES, META_PATH, MODEL_PATH, train_and_save


class InvalidInput(ValueError):
    """Деректерді тексеру ережелері (R1–R6) бұзылғанда."""
    def __init__(self, errors: list):
        super().__init__("; ".join(e["text"] for e in errors))
        self.errors = errors


# ---------- Модельді жүктеу ----------
def _load():
    """Модельді жүктейді. Файл жоқ немесе scikit-learn нұсқасы басқа болса — қайта оқытады."""
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        if meta.get("sklearn_version") != sklearn.__version__:
            raise RuntimeError("scikit-learn нұсқасы өзгерген")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = joblib.load(MODEL_PATH)
    except Exception:
        meta = train_and_save(verbose=False)
        model = joblib.load(MODEL_PATH)
    return model, meta


MODEL, META = _load()


def to_frame(a: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: a[f] for f in FEATURES}])      # sex мұнда жоқ


def predict_with_uncertainty(a: dict) -> tuple:
    """Random Forest: болжам = ағаштардың орташасы, сенімсіздік = ағаштардың шашырауы (std)."""
    Z = MODEL.named_steps["pre"].transform(to_frame(a))
    trees = np.array([t.predict(Z)[0] for t in MODEL.named_steps["model"].estimators_])
    return float(trees.mean()), float(trees.std()), float(np.percentile(trees, 10)), float(np.percentile(trees, 90))


def _normalize(a: dict) -> dict:
    a = dict(a)
    for k in ("smoker", "region", "sex"):
        if isinstance(a.get(k), str):
            a[k] = a[k].strip().lower()
    return a


# ---------- Негізгі функция ----------
def decide(applicant: dict) -> dict:
    a = _normalize(applicant)

    # 0. Деректерді тексеру ережелері (R1–R6)
    errors = R.validation_rules(a)
    if errors:
        raise InvalidInput(errors)

    fired = [R.fired("R21", "Жыныс жарнаға әсер етпейді — модельге берілмейді")]

    # 1. Алдын ала ережелер: қатаң шектеулер (модельге жібермей шешеді)
    hard = R.hard_rules(a)
    if hard:
        decision, rule = hard
        return {"decision": decision, "source": f"ереже {rule['id']}", "reason": rule["text"],
                "predicted_cost": None, "package": None, "annual_premium": None,
                "fired_rules": [rule] + fired, "recommendations": []}

    # 2. ML моделі: жылдық медициналық шығынды болжайды
    cost, std, p10, p90 = predict_with_uncertainty(a)

    # 3. Кейінгі ережелер
    package = R.choose_package(cost)
    fired.append(R.fired("R11", f"Болжам ${cost:,.0f} → «{package}» пакеті"))

    decision, reason, source = "мақұлдау", f"Болжанған шығын ${cost:,.0f}, пакет «{package}»", "ML + ереже R11"
    boundary = R.near_boundary(cost)
    if std > R.UNCERTAINTY_STD:
        decision, source = "маманның тексеруі қажет", "ML + ереже R13"
        reason = f"Модель сенімсіз: ағаштар болжамының шашырауы ${std:,.0f} > ${R.UNCERTAINTY_STD:,}"
        fired.append(R.fired("R13", reason))
    elif boundary is not None:
        decision, source = "маманның тексеруі қажет", "ML + ереже R12"
        reason = f"Болжам ${cost:,.0f} пакет шекарасына (${boundary:,}) ±5% жақын"
        fired.append(R.fired("R12", reason))

    base_premium = cost * (1 + R.LOADING)
    fired.append(R.fired("R14", f"Жарна = ${cost:,.0f} × 1.15 = ${base_premium:,.0f}"))
    discount, disc_rules = R.discount_rules(a)
    fired += disc_rules
    premium = base_premium * (1 - discount)

    recs = []
    if a["smoker"] == "yes":
        quit_cost, *_ = predict_with_uncertainty({**a, "smoker": "no"})
        text = (f"Темекіні тастау бағдарламасы: тастаса болжанатын шығын "
                f"${cost:,.0f} → ${quit_cost:,.0f}")
        recs.append(text)
        fired.append(R.fired("R19", text))
    if a["bmi"] >= 30:
        text = f"BMI {a['bmi']} ≥ 30: диетолог кеңесі ұсынылады"
        recs.append(text)
        fired.append(R.fired("R20", text))

    return {
        "decision": decision,
        "source": source,
        "reason": reason,
        "predicted_cost": round(cost, 2),
        "interval_80": [round(p10, 2), round(p90, 2)],
        "uncertainty_std": round(std, 2),
        "package": package,
        "base_premium": round(base_premium, 2),
        "discount": round(discount, 2),
        "annual_premium": round(premium, 2),
        "fired_rules": fired,
        "recommendations": recs,
    }


# ---------- Түсіндіру ----------
FEATURE_NAMES_KZ = {"age": "жасы", "bmi": "BMI", "children": "балалар саны",
                    "smoker": "темекі шегу", "region": "аймақ"}


def feature_impacts(applicant: dict, top: int = 5) -> list:
    """Әр белгіні «орташа клиенттің» мәніне ауыстырғанда болжам қаншаға өзгереді ($).
    Оң мән — шығынды көбейтеді, теріс мән — азайтады."""
    a = _normalize(applicant)
    base = float(MODEL.predict(to_frame(a))[0])
    ref = META["reference"]
    impacts = []
    for f in FEATURES:
        changed = {**a, f: ref[f]}
        delta = base - float(MODEL.predict(to_frame(changed))[0])
        impacts.append({"feature": f, "name": FEATURE_NAMES_KZ[f], "value": a[f],
                        "reference": ref[f], "impact": round(delta, 2)})
    impacts.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return impacts[:top]


def explain(applicant: dict) -> dict:
    result = decide(applicant)
    top = feature_impacts(applicant) if result["predicted_cost"] is not None else []
    return {"decision": result["decision"], "reason": result["reason"],
            "fired_rules": [f"{r['id']}: {r['text']}" for r in result["fired_rules"]],
            "top_features": top}
