"""REST API (FastAPI).

Іске қосу:  uvicorn api.main:app --reload
Swagger:    http://127.0.0.1:8000/docs
"""
from collections import Counter
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from src.decision import META, InvalidInput, decide, explain
from src.logger import last_decisions, log_decision

app = FastAPI(title="Медициналық сақтандыру: гибридті интеллектуалды жүйе",
              description="Сараптамалық ережелер + Random Forest + API (15-нұсқа)",
              version="1.0")


class Applicant(BaseModel):
    """Кіріс деректері. Типтерді Pydantic тексереді, мәндердің шегін ережелер (R1–R6) тексереді."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "age": 35, "sex": "female", "bmi": 27.5, "children": 2, "smoker": "no", "region": "northwest"}})

    age: StrictInt = Field(..., description="Жасы, толық жыл")
    sex: Optional[Literal["male", "female"]] = Field(None, description="Жынысы (шешімге әсер етпейді)")
    bmi: float = Field(..., description="Дене салмағының индексі, кг/м²")
    children: StrictInt = Field(..., description="Балалар саны")
    smoker: Literal["yes", "no"] = Field(..., description="Темекі шегеді ме")
    region: Literal["northeast", "northwest", "southeast", "southwest"] = Field(..., description="Аймақ")


FIELD_KZ = {"age": "жасы", "sex": "жынысы", "bmi": "BMI", "children": "балалар саны",
            "smoker": "темекі шегу", "region": "аймақ"}


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Pydantic қателерін түсінікті қазақша хабарламаға айналдырады."""
    details = []
    for err in exc.errors():
        field = err["loc"][-1] if err["loc"] else "body"
        name = FIELD_KZ.get(field, field)
        if err["type"] == "missing":
            msg = f"«{name}» өрісі бос — міндетті өріс"
        elif err["type"] in ("int_type", "int_parsing", "float_type", "float_parsing"):
            msg = f"«{name}» сан болуы керек, берілгені: {err.get('input')!r}"
        elif err["type"] == "literal_error":
            msg = f"«{name}» мәні қате: {err.get('input')!r}, рұқсат етілгені: {err['ctx']['expected']}"
        else:
            msg = f"«{name}»: {err['msg']}"
        details.append({"field": field, "message": msg})
    return JSONResponse(status_code=422, content={"error": "Кіріс деректері қате", "details": details})


@app.exception_handler(InvalidInput)
async def invalid_input_handler(request: Request, exc: InvalidInput):
    """Деректерді тексеру ережелері (R1–R6) іске қосылды — мүмкін емес мән."""
    return JSONResponse(status_code=422, content={
        "error": "Мүмкін емес мән",
        "details": [{"rule": e["id"], "message": e["text"]} for e in exc.errors]})


@app.get("/health")
def health():
    return {"status": "ok", "model": META["model"], "test_metrics": META["test_metrics"],
            "features": META["features"], "excluded_features": META["excluded_features"]}


@app.post("/predict")
def predict(applicant: Applicant):
    data = applicant.model_dump()
    result = decide(data)
    log_decision("/predict", data, result)
    return result


@app.post("/explain")
def explain_endpoint(applicant: Applicant):
    data = applicant.model_dump()
    result = explain(data)
    log_decision("/explain", data, result)
    return result


@app.get("/stats")
def stats(n: int = 10):
    """Журналдағы соңғы n шешімнің статистикасы."""
    rows = last_decisions(n)
    costs = [r["predicted_cost"] for r in rows if r["predicted_cost"] is not None]
    return {"count": len(rows),
            "decisions": dict(Counter(r["decision"] for r in rows)),
            "packages": dict(Counter(r["package"] for r in rows if r["package"])),
            "avg_predicted_cost": round(sum(costs) / len(costs), 2) if costs else None,
            "last": rows}
