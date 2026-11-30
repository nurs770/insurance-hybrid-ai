"""Веб-интерфейс (Streamlit). Модельге тікелей емес, API арқылы жүгінеді.

Іске қосу (API іске қосулы тұрғанда):  streamlit run app/ui.py
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Медициналық сақтандыру", page_icon="🩺", layout="centered")
st.title("🩺 Медициналық сақтандыру шығынын бағалау")
st.caption("Гибридті жүйе: сарапшы ережелері + Random Forest + FastAPI")

# API күйі
try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    st.success(f"API жұмыс істеп тұр · модель: {health['model']} · тест R² = {health['test_metrics']['R2']}")
except requests.RequestException:
    st.error(f"API-ға қосылу мүмкін емес ({API_URL}). Алдымен: uvicorn api.main:app --reload")
    st.stop()

REGIONS = {"northeast": "Солтүстік-шығыс", "northwest": "Солтүстік-батыс",
           "southeast": "Оңтүстік-шығыс", "southwest": "Оңтүстік-батыс"}

with st.form("applicant"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Жасы", min_value=0, max_value=120, value=35, step=1)
    sex = c2.selectbox("Жынысы (шешімге әсер етпейді)", ["female", "male"],
                       format_func=lambda s: "Әйел" if s == "female" else "Ер")
    c3, c4 = st.columns(2)
    weight = c3.number_input("Салмағы, кг", min_value=20.0, max_value=300.0, value=75.0, step=0.5)
    height = c4.number_input("Бойы, см", min_value=100.0, max_value=230.0, value=170.0, step=0.5)
    bmi = round(weight / (height / 100) ** 2, 2)
    st.write(f"**BMI = {bmi}**")
    c5, c6 = st.columns(2)
    children = c5.number_input("Балалар саны", min_value=0, max_value=15, value=0, step=1)
    smoker = c6.radio("Темекі шегеді ме?", ["no", "yes"], horizontal=True,
                      format_func=lambda s: "Жоқ" if s == "no" else "Иә")
    region = st.selectbox("Аймақ", list(REGIONS), format_func=REGIONS.get)
    submitted = st.form_submit_button("Бағалау", type="primary")

if submitted:
    payload = {"age": int(age), "sex": sex, "bmi": bmi, "children": int(children),
               "smoker": smoker, "region": region}
    r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    if r.status_code != 200:
        err = r.json()
        st.error(err.get("error", "Қате"))
        for d in err.get("details", []):
            st.write("•", d.get("message"))
        st.stop()

    res = r.json()
    color = {"мақұлдау": "green", "маманның тексеруі қажет": "orange", "бас тарту": "red"}[res["decision"]]
    st.markdown(f"### Шешім: :{color}[{res['decision'].upper()}]")
    st.write(res["reason"])

    if res["predicted_cost"] is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Болжанған шығын", f"${res['predicted_cost']:,.0f}")
        m2.metric("Пакет", res["package"])
        m3.metric("Жылдық жарна", f"${res['annual_premium']:,.0f}",
                  f"-{res['discount']:.0%} жеңілдік" if res["discount"] else None)
        lo, hi = res["interval_80"]
        st.caption(f"80% интервал: ${lo:,.0f} – ${hi:,.0f} · шашырау (std) ${res['uncertainty_std']:,.0f}")

        # Сенімділік шкаласы: шашырау аз болса — жасыл, көп болса — қызыл
        conf = max(0.0, 1 - res["uncertainty_std"] / 6000)
        st.progress(conf, text=f"Модель сенімділігі: {conf:.0%}")

    for rec in res["recommendations"]:
        st.info(rec)

    ex = requests.post(f"{API_URL}/explain", json=payload, timeout=10).json()
    with st.expander("Неге осындай шешім? (түсіндірме)", expanded=True):
        st.write("**Іске қосылған ережелер:**")
        for rule in ex["fired_rules"]:
            st.write("•", rule)
        if ex["top_features"]:
            st.write("**Шығынға ең көп әсер еткен белгілер** (орташа клиентпен салыстырғанда, $):")
            df = pd.DataFrame(ex["top_features"]).set_index("name")["impact"]
            st.bar_chart(df)
