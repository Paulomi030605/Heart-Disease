import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("artifacts/heart_disease_model.joblib")

model = load_model()

# App Header
st.title("❤️ Heart Disease Risk Prediction System")
st.write("Enter the patient's clinical, lifestyle, and medical history parameters below.")
st.divider()

# 1. Core Clinical Parameters in 2 Columns
st.subheader("🩺 Clinical & Cardiac Parameters")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (Years)", min_value=18, max_value=100, value=55)
    sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox(
        "Chest Pain Type (cp)",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "0 - Typical Angina",
            1: "1 - Atypical Angina",
            2: "2 - Non-anginal Pain",
            3: "3 - Asymptomatic"
        }[x]
    )

    st.write("**Blood Pressure (Systolic / Diastolic mm Hg)**")
    bp_col1, bp_col2 = st.columns(2)
    with bp_col1:
        systolic_bp = st.number_input("Systolic (Upper)", min_value=70, max_value=240, value=120)
    with bp_col2:
        diastolic_bp = st.number_input("Diastolic (Lower)", min_value=40, max_value=150, value=80)
    st.caption(f"Entered BP: {systolic_bp} / {diastolic_bp} mm Hg")

    st.write("**Blood Sugar (Fasting + PP)**")
    bs_col1, bs_col2 = st.columns(2)
    with bs_col1:
        fasting_sugar = st.number_input("Fasting Sugar (mg/dl)", min_value=40, max_value=500, value=100)
    with bs_col2:
        pp_sugar = st.number_input("PP Sugar (mg/dl)", min_value=50, max_value=600, value=130)
    fbs = 1 if (fasting_sugar > 120 or pp_sugar > 140) else 0
    st.caption(f"Auto-mapped fbs: {'Yes (1)' if fbs == 1 else 'No (0)'} (Fasting: {fasting_sugar}, PP: {pp_sugar})")

    restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2])

with col2:
    thalach = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    ca = st.selectbox("Major Vessels Colored by Fluoroscopy (0-3)", options=[0, 1, 2, 3])
    thal = st.selectbox(
        "Thalassemia (thal)",
        options=[1, 2, 3],
        format_func=lambda x: {1: "1 - Normal", 2: "2 - Fixed Defect", 3: "3 - Reversible Defect"}[x]
    )

st.divider()

# 2. Slope of Peak Exercise ST Segment — 3 Separate Types & Adjustable Points/Levels
st.subheader("📈 Slope of Peak Exercise ST Segment (3 Types & Levels)")
st.write("Select the patient's ST segment slope type and adjust its level/points:")

st_chk1, st_chk2, st_chk3 = st.columns(3)
with st_chk1:
    sel_upsloping = st.checkbox("Upsloping", value=True)
with st_chk2:
    sel_horizontal = st.checkbox("Horizontal and Flat", value=False)
with st_chk3:
    sel_downsloping = st.checkbox("Downsloping", value=False)

st_val1, st_val2, st_val3 = st.columns(3)
with st_val1:
    upsloping_val = st.number_input(
        "Upsloping Level / Points",
        min_value=0.0, max_value=6.5, value=1.0, step=0.1,
        disabled=not sel_upsloping
    )
with st_val2:
    horizontal_val = st.number_input(
        "Horizontal & Flat Level / Points",
        min_value=0.0, max_value=6.5, value=1.5, step=0.1,
        disabled=not sel_horizontal
    )
with st_val3:
    downsloping_val = st.number_input(
        "Downsloping Level / Points",
        min_value=0.0, max_value=6.5, value=2.0, step=0.1,
        disabled=not sel_downsloping
    )

if sel_downsloping:
    slope = 2
    slope_name = "Downsloping"
    oldpeak = float(downsloping_val)
elif sel_horizontal:
    slope = 1
    slope_name = "Horizontal and Flat"
    oldpeak = float(horizontal_val)
else:
    slope = 0
    slope_name = "Upsloping"
    oldpeak = float(upsloping_val)

st.caption(
    f"Active ST Slope: **{slope_name}** (Code: {slope}) | "
    f"Selected Level / Points (`oldpeak`): **{oldpeak:.1f}**"
)

st.divider()

# 3. Cholesterol Types Selection & Level Controls
st.subheader("🧪 Cholesterol Types & Levels (mg/dl)")
st.write("Select which cholesterol parameters are available for the patient and adjust their levels:")

c_chk1, c_chk2, c_chk3, c_chk4 = st.columns(4)
with c_chk1:
    use_ldl = st.checkbox("LDL (Bad)", value=True)
with c_chk2:
    use_hdl = st.checkbox("HDL (Good)", value=True)
with c_chk3:
    use_vldl = st.checkbox("VLDL", value=True)
with c_chk4:
    use_tg = st.checkbox("Triglycerides", value=True)

ldl = st.number_input("LDL Cholesterol (mg/dl)", min_value=0, max_value=400, value=140, disabled=not use_ldl) if use_ldl else 0
hdl = st.number_input("HDL Cholesterol (mg/dl)", min_value=0, max_value=150, value=50, disabled=not use_hdl) if use_hdl else 0

v_col1, v_col2 = st.columns(2)
with v_col1:
    vldl = st.number_input("VLDL Cholesterol (mg/dl)", min_value=0, max_value=150, value=30, disabled=not use_vldl) if use_vldl else 0
with v_col2:
    triglycerides = st.number_input("Triglycerides (mg/dl)", min_value=0, max_value=1000, value=150, disabled=not use_tg) if use_tg else 0

total_chol = int(ldl + hdl + vldl)
non_hdl_chol = int(total_chol - hdl) if use_hdl else int(total_chol)

st.info(
    f"**Total Serum Cholesterol (Model Input `chol`):** {total_chol} mg/dl  |  "
    f"**Non-HDL Cholesterol:** {non_hdl_chol} mg/dl"
)

with st.expander("ℹ️ Cholesterol Types Reference (LDL, HDL, VLDL, Non-HDL, Triglycerides)"):
    st.markdown("""
- **LDL ("Bad" cholesterol):** Carries cholesterol to your cells. Excess LDL can build up as plaque in your arteries, raising the risk of heart disease and stroke.
- **HDL ("Good" cholesterol):** Picks up excess cholesterol from the bloodstream and carries it back to the liver for removal, helping protect your arteries.
- **VLDL:** Made by the liver mainly to transport triglycerides; high levels can also contribute to plaque buildup.
- **Non-HDL cholesterol:** Total cholesterol minus HDL. It captures LDL, VLDL, and other plaque-forming lipoproteins in one number.
- **Triglycerides:** Not a type of cholesterol, but another blood lipid that stores unused energy. High triglycerides—especially alongside high LDL or low HDL—increase cardiovascular risk.
""")

st.divider()

# 4. Lifestyle & Habits Section
st.subheader("🏃 Lifestyle & Habits")
life_col1, life_col2 = st.columns(2)

with life_col1:
    smoking = st.selectbox(
        "Smoking Status",
        options=["Never Smoked", "Former Smoker", "Current Smoker"]
    )
    alcohol = st.selectbox(
        "Alcohol Consumption",
        options=["None", "Moderate", "Heavy"]
    )
    physical_activity = st.selectbox(
        "Physical Activity (Regular exercise/walking in last 30 days)",
        options=["Yes (Active)", "No (Inactive)"]
    )

with life_col2:
    sleep_time = st.number_input(
        "Average Daily Sleep Time (Hours)",
        min_value=1.0, max_value=18.0, value=7.0, step=0.5,
        help="Sleeping less than 5 hours or more than 9 hours increases heart disease risk."
    )
    if sleep_time < 5.0:
        st.caption("⚠️ Short sleep (< 5 hrs) — elevated cardiovascular risk")
    elif sleep_time > 9.0:
        st.caption("⚠️ Excessive sleep (> 9 hrs) — elevated cardiovascular risk")
    else:
        st.caption("✅ Optimal sleep range (5 - 9 hrs)")

    bmi = st.number_input(
        "BMI (Body Mass Index)",
        min_value=10.0, max_value=60.0, value=23.5, step=0.1
    )
    if bmi < 18.5:
        bmi_cat = "Underweight"
    elif bmi < 25.0:
        bmi_cat = "Normal Weight"
    elif bmi < 30.0:
        bmi_cat = "Overweight"
    else:
        bmi_cat = "Obese"
    st.caption(f"BMI Category: **{bmi_cat}**")

st.divider()

# 5. Medical & Family History Section
st.subheader("📋 Medical & Family History")
hist_col1, hist_col2, hist_col3 = st.columns(3)

with hist_col1:
    stroke_history = st.selectbox("History of Stroke", options=["No", "Yes"])
with hist_col2:
    kidney_disease = st.selectbox("Kidney Disease", options=["No", "Yes"])
with hist_col3:
    family_history = st.selectbox("Family History of Heart Disease", options=["No", "Yes"])

st.divider()

# Predict Button
if st.button("🔍 Predict Heart Disease Risk", use_container_width=True):
    patient_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": systolic_bp,
        "chol": total_chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    base_prob = float(model.predict_proba(patient_data)[0][1]) * 100

    # Lifestyle & Medical History Risk Factor Adjustment
    risk_boost = 0.0
    risk_factors = []

    if smoking == "Current Smoker":
        risk_boost += 6.0
        risk_factors.append("Current Smoker")
    elif smoking == "Former Smoker":
        risk_boost += 2.0
        risk_factors.append("Former Smoker")

    if alcohol == "Heavy":
        risk_boost += 4.0
        risk_factors.append("Heavy Alcohol Consumption")

    if physical_activity == "No (Inactive)":
        risk_boost += 4.0
        risk_factors.append("No Physical Activity (Last 30 Days)")

    if sleep_time < 5.0 or sleep_time > 9.0:
        risk_boost += 3.5
        risk_factors.append(f"Irregular Sleep ({sleep_time:.1f} hrs)")

    if bmi >= 30.0:
        risk_boost += 5.0
        risk_factors.append(f"Obesity (BMI {bmi:.1f})")
    elif bmi >= 25.0:
        risk_boost += 2.5
        risk_factors.append(f"Overweight (BMI {bmi:.1f})")

    if stroke_history == "Yes":
        risk_boost += 8.0
        risk_factors.append("History of Stroke")

    if kidney_disease == "Yes":
        risk_boost += 6.0
        risk_factors.append("Kidney Disease")

    if family_history == "Yes":
        risk_boost += 5.0
        risk_factors.append("Family History of Heart Disease")

    final_probability = min(99.5, base_prob + risk_boost)
    prediction = 1 if final_probability >= 50.0 else 0

    st.subheader("Diagnostic Result:")
    if prediction == 1:
        st.error(
            f"⚠️ **Heart Disease Detected** (Combined Risk Probability: **{final_probability:.2f}%** | "
            f"Base Clinical Model: {base_prob:.2f}%)"
        )
        st.warning("Recommendation: High clinical & lifestyle risk indicated. Consult a cardiologist for further evaluation.")
    else:
        st.success(
            f"✅ **No Heart Disease Detected** (Combined Risk Probability: **{final_probability:.2f}%** | "
            f"Base Clinical Model: {base_prob:.2f}%)"
        )
        st.info("Recommendation: Parameters appear within lower risk range. Maintain healthy lifestyle and regular check-ups.")

    st.markdown("### Recorded Clinical, Lifestyle & History Breakdown")
    st.write(f"- **Blood Pressure:** {systolic_bp} / {diastolic_bp} mm Hg")
    st.write(f"- **Blood Sugar:** Fasting {fasting_sugar} mg/dl | PP {pp_sugar} mg/dl (Mapped `fbs`: {fbs})")
    st.write(
        f"- **ST Segment Slope Breakdown:** Active = **{slope_name}** (Level/Points: **{oldpeak:.1f}**, Code: {slope}) | "
        f"Upsloping = **{upsloping_val:.1f}** | "
        f"Horizontal and Flat = **{horizontal_val:.1f}** | "
        f"Downsloping = **{downsloping_val:.1f}**"
    )
    st.write(
        f"- **Cholesterol Breakdown:** Total = **{total_chol} mg/dl** | "
        f"LDL = **{ldl if use_ldl else 'Not Selected'}** | "
        f"HDL = **{hdl if use_hdl else 'Not Selected'}** | "
        f"VLDL = **{vldl if use_vldl else 'Not Selected'}** | "
        f"Non-HDL = **{non_hdl_chol} mg/dl** | "
        f"Triglycerides = **{triglycerides if use_tg else 'Not Selected'}**"
    )
    st.write(
        f"- **Lifestyle & Habits:** Smoking = **{smoking}** | Alcohol = **{alcohol}** | "
        f"Physical Activity (30d) = **{physical_activity}** | Sleep = **{sleep_time:.1f} hrs/day** | "
        f"BMI = **{bmi:.1f} ({bmi_cat})**"
    )
    st.write(
        f"- **Medical & Family History:** Stroke = **{stroke_history}** | "
        f"Kidney Disease = **{kidney_disease}** | Family History = **{family_history}**"
    )
    if risk_factors:
        st.write(f"- **Identified Lifestyle/History Risk Factors:** {', '.join(risk_factors)}")