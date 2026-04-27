import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ── Generate Dataset ──────────────────────────────────────────
np.random.seed(42)
n = 500

study_hours = np.random.uniform(1, 10, n)
attendance = np.random.uniform(50, 100, n)
prev_score = np.random.uniform(40, 100, n)
sleep_hours = np.random.uniform(4, 10, n)

final_score = (
    study_hours * 3.5 +
    attendance * 0.3 +
    prev_score * 0.4 +
    sleep_hours * 1.2 +
    np.random.normal(0, 3, n)
).clip(0, 100)

df = pd.DataFrame({
    'Study Hours': study_hours,
    'Attendance (%)': attendance,
    'Previous Score': prev_score,
    'Sleep Hours': sleep_hours,
    'Final Score': final_score
})

# ── Train Model ───────────────────────────────────────────────
X = df[['Study Hours', 'Attendance (%)', 'Previous Score', 'Sleep Hours']]
y = df['Final Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ── Streamlit App ─────────────────────────────────────────────
st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓")
st.title("🎓 Student Grade Predictor")
st.write(f"Model R² Score: **{round(r2*100, 2)}%** | Mean Error: **±{round(mae, 2)} marks**")
st.divider()

st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    study = st.slider("📚 Study Hours per Day", 1.0, 10.0, 5.0, 0.5)
    attendance = st.slider("🏫 Attendance (%)", 50.0, 100.0, 75.0, 1.0)

with col2:
    prev = st.slider("📝 Previous Score", 40.0, 100.0, 70.0, 1.0)
    sleep = st.slider("😴 Sleep Hours per Day", 4.0, 10.0, 7.0, 0.5)

if st.button("🔍 Predict Final Score"):
    input_data = pd.DataFrame([[study, attendance, prev, sleep]],
                               columns=['Study Hours', 'Attendance (%)', 'Previous Score', 'Sleep Hours'])
    prediction = model.predict(input_data)[0]
    prediction = max(0, min(100, prediction))

    st.divider()

    if prediction >= 75:
        grade = "A 🏆"
        color = "success"
    elif prediction >= 60:
        grade = "B 👍"
        color = "info"
    elif prediction >= 45:
        grade = "C ⚠️"
        color = "warning"
    else:
        grade = "D ❌"
        color = "error"

    if color == "success":
        st.success(f"🎯 Predicted Score: **{round(prediction, 1)} / 100** — Grade: **{grade}**")
    elif color == "info":
        st.info(f"🎯 Predicted Score: **{round(prediction, 1)} / 100** — Grade: **{grade}**")
    elif color == "warning":
        st.warning(f"🎯 Predicted Score: **{round(prediction, 1)} / 100** — Grade: **{grade}**")
    else:
        st.error(f"🎯 Predicted Score: **{round(prediction, 1)} / 100** — Grade: **{grade}**")

    # Chart
    st.divider()
    st.subheader("📊 How Each Factor Affects Your Score")
    factors = ['Study Hours', 'Attendance', 'Prev Score', 'Sleep Hours']
    values = [study*3.5, attendance*0.3, prev*0.4, sleep*1.2]
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0']

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(factors, values, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Contribution to Score')
    ax.set_title('Factor Contribution Analysis')
    ax.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    ax.tick_params(colors='white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', color='white', fontsize=10)
    st.pyplot(fig)

st.divider()
st.caption("Day 2 of 30-Day AI/ML Challenge by Udit Narayan Mohanty")