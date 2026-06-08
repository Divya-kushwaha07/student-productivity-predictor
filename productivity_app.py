import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Student Productivity Predictor",
    page_icon="🎓",
    layout="wide"
)

model = joblib.load("productivity_model.pkl")
scaler = joblib.load("scaler.pkl")

st.sidebar.title("🎓 About")

st.sidebar.write(
    """
Predict student productivity based on academic performance and daily lifestyle habits using Machine Learning.
"""
)

st.title("🎓 Student Productivity Predictor")

st.caption("Predict a student's productivity score using academic and lifestyle factors.")

st.subheader("📝 Student Information")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider("Study Hours", 0.0, 10.0, 5.0, 0.5)
    sleep_hours = st.slider("Sleep Hours", 0.0, 10.0, 7.0, 0.5)
    mobile_hours = st.slider("Mobile Hours", 0.0, 10.0, 5.0, 0.5)
    attendance = st.slider("Attendance (%)", 0, 100, 80)
    exercise = st.selectbox("Exercise Hours Per Day", [0, 1, 2])

with col2:
    stress = st.slider("Stress Level", 1, 10, 5)
    coding_hours = st.slider("Coding Hours", 0.0, 8.0, 4.0, 0.5)
    projects = st.slider("Projects Completed", 0, 10, 3)
    cgpa = st.slider("CGPA", 5.0, 10.0, 7.5, 0.1)
    college_hours = st.slider("College Hours", 4, 8, 6)

if st.button("🚀 Predict Productivity Score"):

    input_data = pd.DataFrame({
        "Study_Hours": [study_hours],
        "Sleep_Hours": [sleep_hours],
        "Mobile_Hours": [mobile_hours],
        "Attendance": [attendance],
        "Exercise": [exercise],
        "Stress": [stress],
        "Coding_Hours": [coding_hours],
        "Projects": [projects],
        "CGPA": [cgpa],
        "College_Hours": [college_hours]
    })

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    prediction = np.clip(prediction, 1, 99)

    st.divider()
    st.subheader("📊 Prediction Result")

    st.metric(label="Predicted Productivity Score", value=f"{prediction[0]:.2f}")

    score = prediction[0]

    st.subheader("🏆 Productivity Category")

    if score >= 80:
        st.success("Excellent Productivity 🚀")

    elif score >= 60:
        st.info("Good Productivity 👍")

    elif score >= 40:
        st.warning("Average Productivity ⚠️")

    else:
        st.error("Low Productivity 📉")

    st.subheader("📌 Recommendations")
    
    if score < 40:
        st.write("📌 Recommendations:")
        st.write("- Increase study hours")
        st.write("- Reduce mobile usage")
        st.write("- Improve coding practice")
        st.write("- Manage stress levels")

    elif score < 80:
        st.write("📌 Recommendations:")
        st.write("- Maintain consistency")
        st.write("- Work on more projects")
        st.write("- Improve coding skills")

    else:
        st.write("📌 Recommendations:")
        st.write("- Excellent performance")
        st.write("- Continue current habits")
        st.write("- Mentor other students")

st.markdown("---")
st.caption("Built with Python • Pandas • NumPy • Scikit-Learn • Streamlit")