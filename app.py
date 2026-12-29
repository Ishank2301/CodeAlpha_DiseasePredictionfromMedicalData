import streamlit as st

from src.predict import predict_heart_disease

st.set_page_config(page_title="Heart dataset · Model lab", layout="wide")
st.title("Heart dataset · Model lab")
st.info("For learning only. Use fictional inputs. The output is a dataset label, "
        "not a diagnosis or an estimate of personal medical risk.")
st.write("Change the example features in the sidebar, then run the local classifier. "
         "The model uses a scaler and logistic regression fitted on the training split.")

with st.sidebar:
    st.markdown("### Example features")

    example = {}

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        example["age"] = st.slider("Age", 20, 100, 50, key="age")
        example["trestbps"] = st.slider("Blood Pressure", 80, 220, 120, key="bp")
        example["chol"] = st.slider("Cholesterol", 100, 600, 200, key="chol")
        example["thalach"] = st.slider("Max Heart Rate", 60, 220, 150, key="hr")

    with col_s2:
        example["sex"] = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x: "👩 Female" if x == 0 else "👨 Male",
            key="sex",
        )
        example["cp"] = st.selectbox("Chest Pain", [0, 1, 2, 3], key="cp")
        example["fbs"] = st.selectbox(
            "Blood Sugar",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            key="fbs",
        )
        example["exang"] = st.selectbox(
            "Exercise Angina",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes",
            key="exang",
        )

    st.markdown("---")
    example["restecg"] = st.selectbox("Rest ECG", [0, 1, 2], key="restecg")
    example["oldpeak"] = st.slider("ST Depression", 0.0, 7.0, 1.0, key="oldpeak")
    example["slope"] = st.selectbox("ST Slope", [0, 1, 2], key="slope")
    example["ca"] = st.selectbox("Major Vessels", [0, 1, 2, 3, 4], key="ca")
    example["thal"] = st.selectbox("Thalassemia", [0, 1, 2, 3], key="thal")


if st.button("Classify example", type="primary", key="predict"):
    try:
        label, score = predict_heart_disease(example)
    except (ImportError, ValueError, OSError, EOFError, AttributeError):
        st.error("Model unavailable. Run python train.py in this environment, then restart the app.")
    else:
        st.metric("Predicted dataset label", int(label))
        if score is not None:
            st.metric("Class 1 model score", f"{score:.1%}")

st.caption("The evaluation uses one stratified holdout from a deduplicated dataset. "
           "It does not establish clinical validity.")
