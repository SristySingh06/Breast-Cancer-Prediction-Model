import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide"
)


# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "breast_cancer_ann.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
DATA_PATH = BASE_DIR / "breast_cancer.csv"


# ============================================================
# FEATURE NAMES
# IMPORTANT:
# These must be in the SAME ORDER as used during model training.
# ============================================================

FEATURE_NAMES = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave_points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",

    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "concave_points_se",
    "symmetry_se",
    "fractal_dimension_se",

    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "area_worst",
    "smoothness_worst",
    "compactness_worst",
    "concavity_worst",
    "concave_points_worst",
    "symmetry_worst",
    "fractal_dimension_worst"
]


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():

    df = pd.read_csv(DATA_PATH)

    return df


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def make_prediction(input_values, model, scaler):

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [input_values],
        columns=FEATURE_NAMES
    )

    # Make sure all values are numeric
    input_data = input_data.astype(float)

    # Scale the input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # Probability
    probabilities = model.predict_proba(input_scaled)[0]

    # Convert prediction to label
    if prediction == 0:
        predicted_label = "Benign"
        confidence = probabilities[0] * 100
    else:
        predicted_label = "Malignant"
        confidence = probabilities[1] * 100

    return predicted_label, confidence, probabilities


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(
    predicted_label,
    confidence,
    probabilities,
    actual_diagnosis=None
):

    st.divider()

    st.subheader("🎯 Prediction Result")

    col1, col2, col3 = st.columns(3)

    # Model prediction
    with col1:

        st.metric(
            "Model Prediction",
            predicted_label
        )

    # Probability
    with col2:

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    # Actual diagnosis
    with col3:

        if actual_diagnosis is not None:

            st.metric(
                "Actual Diagnosis",
                actual_diagnosis
            )

        else:

            st.metric(
                "Input Type",
                "Manual"
            )


    # Prediction message

    if predicted_label == "Benign":

        st.success(
            "🟢 The model predicts that the tumor is BENIGN."
        )

    else:

        st.error(
            "🔴 The model predicts that the tumor is MALIGNANT."
        )


    # Compare actual and predicted

    if actual_diagnosis is not None:

        if predicted_label == actual_diagnosis:

            st.success(
                "✅ Correct Prediction"
            )

        else:

            st.warning(
                "⚠️ Incorrect Prediction for this sample."
            )


    # Probability breakdown

    st.subheader(
        "📊 Prediction Probability"
    )

    probability_df = pd.DataFrame(
        {
            "Diagnosis": [
                "Benign",
                "Malignant"
            ],
            "Probability": [
                probabilities[0] * 100,
                probabilities[1] * 100
            ]
        }
    )

    st.bar_chart(
        probability_df.set_index(
            "Diagnosis"
        )
    )


# ============================================================
# MAIN APP
# ============================================================

def main():

    # --------------------------------------------------------
    # LOAD MODEL AND SCALER
    # --------------------------------------------------------

    try:

        model, scaler = load_model()

    except FileNotFoundError as e:

        st.error(
            "❌ Model or scaler file not found."
        )

        st.write(
            "Please check that these files exist:"
        )

        st.code(
            "breast_cancer_ann.pkl\n"
            "scaler.pkl"
        )

        st.write(
            "Expected location:"
        )

        st.code(
            str(BASE_DIR)
        )

        st.stop()


    # --------------------------------------------------------
    # LOAD CSV
    # --------------------------------------------------------

    try:

        df = load_dataset()

    except FileNotFoundError:

        st.error(
            "❌ Dataset not found."
        )

        st.info(
            "Please make sure your dataset is located at:"
        )

        st.code(
            "data/breast_cancer.csv"
        )

        st.stop()


    # ========================================================
    # TITLE
    # ========================================================

    st.title(
        "🎗️ Breast Cancer Prediction System"
    )

    st.write(
        """
        This application uses an **Artificial Neural Network (ANN)**
        to predict whether a breast tumor is **Benign** or
        **Malignant**.
        """
    )

    st.warning(
        "⚠️ This application is for educational purposes only "
        "and is not a medical diagnostic tool."
    )


    # ========================================================
    # SIDEBAR
    # ========================================================

    st.sidebar.title(
        "📌 Project Information"
    )

    st.sidebar.write(
        "Model: Artificial Neural Network (ANN)"
    )

    st.sidebar.write(
        "Dataset: Breast Cancer Wisconsin Diagnostic Dataset"
    )

    st.sidebar.write(
        f"Dataset Samples: {len(df)}"
    )

    st.sidebar.write(
        f"Dataset Columns: {len(df.columns)}"
    )


    # ========================================================
    # CHECK FEATURES
    # ========================================================

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in df.columns
    ]

    if missing_features:

        st.error(
            "❌ Some required feature columns are missing "
            "from your CSV."
        )

        st.write(
            missing_features
        )

        st.stop()


    # ========================================================
    # SELECT INPUT METHOD
    # ========================================================

    st.header(
        "🔍 Select Input Method"
    )

    input_method = st.radio(
        "Choose how you want to provide the data:",
        [
            "✍️ Manual Input",
            "📄 Automatic Sample from CSV",
            "🎲 Random Dataset Sample"
        ],
        horizontal=True
    )


    # ========================================================
    # VARIABLES
    # ========================================================

    input_values = None

    actual_diagnosis = None


    # ========================================================
    # OPTION 1: MANUAL INPUT
    # ========================================================

    if input_method == "✍️ Manual Input":

        st.subheader(
            "✍️ Enter Feature Values Manually"
        )

        st.info(
            "Enter values for all 30 features."
        )

        input_values = []

        col1, col2, col3 = st.columns(3)


        for i, feature in enumerate(FEATURE_NAMES):

            if i < 10:

                with col1:

                    value = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=f"manual_{feature}"
                    )


            elif i < 20:

                with col2:

                    value = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=f"manual_{feature}"
                    )


            else:

                with col3:

                    value = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=f"manual_{feature}"
                    )


            input_values.append(value)


        # Prediction button

        if st.button(
            "🔍 Predict Manual Input",
            use_container_width=True
        ):

            try:

                predicted_label, confidence, probabilities = (
                    make_prediction(
                        input_values,
                        model,
                        scaler
                    )
                )


                display_result(
                    predicted_label,
                    confidence,
                    probabilities
                )


            except Exception as e:

                st.error(
                    "❌ Prediction failed."
                )

                st.exception(e)


    # ========================================================
    # OPTION 2: AUTOMATIC SAMPLE FROM CSV
    # ========================================================

    elif input_method == "📄 Automatic Sample from CSV":

        st.subheader(
            "📄 Select a Sample from breast_cancer.csv"
        )

        st.info(
            "Select a row number. The application will "
            "automatically load the 30 feature values."
        )


        # Select sample

        sample_number = st.number_input(
            "Select Sample Number",
            min_value=0,
            max_value=len(df) - 1,
            value=0,
            step=1
        )


        # Get selected row

        selected_row = df.iloc[
            sample_number
        ]


        # Get feature values

        input_values = [
            selected_row[feature]
            for feature in FEATURE_NAMES
        ]


        # Get actual diagnosis

        if "diagnosis" in df.columns:

            actual_value = selected_row[
                "diagnosis"
            ]


            if str(actual_value).upper() == "M":

                actual_diagnosis = "Malignant"


            elif str(actual_value).upper() == "B":

                actual_diagnosis = "Benign"


            elif str(actual_value) == "1":

                actual_diagnosis = "Malignant"


            elif str(actual_value) == "0":

                actual_diagnosis = "Benign"


        # Display selected row

        st.subheader(
            f"📊 Sample #{sample_number}"
        )


        display_df = pd.DataFrame(
            {
                "Feature": FEATURE_NAMES,
                "Value": input_values
            }
        )


        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


        # Prediction button

        if st.button(
            "🔍 Predict Automatic Sample",
            use_container_width=True
        ):

            try:

                predicted_label, confidence, probabilities = (
                    make_prediction(
                        input_values,
                        model,
                        scaler
                    )
                )


                display_result(
                    predicted_label,
                    confidence,
                    probabilities,
                    actual_diagnosis
                )


            except Exception as e:

                st.error(
                    "❌ Prediction failed."
                )

                st.exception(e)


    # ========================================================
    # OPTION 3: RANDOM DATASET SAMPLE
    # ========================================================

    else:

        st.subheader(
            "🎲 Random Dataset Sample"
        )

        st.info(
            "Click the button below to randomly select "
            "a sample from breast_cancer.csv."
        )


        # Generate random sample

        if st.button(
            "🎲 Generate Random Sample",
            use_container_width=True
        ):

            random_index = np.random.randint(
                0,
                len(df)
            )

            st.session_state.random_index = (
                random_index
            )


        # Check if sample has been generated

        if "random_index" in st.session_state:

            random_index = (
                st.session_state.random_index
            )


            selected_row = df.iloc[
                random_index
            ]


            # Feature values

            input_values = [
                selected_row[feature]
                for feature in FEATURE_NAMES
            ]


            # Actual diagnosis

            if "diagnosis" in df.columns:

                actual_value = selected_row[
                    "diagnosis"
                ]


                if str(actual_value).upper() == "M":

                    actual_diagnosis = "Malignant"


                elif str(actual_value).upper() == "B":

                    actual_diagnosis = "Benign"


                elif str(actual_value) == "1":

                    actual_diagnosis = "Malignant"


                elif str(actual_value) == "0":

                    actual_diagnosis = "Benign"


            st.success(
                f"🎲 Random Sample Selected: #{random_index}"
            )


            # Display features

            display_df = pd.DataFrame(
                {
                    "Feature": FEATURE_NAMES,
                    "Value": input_values
                }
            )


            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )


            # Prediction button

            if st.button(
                "🔍 Predict Random Sample",
                use_container_width=True
            ):

                try:

                    predicted_label, confidence, probabilities = (
                        make_prediction(
                            input_values,
                            model,
                            scaler
                        )
                    )


                    display_result(
                        predicted_label,
                        confidence,
                        probabilities,
                        actual_diagnosis
                    )


                except Exception as e:

                    st.error(
                        "❌ Prediction failed."
                    )

                    st.exception(e)


        else:

            st.info(
                "Click 'Generate Random Sample' to select a sample."
            )


    # ========================================================
    # FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "Breast Cancer Prediction Project | "
        "ANN (MLPClassifier) | "
        "Educational Use Only"
    )


# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":

    main()