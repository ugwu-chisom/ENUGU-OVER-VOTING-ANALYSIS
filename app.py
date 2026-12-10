
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Enugu Over-Voting Detector",
    page_icon="🗳️",
    layout="wide"
)

# ==========================================
# 2. LOAD MODELS
# ==========================================
from pathlib import Path
import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

rf_path = MODEL_DIR / "random_forest_model.pkl"
iso_path = MODEL_DIR / "isolation_forest_model.pkl"

if not rf_path.exists():
    st.error(f"Random Forest model missing: {rf_path}")
    st.stop()

if not iso_path.exists():
    st.error(f"Isolation Forest model missing: {iso_path}")
    st.stop()

rf_model = joblib.load(rf_path)
iso_model = joblib.load(iso_path)

st.success("Both machine learning models loaded successfully!")

# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("🗳️ Enugu State Over-Voting Detection System")

st.write(
    "A machine learning application for identifying "
    "potential over-voting and unusual election records "
    "across polling units in Enugu State."
)

st.divider()

# ==========================================
# 4. LOAD MODELS
# ==========================================

try:
    rf_model, iso_model = load_models()
    st.success("Both machine learning models loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Upload Election Data",
        "Over-Voting Detection",
        "Model Analysis",
        "Prediction"
    ]
)

# ==========================================
# 6. REQUIRED COLUMNS
# ==========================================

required_columns = [
    "Polling_Unit",
    "LGA",
    "Registered_Voters",
    "Accredited_Voters",
    "Total_Votes_Cast",
    "Valid_Votes",
    "Rejected_Votes"
]

feature_columns = [
    "Registered_Voters",
    "Accredited_Voters",
    "Total_Votes_Cast",
    "Valid_Votes",
    "Rejected_Votes"
]


# ==========================================
# 7. DATA UPLOAD
# ==========================================

if "election_data" not in st.session_state:
    st.session_state.election_data = None


if page == "Upload Election Data":

    st.header("Upload Election Dataset")

    uploaded_file = st.file_uploader(
        "Upload your Enugu election CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            missing = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing:
                st.error(
                    f"Missing required columns: {missing}"
                )

            else:
                st.session_state.election_data = df

                st.success("Dataset uploaded successfully!")

                st.subheader("Dataset Preview")

                st.dataframe(df.head(20), use_container_width=True)

                st.write("Dataset shape:", df.shape)

        except Exception as e:
            st.error(f"Unable to read dataset: {e}")


# ==========================================
# 8. RETRIEVE DATA
# ==========================================

df = st.session_state.election_data


# ==========================================
# 9. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Election Analytics Dashboard")

    if df is None:

        st.info("Upload an election dataset to view the dashboard.")

    else:

        total_units = len(df)

        total_registered = df["Registered_Voters"].sum()

        total_accredited = df["Accredited_Voters"].sum()

        total_votes = df["Total_Votes_Cast"].sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Polling Units", total_units)

        col2.metric(
            "Registered Voters",
            f"{total_registered:,.0f}"
        )

        col3.metric(
            "Accredited Voters",
            f"{total_accredited:,.0f}"
        )

        col4.metric(
            "Total Votes Cast",
            f"{total_votes:,.0f}"
        )

        st.subheader("Election Dataset")

        st.dataframe(df, use_container_width=True)

        st.subheader("Votes Cast by LGA")

        lga_data = df.groupby("LGA")[
            "Total_Votes_Cast"
        ].sum()

        st.bar_chart(lga_data)


# ==========================================
# 10. OVER-VOTING DETECTION
# ==========================================

if page == "Over-Voting Detection":

    st.header("Potential Over-Voting Detection")

    if df is None:

        st.warning("Upload election data first.")

    else:

        results = df.copy()

        numeric = results[feature_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        invalid = (
            numeric.isna().any(axis=1)
            | (numeric < 0).any(axis=1)
            | (
                numeric["Accredited_Voters"]
                > numeric["Registered_Voters"]
            )
            | (
                numeric["Total_Votes_Cast"]
                > numeric["Registered_Voters"]
            )
            | (
                numeric["Valid_Votes"]
                + numeric["Rejected_Votes"]
                != numeric["Total_Votes_Cast"]
            )
        )

        results["Record_Quality"] = np.where(
            invalid,
            "Needs Verification",
            "Passed Basic Checks"
        )

        results["Over_Voting_Status"] = np.where(
            numeric["Total_Votes_Cast"]
            > numeric["Accredited_Voters"],
            "Potential Over-Voting",
            "No Over-Voting Detected"
        )

        results.loc[
            invalid,
            "Over_Voting_Status"
        ] = "Needs Verification"

        st.subheader("Detection Results")

        st.dataframe(results, use_container_width=True)

        flagged = results[
            results["Over_Voting_Status"]
            == "Potential Over-Voting"
        ]

        st.metric(
            "Potential Over-Voting Records",
            len(flagged)
        )

        st.subheader("Potentially Flagged Polling Units")

        st.dataframe(flagged, use_container_width=True)

        st.download_button(
            "Download Detection Results",
            results.to_csv(index=False),
            "enugu_overvoting_results.csv",
            "text/csv"
        )


# ==========================================
# 11. MODEL ANALYSIS
# ==========================================

if page == "Model Analysis":

    st.header("Machine Learning Model Analysis")

    if df is None:

        st.warning("Upload election data first.")

    else:

        valid_data = df[feature_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        valid_mask = (
            valid_data.notna().all(axis=1)
            & (valid_data >= 0).all(axis=1)
        )

        valid_data = valid_data.loc[valid_mask]

        if len(valid_data) == 0:

            st.error("No valid numerical records found.")

        else:

            rf_predictions = rf_model.predict(valid_data)

            iso_predictions = iso_model.predict(valid_data)

            analysis = df.loc[valid_mask].copy()

            analysis["Random_Forest_Result"] = np.where(
                rf_predictions == 1,
                "Potential Over-Voting",
                "No Over-Voting Predicted"
            )

            analysis["Isolation_Forest_Result"] = np.where(
                iso_predictions == -1,
                "Unusual Record",
                "Normal Record"
            )

            st.subheader("Model Results")

            st.dataframe(
                analysis[
                    [
                        "Polling_Unit",
                        "LGA",
                        "Random_Forest_Result",
                        "Isolation_Forest_Result"
                    ]
                ],
                use_container_width=True
            )

            st.metric(
                "Random Forest Positive Predictions",
                int((rf_predictions == 1).sum())
            )

            st.metric(
                "Isolation Forest Anomalies",
                int((iso_predictions == -1).sum())
            )

            st.caption(
                "Random Forest classifications require verified "
                "training labels. Isolation Forest flags unusual "
                "records, not confirmed over-voting."
            )


# ==========================================
# 12. INDIVIDUAL PREDICTION
# ==========================================

if page == "Prediction":

    st.header("Individual Polling Unit Assessment")

    st.write(
        "Enter election figures to assess a polling unit."
    )

    with st.form("prediction_form"):

        registered = st.number_input(
            "Registered Voters",
            min_value=0,
            step=1
        )

        accredited = st.number_input(
            "Accredited Voters",
            min_value=0,
            step=1
        )

        votes_cast = st.number_input(
            "Total Votes Cast",
            min_value=0,
            step=1
        )

        valid_votes = st.number_input(
            "Valid Votes",
            min_value=0,
            step=1
        )

        rejected_votes = st.number_input(
            "Rejected Votes",
            min_value=0,
            step=1
        )

        submit = st.form_submit_button(
            "Analyze Election Record"
        )

    if submit:

        if accredited > registered:

            st.error(
                "Accredited voters cannot exceed registered voters."
            )

        elif votes_cast > registered:

            st.error(
                "Total votes cast exceed registered voters."
            )

        elif valid_votes + rejected_votes != votes_cast:

            st.error(
                "Valid votes plus rejected votes must equal total votes cast."
            )

        else:

            new_data = pd.DataFrame([{
                "Registered_Voters": registered,
                "Accredited_Voters": accredited,
                "Total_Votes_Cast": votes_cast,
                "Valid_Votes": valid_votes,
                "Rejected_Votes": rejected_votes
            }])

            # Rule-based result
            if votes_cast > accredited:

                st.error(
                    "Potential Over-Voting Detected"
                )

            else:

                st.success(
                    "No Over-Voting Detected by the basic rule."
                )

            # Random Forest
            rf_result = rf_model.predict(new_data)[0]

            # Isolation Forest
            iso_result = iso_model.predict(new_data)[0]

            st.subheader("Machine Learning Results")

            if rf_result == 1:

                st.warning(
                    "Random Forest: Potential Over-Voting"
                )

            else:

                st.info(
                    "Random Forest: No Over-Voting Predicted"
                )

            if iso_result == -1:

                st.warning(
                    "Isolation Forest: Unusual Record"
                )

            else:

                st.success(
                    "Isolation Forest: Normal Record"
                )

            st.caption(
                "Model predictions are screening results, "
                "not proof of electoral misconduct."
            )


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.caption(
    "Enugu State Over-Voting Detection System | "
    "Developed using Python, Machine Learning and Streamlit."
)
