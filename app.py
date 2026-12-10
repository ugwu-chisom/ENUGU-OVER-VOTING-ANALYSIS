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
# 2. LOAD MACHINE LEARNING MODELS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RF_PATH = os.path.join(BASE_DIR, "random_forest_model.pkl")
ISO_PATH = os.path.join(BASE_DIR, "isolation_forest_model.pkl")

try:
    if not os.path.isfile(RF_PATH):
        raise FileNotFoundError(
            f"Random Forest model missing: {RF_PATH}"
        )

    if not os.path.isfile(ISO_PATH):
        raise FileNotFoundError(
            f"Isolation Forest model missing: {ISO_PATH}"
        )

    rf_model = joblib.load(RF_PATH)
    iso_model = joblib.load(ISO_PATH)

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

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
# 4. SIDEBAR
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
# 5. REQUIRED COLUMNS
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

            # Display actual CSV column names
            st.subheader("CSV Column Names")
            st.write(df.columns.tolist())

            # Clean column names
            df.columns = df.columns.str.strip()

            missing = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing:
                st.error(f"Missing required columns: {missing}")

            else:
                st.session_state.election_data = df

                st.success("Dataset uploaded successfully!")

                st.subheader("Dataset Preview")
                st.dataframe(
                    df.head(20),
                    use_container_width=True
                )

                st.write("Dataset shape:", df.shape)

        except Exception as e:
            st.error(f"Unable to read dataset: {e}")



# ==========================================
# 7. RETRIEVE DATA
# ==========================================

df = st.session_state.election_data

# ==========================================
# 8. DASHBOARD
# ==========================================

if page == "Dashboard":
    st.header("Election Analytics Dashboard")

    if df is None:
        st.info("Upload an election dataset to view the dashboard.")
    else:
        total_units = len(df)
        total_registered = df["Registered_Voters"].sum()
        total_accredited = df["Accredited_Voters"].sum()
        total_party_votes = df[party_columns].apply(pd.to_numeric, errors="coerce").sum().sum()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Polling Units", total_units)
        col2.metric("Registered Voters", f"{total_registered:,.0f}")
        col3.metric("Accredited Voters", f"{total_accredited:,.0f}")
        col4.metric("Votes for Listed Parties", f"{total_party_votes:,.0f}")
        st.subheader("Election Dataset")
        st.dataframe(df, use_container_width=True)

        st.subheader("Votes Cast by LGA")

        lga_data = df.copy()lga_data["Recorded_Party_Votes"] = ( lga_data[party_columns].apply(pd.to_numeric, errors="coerce").sum(axis=1))st.bar_chart( lga_data.groupby("LGA")["Recorded_Party_Votes"].sum())
# ==========================================
# 9. OVER-VOTING DETECTION
# ==========================================

if page == "Over-Voting Detection":

    st.header("Enugu Election Results Analysis")

    if df is None:
        st.warning("Upload election data first.")

    else:
        results = df.copy()

        numeric_columns = [
            "Registered_Voters",
            "Accredited_Voters"
        ] + party_columns

        for col in numeric_columns:
            results[col] = pd.to_numeric(
                results[col], errors="coerce"
            )

        results["Recorded_Party_Votes"] = (
            results[party_columns].sum(axis=1, min_count=1)
        )

        results["Record_Quality"] = np.where(
            results[numeric_columns].isna().any(axis=1),
            "Needs Verification",
            "Passed Basic Checks"
        )

        results["Over_Voting_Status"] = np.where(
            results["Recorded_Party_Votes"]
            > results["Accredited_Voters"],
            "Potential Over-Voting",
            "Requires Full Verification"
        )

        results.loc[
            results["Record_Quality"] == "Needs Verification",
            "Over_Voting_Status"
        ] = "Needs Verification"

        st.subheader("Election Analysis Results")

        st.dataframe(results, use_container_width=True)

        flagged = results[
            results["Over_Voting_Status"]
            == "Potential Over-Voting"
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric("Polling Units", len(results))

        col2.metric(
            "Potentially Flagged",
            len(flagged)
        )

        col3.metric(
            "Requires Verification",
            int(
                (results["Over_Voting_Status"]
                 == "Requires Full Verification").sum()
            )
        )

        st.subheader("Potentially Flagged Polling Units")

        st.dataframe(flagged, use_container_width=True)

        st.download_button(
            "Download Analysis Results",
            results.to_csv(index=False),
            "enugu_overvoting_results.csv",
            "text/csv"
        )

        st.info(
            "This analysis sums the four listed party columns. "
            "It does not represent total votes cast unless these "
            "columns account for every party. Confirmed over-voting "
            "requires complete election results and verification."
        )


# ==========================================
# 10. MODEL ANALYSIS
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
# 11. INDIVIDUAL PREDICTION
# ==========================================

if page == "Prediction":
    st.header("Individual Polling Unit Assessment")
    st.write("Enter election figures to assess a polling unit.")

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

        submit = st.form_submit_button("Analyze Election Record")

    if submit:
        if accredited > registered:
            st.error("Accredited voters cannot exceed registered voters.")
        elif votes_cast > registered:
            st.error("Total votes cast exceed registered voters.")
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
            }], columns=feature_columns)

            # Rule-based result
            if votes_cast > accredited:
                st.error("Potential Over-Voting Detected")
            else:
                st.success("No Over-Voting Detected by the basic rule.")

            # Random Forest
            rf_result = rf_model.predict(new_data)[0]

            # Isolation Forest
            iso_result = iso_model.predict(new_data)[0]

            st.subheader("Machine Learning Results")

            if rf_result == 1:
                st.warning("Random Forest: Potential Over-Voting")
            else:
                st.info("Random Forest: No Over-Voting Predicted")

            if iso_result == -1:
                st.warning("Isolation Forest: Unusual Record")
            else:
                st.success("Isolation Forest: Normal Record")

            st.caption(
                "Model predictions are screening results, "
                "not proof of electoral misconduct."
            )

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Enugu State Over-Voting Detection System | "
    "Developed using Python, Machine Learning and Streamlit."
)
