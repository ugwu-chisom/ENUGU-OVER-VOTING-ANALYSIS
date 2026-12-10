import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Enugu Over-Voting Detector",
    page_icon="🗳️",
    layout="wide"
)

st.title("🗳️ Enugu State Over-Voting Detection System")
st.write(
    "A data-analysis application for screening polling-unit election "
    "records for possible over-voting and unusual patterns."
)
st.caption(
    "Screening results are not proof of electoral misconduct. "
    "All flagged records require documentary and official verification."
)
st.divider()

# =========================================================
# 2. DATASET STRUCTURE
# =========================================================
IDENTIFIER_COLUMNS = [
    "State", "LGA", "Ward", "PU-Code", "PU-Name"
]

VOTER_COLUMNS = [
    "Registered_Voters", "Accredited_Voters"
]

PARTY_COLUMNS = ["APC", "LP", "PDP", "NNPP"]

OPTIONAL_COLUMNS = [
    "Results_Found",
    "Transcription_Count",
    "Result_Sheet_Stamped",
    "Result_Sheet_Corrected",
    "Result_Sheet_Invalid",
    "Result_Sheet_Unclear",
    "Result_Sheet_Unsigned",
    "Results_File"
]

REQUIRED_COLUMNS = IDENTIFIER_COLUMNS + VOTER_COLUMNS

# =========================================================
# 3. SESSION STATE
# =========================================================
if "election_data" not in st.session_state:
    st.session_state.election_data = None

# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Upload Election Data",
        "Over-Voting Detection",
        "Model Analysis",
        "Individual Assessment"
    ]
)

# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================
def prepare_data(raw_df):
    """Clean headers and convert numeric election fields safely."""
    data = raw_df.copy()
    data.columns = data.columns.astype(str).str.strip()

    # Remove accidental spaces around values in text columns.
    for col in data.select_dtypes(include=["object"]).columns:
        data[col] = data[col].astype(str).str.strip()
        data[col] = data[col].replace({"nan": np.nan, "": np.nan})

    numeric_columns = VOTER_COLUMNS + [
        col for col in PARTY_COLUMNS if col in data.columns
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data


def add_screening_columns(data):
    """Add transparent rule-based screening results."""
    result = data.copy()
    available_parties = [
        col for col in PARTY_COLUMNS if col in result.columns
    ]

    if not available_parties:
        raise ValueError(
            "No supported party-vote columns found. "
            "Expected at least one of APC, LP, PDP or NNPP."
        )

    for col in VOTER_COLUMNS + available_parties:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    # This is only the sum of party columns available in this dataset.
    # It must not be called total votes cast unless all parties are present.
    result["Listed_Party_Votes"] = result[
        available_parties
    ].sum(axis=1, min_count=1)

    missing_numeric = result[
        VOTER_COLUMNS + available_parties
    ].isna().any(axis=1)

    negative_values = (
        result[VOTER_COLUMNS + available_parties] < 0
    ).any(axis=1)

    accredited_exceeds_registered = (
        result["Accredited_Voters"] > result["Registered_Voters"]
    )

    listed_party_votes_exceed_accredited = (
        result["Listed_Party_Votes"] > result["Accredited_Voters"]
    )

    result["Record_Quality"] = "Passed Basic Checks"
    result.loc[missing_numeric, "Record_Quality"] = "Needs Verification"
    result.loc[negative_values, "Record_Quality"] = "Needs Verification"
    result.loc[
        accredited_exceeds_registered, "Record_Quality"
    ] = "Needs Verification"

    result["Over_Voting_Status"] = "No Excess in Listed Party Votes Detected"

    result.loc[
        listed_party_votes_exceed_accredited,
        "Over_Voting_Status"
    ] = "Potential Over-Voting"

    result.loc[
        missing_numeric | negative_values | accredited_exceeds_registered,
        "Over_Voting_Status"
    ] = "Needs Verification"

    return result


# =========================================================
# 6. UPLOAD ELECTION DATA
# =========================================================
if page == "Upload Election Data":
    st.header("Upload Enugu Election Dataset")

    uploaded_file = st.file_uploader(
        "Choose your election CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            uploaded_file.seek(0)
            uploaded_df = pd.read_csv(uploaded_file)
            uploaded_df = prepare_data(uploaded_df)

            st.subheader("Detected CSV Column Names")
            st.write(uploaded_df.columns.tolist())

            missing = [
                col for col in REQUIRED_COLUMNS
                if col not in uploaded_df.columns
            ]

            available_parties = [
                col for col in PARTY_COLUMNS
                if col in uploaded_df.columns
            ]

            if missing:
                st.error(
                    "The following required columns are missing: "
                    + ", ".join(missing)
                )
                st.info(
                    "Required columns: " + ", ".join(REQUIRED_COLUMNS)
                )
            elif not available_parties:
                st.error(
                    "No party columns were found. At least one of "
                    "APC, LP, PDP or NNPP must be present."
                )
            else:
                st.session_state.election_data = uploaded_df
                st.success("Dataset uploaded and validated successfully.")

                st.write("Dataset shape:", uploaded_df.shape)
                st.write("Party columns found:", available_parties)

                st.subheader("Dataset Preview")
                st.dataframe(
                    uploaded_df.head(20),
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"Could not read the CSV file: {error}")

# =========================================================
# 7. RETRIEVE STORED DATA
# =========================================================
df = st.session_state.election_data

# =========================================================
# 8. DASHBOARD
# =========================================================
if page == "Dashboard":
    st.header("Election Analytics Dashboard")

    if df is None:
        st.info("Go to Upload Election Data and upload your CSV file.")
    else:
        try:
            analysis = add_screening_columns(df)

            total_units = len(analysis)
            total_registered = analysis["Registered_Voters"].sum()
            total_accredited = analysis["Accredited_Voters"].sum()
            listed_party_votes = analysis["Listed_Party_Votes"].sum()

            flagged_count = int(
                (analysis["Over_Voting_Status"] == "Potential Over-Voting").sum()
            )
            verification_count = int(
                (analysis["Over_Voting_Status"] == "Needs Verification").sum()
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Polling Units", f"{total_units:,}")
            c2.metric("Registered Voters", f"{total_registered:,.0f}")
            c3.metric("Accredited Voters", f"{total_accredited:,.0f}")

            c4, c5, c6 = st.columns(3)
            c4.metric("Votes in Listed Party Columns", f"{listed_party_votes:,.0f}")
            c5.metric("Potentially Flagged", f"{flagged_count:,}")
            c6.metric("Needs Verification", f"{verification_count:,}")

            st.subheader("Dataset Preview")
            st.dataframe(analysis.head(100), use_container_width=True)

            st.subheader("Listed Party Votes by LGA")
            lga_votes = analysis.groupby("LGA")[
                "Listed_Party_Votes"
            ].sum(min_count=1)
            st.bar_chart(lga_votes)

            st.subheader("Listed Party Vote Totals")
            available_parties = [
                col for col in PARTY_COLUMNS if col in analysis.columns
            ]
            party_totals = analysis[available_parties].sum()
            st.bar_chart(party_totals)

            st.warning(
                "The party-vote total includes only the party columns "
                "present in your CSV. It is not necessarily total votes cast."
            )

        except Exception as error:
            st.error(f"Dashboard could not be created: {error}")

# =========================================================
# 9. RULE-BASED OVER-VOTING SCREENING
# =========================================================
if page == "Over-Voting Detection":
    st.header("Potential Over-Voting Screening")

    if df is None:
        st.warning("Upload election data first.")
    else:
        try:
            results = add_screening_columns(df)

            flagged = results[
                results["Over_Voting_Status"] == "Potential Over-Voting"
            ]
            needs_review = results[
                results["Over_Voting_Status"] == "Needs Verification"
            ]

            a, b, c = st.columns(3)
            a.metric("Total Polling Units", len(results))
            b.metric("Potentially Flagged", len(flagged))
            c.metric("Needs Verification", len(needs_review))

            st.subheader("All Screening Results")
            st.dataframe(results, use_container_width=True)

            st.subheader("Potentially Flagged Polling Units")
            if flagged.empty:
                st.success("No records were flagged by this screening rule.")
            else:
                st.dataframe(flagged, use_container_width=True)

            st.subheader("Records Requiring Verification")
            st.dataframe(needs_review, use_container_width=True)

            csv_data = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Screening Results",
                data=csv_data,
                file_name="enugu_overvoting_screening_results.csv",
                mime="text/csv"
            )

            st.info(
                "Screening rule: the sum of the party-vote columns supplied "
                "is compared with Accredited_Voters. A result above the "
                "accredited count is flagged for investigation. This is not "
                "a definitive legal or electoral finding."
            )

        except Exception as error:
            st.error(f"Screening failed: {error}")

# =========================================================
# 10. UNSUPERVISED MODEL ANALYSIS
# =========================================================
if page == "Model Analysis":
    st.header("Unusual Election Record Analysis")

    if df is None:
        st.warning("Upload election data first.")
    else:
        try:
            available_parties = [
                col for col in PARTY_COLUMNS if col in df.columns
            ]
            model_features = VOTER_COLUMNS + available_parties

            model_data = df[model_features].apply(
                pd.to_numeric, errors="coerce"
            )

            valid_mask = (
                model_data.notna().all(axis=1)
                & (model_data >= 0).all(axis=1)
            )

            clean_data = model_data.loc[valid_mask].copy()

            if len(clean_data) < 5:
                st.warning(
                    "At least five complete, non-negative polling-unit "
                    "records are needed for this anomaly analysis."
                )
            else:
                contamination = st.slider(
                    "Expected proportion of unusual records",
                    min_value=0.01,
                    max_value=0.20,
                    value=0.05,
                    step=0.01
                )

                model = IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=42
                )

                predictions = model.fit_predict(clean_data)

                model_results = df.loc[valid_mask].copy()
                model_results["Anomaly_Result"] = np.where(
                    predictions == -1,
                    "Unusual Pattern - Review",
                    "Typical Pattern"
                )

                unusual = model_results[
                    model_results["Anomaly_Result"] == "Unusual Pattern - Review"
                ]

                st.metric("Records Analysed", len(clean_data))
                st.metric("Unusual Records", len(unusual))

                st.dataframe(model_results, use_container_width=True)

                st.download_button(
                    "Download Anomaly Analysis",
                    model_results.to_csv(index=False).encode("utf-8"),
                    "enugu_anomaly_analysis.csv",
                    "text/csv"
                )

                st.caption(
                    "Isolation Forest is fitted to the uploaded dataset. "
                    "It identifies unusual numerical patterns; it does not "
                    "learn confirmed over-voting labels and cannot prove fraud."
                )

        except Exception as error:
            st.error(f"Model analysis failed: {error}")

# =========================================================
# 11. INDIVIDUAL POLLING UNIT ASSESSMENT
# =========================================================
if page == "Individual Assessment":
    st.header("Individual Polling Unit Assessment")
    st.write(
        "Enter the figures available in your dataset. The assessment "
        "compares listed party votes with accredited voters."
    )

    with st.form("individual_assessment_form"):
        registered = st.number_input(
            "Registered Voters", min_value=0, step=1
        )
        accredited = st.number_input(
            "Accredited Voters", min_value=0, step=1
        )

        st.subheader("Party Votes")
        party_inputs = {}
        for party in PARTY_COLUMNS:
            party_inputs[party] = st.number_input(
                f"{party} votes", min_value=0, step=1
            )

        submitted = st.form_submit_button("Assess Polling Unit")

    if submitted:
        listed_votes = sum(party_inputs.values())

        st.metric("Sum of Entered Party Votes", f"{listed_votes:,}")

        if accredited > registered:
            st.error(
                "Needs verification: accredited voters exceed registered voters."
            )
        elif listed_votes > accredited:
            st.error(
                "Potential over-voting: entered party votes exceed accredited voters."
            )
        else:
            st.success(
                "No excess of entered party votes over accredited voters "
                "was detected by this basic check."
            )

        st.warning(
            "This assessment covers only the four party fields entered. "
            "It does not include other parties, rejected ballots or any "
            "unentered vote categories."
        )

# =========================================================
# 12. FOOTER
# =========================================================
st.divider()
st.caption(
    "Enugu State Over-Voting Detection System | "
    "Python, Pandas, Scikit-learn and Streamlit"
)
