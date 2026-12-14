# 🗳️ Enugu State Over-Voting Analysis and Prediction System

## Project Overview

The Enugu State Over-Voting Analysis and Prediction System is a data analysis and Machine Learning application developed to screen polling-unit election records for potential over-voting and unusual electoral patterns.

The system uses Python, Pandas, NumPy, and Scikit-learn to process electoral data, identify possible inconsistencies, and detect unusual patterns using the Isolation Forest algorithm.

An interactive web application was developed with Streamlit to allow users to upload election datasets, analyse polling-unit records, view screening results, and assess individual polling units.

## 🎯 Project Objectives

- Analyse polling-unit election records in Enugu State.
- Identify potential over-voting cases.
- Compare listed party votes with accredited voters.
- Detect unusual numerical patterns in election data.
- Develop an interactive election analytics dashboard.
- Provide downloadable election screening reports.
- Demonstrate the application of Machine Learning to electoral data analysis.

## 🌐 Live Application

**Streamlit Application:**

https://enugu-over-voting-analysis-chisom.streamlit.app/

## 📊 Dataset Description

The application accepts election datasets in CSV format.

### Required Columns

| Column | Description |
|---|---|
| State | State name |
| LGA | Local Government Area |
| Ward | Electoral ward |
| PU-Code | Polling unit code |
| PU-Name | Polling unit name |
| Registered_Voters | Number of registered voters |
| Accredited_Voters | Number of accredited voters |

### Party Vote Columns

The application supports the following party columns:

- APC
- LP
- PDP
- NNPP

At least one supported party-vote column must be available.

Additional optional fields can include result-sheet information, transcription counts, and result-file references.

**Data source:** Document the original source of the CSV dataset used in each analysis. Any claims of official INEC provision or verification should be supported by the relevant records.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Isolation Forest
- Matplotlib
- Streamlit
- GitHub
- Streamlit Community Cloud

## 🔬 Project Methodology

### 1. Data Collection and Upload

Election data is supplied in CSV format and uploaded through the Streamlit application.

### 2. Data Cleaning and Preprocessing

Pandas and NumPy are used to:

- Clean column names.
- Remove unnecessary spaces.
- Convert voter and party-vote fields into numeric values.
- Identify missing and invalid numerical records.
- Prepare data for analysis.

### 3. Exploratory Data Analysis

The application provides an analytical dashboard showing:

- Total polling units.
- Registered voters.
- Accredited voters.
- Votes in available party columns.
- Potentially flagged polling units.
- Records requiring verification.
- Party-vote totals and LGA-level visualizations.

### 4. Rule-Based Over-Voting Screening

The system calculates the sum of the available party-vote columns and compares it with the number of accredited voters.

The screening rule is:

**Listed Party Votes > Accredited Voters**

When this condition is satisfied, the polling unit is flagged as:

**Potential Over-Voting**

Records with missing or negative numerical values, or where accredited voters exceed registered voters, are marked for verification.

### 5. Machine Learning: Isolation Forest

The project uses Isolation Forest, an unsupervised Machine Learning algorithm designed to identify unusual patterns in numerical data.

The algorithm examines features such as:

- Registered voters.
- Accredited voters.
- Available party-vote totals.

The algorithm classifies records as:

- Typical Pattern
- Unusual Pattern - Review

The model is fitted to the uploaded dataset during analysis.

### 6. Individual Polling Unit Assessment

Users can manually enter:

- Registered voters.
- Accredited voters.
- APC votes.
- LP votes.
- PDP votes.
- NNPP votes.

The system calculates the entered party-vote total and checks it against accredited voters.

### 7. Results and Reporting

The application presents screening and anomaly-analysis results in interactive tables.

Users can download CSV reports for further investigation and documentation.

## ✨ Key Application Features

- Interactive Streamlit dashboard.
- CSV election-data upload.
- Automatic data validation.
- Polling-unit over-voting screening.
- Isolation Forest anomaly detection.
- Individual polling-unit assessment.
- LGA-level election visualizations.
- Downloadable screening reports.
- Downloadable anomaly-analysis reports.

## 📁 Project Structure

```text
enugu-over-voting-analysis/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── election_data.csv
│
└── notebooks/
    └── enugu_overvoting_analysis.ipynb
```

Adjust this structure to match the actual files in the GitHub repository.

## ⚙️ Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/ugwu-chisom/enugu-over-voting-analysis.git
```

### Step 2: Navigate to the project directory

```bash
cd enugu-over-voting-analysis
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will normally open at:

```text
http://localhost:8501
```

## 🧠 Machine Learning Approach

**Algorithm:** Isolation Forest

Isolation Forest is an unsupervised anomaly-detection algorithm that identifies observations that differ from the general patterns in a dataset.

The project uses this algorithm to identify unusual polling-unit numerical patterns that may require further examination.

The application also implements a separate rule-based screening method for comparing available party-vote totals with accredited voters.

## ⚠️ Limitations and Responsible Use

- The availability of party-vote columns depends on the uploaded dataset.
- The sum of available party columns may not represent all votes cast.
- Unusual patterns do not automatically indicate electoral misconduct.
- Potential over-voting flags are screening indicators, not legal findings.
- All flagged records require verification against official electoral documents.
- Isolation Forest does not learn confirmed over-voting labels or establish electoral fraud.

## 🚀 Future Improvements

- Expand party-vote coverage.
- Add election-year and election-type filters.
- Introduce ward-level analytics.
- Add supervised Machine Learning using verified electoral labels.
- Improve model evaluation and performance reporting.
- Generate downloadable PDF reports.
- Add more detailed electoral visualizations.

## 👨‍💻 Author

**UGWU CHISOM**

Aspiring AI and Machine Learning Engineer

GitHub: https://github.com/ugwu-chisom

## Acknowledgements

Developed as part of my AI and Machine Learning learning journey, demonstrating the application of Python, data analysis, and Machine Learning to electoral data analysis.

---

**Project:** Enugu State Over-Voting Analysis and Prediction System

**Deployment:** Streamlit Community Cloud

**Status:** Successfully deployed and available online.
