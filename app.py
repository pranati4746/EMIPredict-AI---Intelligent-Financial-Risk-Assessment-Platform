import streamlit as st
import pandas as pd
import numpy as np
import joblib



xgb_classifier = joblib.load("xgb_classifier.pkl")
xgb_regressor = joblib.load("xgb_regressor.pkl")

classification_preprocessor = joblib.load(
    "classification_preprocessor.pkl"
)

regression_preprocessor = joblib.load(
    "regression_preprocessor.pkl"
)

label_encoder = joblib.load(
    "label_encoder.pkl"
)




st.set_page_config(
    page_title="EMI Predict AI",
    page_icon="💰",
    layout="wide"
)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("💰 EMI Predict AI")

    st.write(
        "AI-powered EMI eligibility and "
        "affordability assessment."
    )

    st.divider()

    st.subheader("📌 Project Features")

    st.write("✅ EMI Eligibility Prediction")
    st.write("✅ Maximum EMI Prediction")
    st.write("✅ Financial Feature Engineering")
    st.write("✅ Requested EMI Analysis")
    st.write("✅ AI-based Recommendation")

    st.divider()

    st.subheader("🤖 Models Used")

    st.write("• XGBoost Classifier")
    st.write("• XGBoost Regressor")

    st.divider()

    st.caption(
        "EMI Predict AI | Academic Project"
    )


st.title("💰 EMI Predict AI")

st.markdown(
    """
    ### AI-Powered EMI Eligibility & Affordability Assessment

    Evaluate EMI eligibility, estimate maximum affordable monthly EMI,
    and compare the requested loan against the customer's financial capacity.
    """
)

st.divider()

st.divider()

st.subheader("📋 Customer Financial Information")

st.info(
    "Enter the customer's personal, employment, income, "
    "expense, loan, and financial details. The AI model "
    "will use these inputs to estimate EMI eligibility "
    "and maximum affordable EMI."
)
# ==========================================
# PERSONAL & EMPLOYMENT DETAILS
# ==========================================

st.subheader("👤 Personal & Employment Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=26,
        max_value=59,
        value=30,
        step=1
    )

with col2:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col3:
    marital_status = st.selectbox(
        "Marital Status",
        ["Married", "Single"]
    )


col4, col5, col6 = st.columns(3)

with col4:
    education = st.selectbox(
        "Education",
        [
            "Graduate",
            "Post Graduate",
            "High School",
            "Professional"
        ]
    )

with col5:
    employment_type = st.selectbox(
        "Employment Type",
        [
            "Private",
            "Government",
            "Self-employed"
        ]
    )

with col6:
    years_of_employment = st.number_input(
        "Years of Employment",
        min_value=0.5,
        max_value=36.0,
        value=3.0,
        step=0.1
    )


col7, col8, col9 = st.columns(3)

with col7:
    company_type = st.selectbox(
        "Company Type",
        [
            "Large Indian",
            "MNC",
            "Mid-size",
            "Startup",
            "Small"
        ]
    )

with col8:
    house_type = st.selectbox(
        "House Type",
        [
            "Rented",
            "Own",
            "Family"
        ]
    )

with col9:
    family_size = st.number_input(
        "Family Size",
        min_value=1,
        max_value=5,
        value=3,
        step=1
    )

dependents = st.number_input(
    "Number of Dependents",
    min_value=0,
    max_value=4,
    value=1,
    step=1
)

st.divider()
# ==========================================
# INCOME & MONTHLY EXPENSES
# ==========================================

st.subheader("💵 Income & Monthly Expenses")

col1, col2, col3 = st.columns(3)

with col1:
    monthly_salary = st.number_input(
        "Monthly Salary (₹)",
        min_value=3967.0,
        max_value=499970.0,
        value=50000.0,
        step=1000.0
    )

with col2:
    monthly_rent = st.number_input(
        "Monthly Rent (₹)",
        min_value=0.0,
        max_value=80000.0,
        value=10000.0,
        step=500.0
    )

with col3:
    school_fees = st.number_input(
        "School Fees (₹)",
        min_value=0.0,
        max_value=15000.0,
        value=0.0,
        step=500.0
    )


col4, col5, col6 = st.columns(3)

with col4:
    college_fees = st.number_input(
        "College Fees (₹)",
        min_value=0.0,
        max_value=25000.0,
        value=0.0,
        step=500.0
    )

with col5:
    travel_expenses = st.number_input(
        "Travel Expenses (₹)",
        min_value=600.0,
        max_value=30300.0,
        value=3000.0,
        step=500.0
    )

with col6:
    groceries_utilities = st.number_input(
        "Groceries & Utilities (₹)",
        min_value=1800.0,
        max_value=71200.0,
        value=10000.0,
        step=500.0
    )


other_monthly_expenses = st.number_input(
    "Other Monthly Expenses (₹)",
    min_value=600.0,
    max_value=42900.0,
    value=5000.0,
    step=500.0
)

st.divider()
# ==========================================
# LOANS & FINANCIAL STATUS
# ==========================================

st.subheader("🏦 Loans & Financial Status")

col1, col2, col3 = st.columns(3)

with col1:
    existing_loans = st.selectbox(
        "Existing Loans",
        ["No", "Yes"]
    )

with col2:
    current_emi_amount = st.number_input(
        "Current EMI Amount (₹)",
        min_value=0.0,
        max_value=50000.0,
        value=0.0,
        step=500.0
    )

with col3:
    credit_score = st.number_input(
        "Credit Score",
        min_value=407.0,
        max_value=850.0,
        value=700.0,
        step=1.0
    )


col4, col5 = st.columns(2)

with col4:
    bank_balance = st.number_input(
        "Bank Balance (₹)",
        min_value=0.0,
        max_value=5000000.0,
        value=50000.0,
        step=5000.0
    )

with col5:
    emergency_fund = st.number_input(
        "Emergency Fund (₹)",
        min_value=0.0,
        max_value=3000000.0,
        value=25000.0,
        step=5000.0
    )

st.divider()
# ==========================================
# EMI REQUEST DETAILS
# ==========================================

st.subheader("💳 EMI Request Details")

col1, col2, col3 = st.columns(3)

with col1:
    emi_scenario = st.selectbox(
        "EMI Scenario",
        [
            "E-commerce Shopping EMI",
            "Education EMI",
            "Home Appliances EMI",
            "Personal Loan EMI",
            "Vehicle EMI"
        ],
        key="emi_scenario_input"
    )

with col2:
    requested_amount = st.number_input(
        "Requested Loan Amount (₹)",
        min_value=500.0,
        max_value=1000000.0,
        value=100000.0,
        step=5000.0,
        key="requested_amount_input"
    )

with col3:
    requested_tenure = st.number_input(
        "Requested Tenure (Months)",
        min_value=3,
        max_value=36,
        value=12,
        step=1,
        key="requested_tenure_input"
    )

st.divider()
# ==========================================
# FEATURE ENGINEERING
# ==========================================

# 1. Total Monthly Expenses

total_monthly_expenses = (
    monthly_rent
    + school_fees
    + college_fees
    + travel_expenses
    + groceries_utilities
    + other_monthly_expenses
)


# 2. Debt-to-Income Ratio

debt_to_income_ratio = (
    current_emi_amount
    / monthly_salary
)


# 3. Expense-to-Income Ratio

expense_to_income_ratio = (
    total_monthly_expenses
    / monthly_salary
)


# 4. Affordability Ratio

affordability_ratio = (
    (
        monthly_salary
        - total_monthly_expenses
        - current_emi_amount
    )
    / monthly_salary
)


# 5. Employment Stability

employment_stability = (
    years_of_employment
    / age
)


# 6. Financial Buffer Ratio

financial_buffer_ratio = (
    emergency_fund
    / (total_monthly_expenses + 1)
)
# ==========================================
# CREATE INPUT DATAFRAME
# ==========================================

input_data = pd.DataFrame([{
    "age": age,
    "gender": gender,
    "marital_status": marital_status,
    "education": education,
    "monthly_salary": monthly_salary,
    "employment_type": employment_type,
    "years_of_employment": years_of_employment,
    "company_type": company_type,
    "house_type": house_type,
    "monthly_rent": monthly_rent,
    "family_size": family_size,
    "dependents": dependents,
    "school_fees": school_fees,
    "college_fees": college_fees,
    "travel_expenses": travel_expenses,
    "groceries_utilities": groceries_utilities,
    "other_monthly_expenses": other_monthly_expenses,
    "existing_loans": existing_loans,
    "current_emi_amount": current_emi_amount,
    "credit_score": credit_score,
    "bank_balance": bank_balance,
    "emergency_fund": emergency_fund,
    "emi_scenario": emi_scenario,
    "requested_amount": requested_amount,
    "requested_tenure": requested_tenure,

    # Engineered features
    "total_monthly_expenses": total_monthly_expenses,
    "debt_to_income_ratio": debt_to_income_ratio,
    "expense_to_income_ratio": expense_to_income_ratio,
    "affordability_ratio": affordability_ratio,
    "employment_stability": employment_stability,
    "financial_buffer_ratio": financial_buffer_ratio
}])
# ==========================================
# PREDICTION
# ==========================================

st.divider()

st.subheader("🔮 EMI Prediction")

if st.button(
    "Predict EMI Eligibility & Maximum EMI",
    type="primary",
    use_container_width=True
):

    try:

        # ==========================================
        # GET FEATURES USED DURING TRAINING
        # ==========================================

        classification_features = (
            classification_preprocessor.feature_names_in_
        )

        regression_features = (
            regression_preprocessor.feature_names_in_
        )


        # ==========================================
        # PREPARE CLASSIFICATION INPUT
        # ==========================================

        X_class_input = input_data[
            classification_features
        ]


        X_class_processed = (
            classification_preprocessor.transform(
                X_class_input
            )
        )


        # ==========================================
        # CLASSIFICATION PREDICTION
        # ==========================================

        class_prediction = (
            xgb_classifier.predict(
                X_class_processed
            )
        )

        eligibility = (
            label_encoder.inverse_transform(
                class_prediction.astype(int)
            )[0]
        )


        # ==========================================
        # PREPARE REGRESSION INPUT
        # ==========================================

        X_reg_input = input_data[
            regression_features
        ]


        X_reg_processed = (
            regression_preprocessor.transform(
                X_reg_input
            )
        )


        # ==========================================
        # REGRESSION PREDICTION
        # ==========================================

        max_monthly_emi = (
            xgb_regressor.predict(
                X_reg_processed
            )[0]
        )

        max_monthly_emi = max(
            0,
            float(max_monthly_emi)
        )

        # ==========================================
        # REQUESTED LOAN EMI CALCULATION
        # ==========================================

        annual_interest_rate = 12.0

        monthly_interest_rate = (
            annual_interest_rate / 12 / 100
        )

        tenure_months = int(requested_tenure)

        if monthly_interest_rate > 0:

            requested_emi = (
                requested_amount
                * monthly_interest_rate
                * (1 + monthly_interest_rate) ** tenure_months
                /
                (
                    (1 + monthly_interest_rate) ** tenure_months
                    - 1
                )
            )

        else:

            requested_emi = (
                requested_amount / tenure_months
            )

        requested_emi = float(requested_emi)


        # ==========================================
        # EMI COMPARISON
        # ==========================================

        if requested_emi <= max_monthly_emi:

            emi_affordability = "Within estimated EMI capacity"

        else:

            emi_affordability = "Above estimated EMI capacity"
        # ==========================================
        # DISPLAY RESULTS
        # ==========================================

        st.divider()

        st.subheader("📊 EMI Prediction Results")


        col1, col2 = st.columns(2)


        # ------------------------------------------
        # ELIGIBILITY RESULT
        # ------------------------------------------

        with col1:

            if eligibility == "Eligible":

                st.success(
                    f"### ✅ {eligibility}"
                )

            elif eligibility == "High_Risk":

                st.warning(
                    f"### ⚠️ {eligibility}"
                )

            else:

                st.error(
                    f"### ❌ {eligibility}"
                )


        # ------------------------------------------
        # MAXIMUM EMI RESULT
        # ------------------------------------------

        with col2:

            st.info(
                f"### Maximum Monthly EMI\n"
                f"₹ {max_monthly_emi:,.2f}"
            )

        # ==========================================
        # REQUESTED EMI ANALYSIS
        # ==========================================

        st.divider()

        st.subheader("💰 Requested EMI Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Requested Loan Amount",
                f"₹ {requested_amount:,.2f}"
            )

        with col2:

            st.metric(
                "Requested EMI",
                f"₹ {requested_emi:,.2f}"
            )

        with col3:

            st.metric(
                "Maximum Estimated EMI",
                f"₹ {max_monthly_emi:,.2f}"
            )


        if requested_emi <= max_monthly_emi:

            st.success(
                f"✅ {emi_affordability}"
            )

            st.write(
                f"The requested EMI of "
                f"₹{requested_emi:,.2f} is within the "
                f"estimated maximum EMI of "
                f"₹{max_monthly_emi:,.2f}."
            )

        else:

            st.warning(
                f"⚠️ {emi_affordability}"
            )

            st.write(
                f"The requested EMI of "
                f"₹{requested_emi:,.2f} is higher than the "
                f"estimated maximum EMI of "
                f"₹{max_monthly_emi:,.2f}."
            )
        # ==========================================
        # FINAL RECOMMENDATION
        # ==========================================

        st.divider()

        st.subheader("💡 Final Recommendation")

        # Overall recommendation
        if eligibility == "Eligible" and requested_emi <= max_monthly_emi:

            st.success(
                "✅ Recommended: The customer appears eligible "
                "and the requested EMI is within the estimated "
                "maximum EMI capacity."
            )

        elif eligibility == "High_Risk":

            st.warning(
                "⚠️ Caution: The customer is classified as "
                "High Risk. Consider a lower loan amount or "
                "longer tenure."
            )

        elif eligibility == "Not_Eligible":

            st.error(
                "❌ Not Recommended: The customer is classified "
                "as Not Eligible based on the financial information "
                "provided."
            )

        elif requested_emi > max_monthly_emi:

            st.warning(
                "⚠️ The requested EMI is higher than the "
                "estimated affordable EMI. Consider reducing "
                "the requested loan amount or increasing the tenure."
            )
        # ==========================================
        # FEATURE ENGINEERING RESULTS
        # ==========================================

        with st.expander(
            "View Calculated Financial Features"
        ):

            feature_display = pd.DataFrame({

                "Feature": [
                    "Total Monthly Expenses",
                    "Debt-to-Income Ratio",
                    "Expense-to-Income Ratio",
                    "Affordability Ratio",
                    "Employment Stability",
                    "Financial Buffer Ratio"
                ],

                "Value": [
                    f"₹ {total_monthly_expenses:,.2f}",
                    f"{debt_to_income_ratio:.4f}",
                    f"{expense_to_income_ratio:.4f}",
                    f"{affordability_ratio:.4f}",
                    f"{employment_stability:.4f}",
                    f"{financial_buffer_ratio:.4f}"
                ]

            })

            st.dataframe(
                feature_display,
                use_container_width=True
            )


    except Exception as e:

        st.error(
            "Prediction could not be completed."
        )

        st.exception(e)
