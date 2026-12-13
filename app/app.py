# ============================================================
# CUSTOMER CHURN PREDICTION - STREAMLIT APPLICATION
# ============================================================

# 1. Import required libraries
import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path
import sys


# Find the main project folder and make the src package importable.
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
if str(PROJECT_FOLDER) not in sys.path:
    sys.path.insert(0, str(PROJECT_FOLDER))

from src.database_manager import (
    initialize_database,
    save_prediction,
    get_prediction_history,
    clear_prediction_history,
)


# 2. Configure the Streamlit page
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize the SQLite database and its predictions table.
try:
    initialize_database()
except Exception as error:
    st.error(f"Unable to initialize the prediction database: {error}")
    st.stop()

# Professional dashboard styling
st.markdown("""
<style>

    /* Main page layout */
    .main .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Main headings */
    h1 {
        font-weight: 800;
        letter-spacing: -1px;
    }

    h2, h3 {
        font-weight: 700;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 18px;
        border-radius: 12px;
    }

    /* Form containers */
    [data-testid="stForm"] {
        border: 1px solid rgba(128, 128, 128, 0.3);
        padding: 22px;
        border-radius: 14px;
    }

    /* Buttons */
    .stButton > button,
    [data-testid="stFormSubmitButton"] button {
        border-radius: 10px;
        min-height: 44px;
        font-weight: 600;
    }

    /* Dividers */
    hr {
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }

</style>
""", unsafe_allow_html=True)


# 3. Load the saved Machine Learning model
@st.cache_resource
def load_model_bundle():
    # Find the main project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Locate the saved model bundle
    model_path = (
        project_folder
        / "models"
        / "final_churn_model.joblib"
    )

    # Stop with a clear error if the model file is missing
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


# Load the model safely
try:
    model_bundle = load_model_bundle()
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()
# 4. Load the SHAP explainer
@st.cache_resource
def load_shap_explainer():
    # Find the main project folder
    project_folder = Path(__file__).resolve().parent.parent

    # Locate the saved SHAP background dataset
    background_path = (
        project_folder
        / "models"
        / "shap_background_data.joblib"
    )

    if not background_path.exists():
        raise FileNotFoundError(
            f"SHAP background data not found: {background_path}"
        )

    # Load the 100 processed background customers
    background_data = joblib.load(background_path)

    # Extract the trained XGBoost classifier from the pipeline
    classifier = model_bundle["model"].named_steps["classifier"]

    # Create the SHAP TreeExplainer
    explainer = shap.TreeExplainer(
        model=classifier,
        data=background_data,
        feature_perturbation="interventional",
        model_output="probability"
    )

    return explainer


# Initialize the SHAP explainer safely
try:
    shap_explainer = load_shap_explainer()
except Exception as error:
    st.error(f"Unable to load SHAP explainer: {error}")
    st.stop()


# 5. Display the application heading and model information
st.title("📊 Customer Churn Prediction")
st.subheader("Predict Customer Churn Using Machine Learning")

st.write(
    "Enter a customer's information to estimate the likelihood "
    "that the customer will leave the company. The application "
    "uses a trained XGBoost model and SHAP explanations."
)

st.success("Machine Learning model loaded successfully!")
st.success("SHAP explainer loaded successfully!")

st.write("**Selected Model:** XGBoost")
st.write(
    f"**Classification Threshold:** "
    f"{model_bundle['threshold']:.0%}"
)


# 6. Collect customer information
st.header("Enter Customer Information")
st.write(
    "Please enter the customer's details to predict the likelihood of churn."
)

with st.form("customer_details_form"):

    # Personal information
    st.subheader("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No"
        )

    with col2:
        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

    # Account information
    st.subheader("2. Account Information")

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with col2:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    # Service information
    st.subheader("3. Services Information")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    # Billing information
    st.subheader("4. Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=150.0,
            value=70.0,
            step=0.01
        )

    with col2:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=0.01
        )

    # Submit button
    submitted = st.form_submit_button(
        "Submit Customer Details",
        use_container_width=True
    )


# 7. Predict churn and explain the prediction
if submitted:

    # Build the customer dictionary using the original training column names
    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    st.success("Customer information submitted successfully!")
    st.write("Submitted Customer Details:")
    st.json(customer_data)

    # Convert the customer dictionary into a one-row DataFrame
    customer_df = pd.DataFrame([customer_data])

    # Generate the probability that this customer will churn
        # Generate churn probability
    churn_probability = model_bundle["model"].predict_proba(
        customer_df
    )[0, 1]

    # Get the saved classification threshold
    threshold = model_bundle["threshold"]

    # Determine the final prediction
    if churn_probability >= threshold:
        prediction = "Churn"
    else:
        prediction = "Stayed"

    # Save this prediction permanently in the SQLite database.
    try:
        prediction_record_id = save_prediction(
            churn_probability,
            prediction,
            threshold
        )
    except Exception as error:
        st.error(f"The prediction was generated, but could not be saved: {error}")
        st.stop()

    st.caption(
        f"Prediction saved to permanent history (record #{prediction_record_id})."
    )

    # Display prediction results
    st.divider()
    st.header("Customer Churn Prediction Results")

        # Display prediction KPI cards
    st.subheader("Prediction Overview")

    # Determine customer risk status
    risk_status = (
        "High Risk" if prediction == "Churn"
        else "Lower Risk"
    )

    # Create three columns
    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric(
            label="Churn Probability",
            value=f"{churn_probability:.2%}"
        )

    with metric_col2:
        st.metric(
            label="Customer Risk Status",
            value=risk_status
        )

    with metric_col3:
        st.metric(
            label="Decision Threshold",
            value=f"{threshold:.0%}"
        )

    st.progress(float(churn_probability))

    if prediction == "Churn":
        st.error("⚠️ This customer is predicted to CHURN!")
        st.write(
            "The customer's churn probability is at or above "
            "the selected classification threshold."
        )
    else:
        st.success("✅ This customer is predicted to STAY!")
        st.write(
            "The customer's churn probability is below "
            "the selected classification threshold."
        )

    st.caption(f"Classification threshold: {threshold:.0%}")
        # Customer retention recommendations
    st.divider()

    st.subheader("Recommended Business Actions")

    recommendations = []

    if prediction == "Churn":

        # Short customer tenure
        if tenure <= 12:
            recommendations.append(
                "Contact the customer proactively and provide "
                "additional onboarding assistance."
            )

        # Month-to-month contract
        if contract == "Month-to-month":
            recommendations.append(
                "Explain the benefits of annual contracts "
                "and available subscription options."
            )

        # No online security
        if online_security == "No":
            recommendations.append(
                "Offer information and assistance about "
                "available online security services."
            )

        # No technical support
        if tech_support == "No":
            recommendations.append(
                "Explain available technical support services "
                "and how the customer can access them."
            )

        # High monthly charges
        if monthly_charges >= 80:
            recommendations.append(
                "Review the customer's current plan and "
                "explain suitable pricing options."
            )

        # Electronic check payment
        if payment_method == "Electronic check":
            recommendations.append(
                "Review the customer's billing experience "
                "and explain alternative payment methods."
            )

        if not recommendations:
            recommendations.append(
                "Contact the customer to understand their "
                "experience and identify possible concerns."
            )

        st.warning(
            "This customer has been identified as potentially "
            "at risk of leaving."
        )

    else:

        recommendations.append(
            "Continue providing reliable service and "
            "maintain regular customer engagement."
        )

        recommendations.append(
            "Monitor contract renewal dates and "
            "collect periodic customer feedback."
        )

        st.success(
            "No immediate high-risk intervention is indicated "
            "by the selected prediction threshold."
        )

    # Display recommended actions
    for number, recommendation in enumerate(
        recommendations, start=1
    ):
        st.markdown(
            f"**{number}.** {recommendation}"
        )

    st.caption(
        "These are suggested follow-up actions based on the "
        "customer profile and model classification. "
        "They are not guaranteed churn-prevention measures."
    )

    # 8. Generate the individual customer's SHAP explanation
    st.divider()
    st.header("Why Did the Model Make This Prediction?")
    st.write(
        "The chart and summaries below show which customer "
        "characteristics influenced the model's prediction."
    )

    # Retrieve the fitted preprocessing component from the pipeline
    preprocessor = (
        model_bundle["model"].named_steps["preprocessor"]
    )

    # Transform the customer's original input into the 45 model features
    customer_processed = preprocessor.transform(customer_df)

    # Convert a sparse matrix to a dense array when required
    if hasattr(customer_processed, "toarray"):
        customer_processed = customer_processed.toarray()

    # Retrieve the transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create a DataFrame with the same feature names used by XGBoost
    customer_processed_df = pd.DataFrame(
        customer_processed,
        columns=feature_names
    )

    # Calculate SHAP values for this customer
    customer_explanation = shap_explainer(customer_processed_df)
    contribution_values = customer_explanation.values[0]

    # Create a table of feature contributions
    contribution_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Value": contribution_values
    })

    # Human-readable names for original customer fields
    source_field_names = {
        "gender": "Gender",
        "Partner": "Partner status",
        "Dependents": "Dependents",
        "PhoneService": "Phone service",
        "MultipleLines": "Multiple lines",
        "InternetService": "Internet service",
        "OnlineSecurity": "Online security",
        "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection",
        "TechSupport": "Tech support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming movies",
        "Contract": "Contract",
        "PaperlessBilling": "Paperless billing",
        "PaymentMethod": "Payment method"
    }

    numerical_field_names = {
        "tenure": "Customer tenure (months)",
        "MonthlyCharges": "Monthly charges",
        "TotalCharges": "Total charges",
        "SeniorCitizen": "Senior citizen"
    }

    def get_readable_feature_name(feature_name):
        """Return a clear, customer-specific name for a model feature."""

        # Numerical features are already represented by their original values
        if feature_name.startswith("num__"):
            original_name = feature_name.replace("num__", "", 1)
            return numerical_field_names.get(
                original_name,
                original_name
            )

        # One-hot encoded categorical features have the format:
        # cat__OriginalColumn_Category
        if feature_name.startswith("cat__"):
            encoded_name = feature_name.replace("cat__", "", 1)

            # Match the encoded feature to its original customer field
            for field in source_field_names:
                prefix = field + "_"

                if encoded_name.startswith(prefix):
                    category = encoded_name[len(prefix):]
                    actual_value = str(customer_data[field])
                    readable_field = source_field_names[field]

                    # State whether the customer's value matches this category
                    if actual_value == category:
                        return f"{readable_field}: {actual_value}"

                    return f"{readable_field}: not {category}"

        return feature_name

    # Replace technical feature names with readable, accurate descriptions
    contribution_df["Feature"] = [
        get_readable_feature_name(name)
        for name in contribution_df["Feature"]
    ]

    # Select the five strongest positive SHAP contributions
    increasing_factors = (
        contribution_df[contribution_df["SHAP_Value"] > 0]
        .nlargest(5, "SHAP_Value")
    )

    # Select the five strongest negative SHAP contributions
    decreasing_factors = (
        contribution_df[contribution_df["SHAP_Value"] < 0]
        .nsmallest(5, "SHAP_Value")
    )

    # Display the contribution summaries in two columns
    st.subheader("Main Factors Influencing Churn")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Increasing Churn Risk**")

        if increasing_factors.empty:
            st.write("No positive feature contributions for this customer.")
        else:
            for _, row in increasing_factors.iterrows():
                st.write(
                    f"🔺 {row['Feature']}: "
                    f"+{row['SHAP_Value']:.3f}"
                )

    with col2:
        st.markdown("**Decreasing Churn Risk**")

        if decreasing_factors.empty:
            st.write("No negative feature contributions for this customer.")
        else:
            for _, row in decreasing_factors.iterrows():
                st.write(
                    f"🔻 {row['Feature']}: "
                    f"{row['SHAP_Value']:.3f}"
                )

        # Create human-readable feature names for waterfall chart
    readable_feature_names = [
        get_readable_feature_name(name)
        for name in feature_names
    ]

    # Create a new SHAP explanation with readable names
    readable_explanation = shap.Explanation(
        values=customer_explanation.values,
        base_values=customer_explanation.base_values,
        data=customer_explanation.data,
        feature_names=readable_feature_names
    )

    # Display waterfall chart
    shap.plots.waterfall(
        readable_explanation[0],
        max_display=10,
        show=False
    )

    # Get the generated chart
    shap_figure = plt.gcf()

    # Display chart in Streamlit
    st.pyplot(shap_figure, clear_figure=True)

    # Close the chart
    plt.close(shap_figure)

    st.success(
        "Customer prediction explanation generated successfully!"
    )
        # Create downloadable customer prediction report

    st.divider()

    st.subheader("Download Customer Report")

    # Create an empty list for report information
    report_rows = []

    # Add customer information
    for field, value in customer_data.items():
        report_rows.append({
            "Section": "Customer Information",
            "Item": field,
            "Value": value
        })

    # Add prediction information
    prediction_details = {
        "Model": model_bundle["model_name"],
        "Predicted Class": prediction,
        "Churn Probability": f"{churn_probability:.2%}",
        "Classification Threshold": f"{threshold:.0%}"
    }

    for field, value in prediction_details.items():
        report_rows.append({
            "Section": "Prediction Results",
            "Item": field,
            "Value": value
        })

    # Add SHAP feature contributions
    for _, row in contribution_df.iterrows():
        report_rows.append({
            "Section": "SHAP Explanation",
            "Item": row["Feature"],
            "Value": round(row["SHAP_Value"], 5)
        })

    # Add business recommendations
    for number, recommendation in enumerate(
        recommendations, start=1
    ):
        report_rows.append({
            "Section": "Business Recommendations",
            "Item": f"Recommendation {number}",
            "Value": recommendation
        })

    # Convert information into a DataFrame
    report_df = pd.DataFrame(report_rows)

    # Convert DataFrame into CSV
    report_csv = report_df.to_csv(index=False)

    # Display download button
    st.download_button(
        label="Download Customer Prediction Report",
        data=report_csv,
        file_name="customer_churn_prediction_report.csv",
        mime="text/csv",
        use_container_width=True
    )
# 9. Display prediction history stored in SQLite
st.divider()
st.header("Customer Prediction History")

try:
    history_records = get_prediction_history()
except Exception as error:
    st.error(f"Unable to retrieve prediction history: {error}")
    history_records = []

# Show a confirmation after the history has been cleared.
if st.session_state.pop("history_cleared_message", False):
    st.success("Prediction history cleared successfully!")

if history_records:
    # Convert database records into a DataFrame.
    history_df = pd.DataFrame(history_records)

    # Show records in the order they were originally saved.
    history_df = history_df.sort_values("id").reset_index(drop=True)

    # Create familiar customer labels for the history table.
    history_df.insert(
        0,
        "Customer",
        [f"Customer {number}" for number in range(1, len(history_df) + 1)]
    )

    # Convert stored probabilities and thresholds to percentages.
    history_df["churn_probability"] = (
        history_df["churn_probability"] * 100
    ).round(2)
    history_df["threshold"] = (
        history_df["threshold"] * 100
    ).round(2)

    # Give the columns clear names for display and download.
    history_df = history_df.rename(columns={
        "churn_probability": "Churn Probability (%)",
        "prediction": "Prediction",
        "threshold": "Threshold (%)",
        "created_at": "Date & Time"
    })

    # Keep only the columns that users need to see.
    history_df = history_df[[
        "Customer",
        "Churn Probability (%)",
        "Prediction",
        "Threshold (%)",
        "Date & Time"
    ]]

    # Display all saved predictions.
    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Display the total number of saved predictions.
    st.metric(
        "Total Customers Analyzed",
        len(history_df)
    )

    # Allow users to download the permanent prediction history.
    history_csv = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Prediction History",
        data=history_csv,
        file_name="customer_prediction_history.csv",
        mime="text/csv",
        use_container_width=True
    )

    # Clear the database history when requested.
    if st.button("Clear Prediction History"):
        try:
            clear_prediction_history()
            st.session_state["history_cleared_message"] = True
            st.rerun()
        except Exception as error:
            st.error(f"Unable to clear prediction history: {error}")

else:
    st.info(
        "No prediction history available yet. "
        "Submit customer details to begin."
    )
