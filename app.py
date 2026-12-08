
import datetime as dt

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from huggingface_hub import hf_hub_download


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Bulldozer Price Predictor",
    page_icon="🚜",
    layout="wide"
)

MODEL_REPO_ID = "sajalsingh-09/bulldozer-price-prediction"
MODEL_FILENAME = "best_bulldozer_model.pkl"

NOT_SPECIFIED = "Not specified"


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1150px;
    }

    .hero {
        padding: 35px;
        border-radius: 15px;
        background: linear-gradient(120deg, #172b3a, #34566b);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
    }

    .hero p {
        color: #dce6ed;
        font-size: 17px;
    }

    .stButton button {
        width: 100%;
        border-radius: 8px;
        height: 48px;
        font-weight: bold;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🚜 Bulldozer Price Predictor</h1>
    <p>
        Predict the auction selling price of used heavy equipment
        using Machine Learning.
    </p>
    <p>
        Powered by a Tuned Random Forest Regression Model.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 4. MODEL LOADING (cached once per server process)
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_assets():
    """
    Download and unpickle the model ONCE, and precompute everything
    derived from it (feature list, dropdown options), so none of that
    work is repeated on later reruns.
    """

    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME
    )

    model = joblib.load(model_path)

    # We only ever predict one row at a time. Spinning up a thread pool
    # for every single-row prediction wastes CPU, so force n_jobs=1.
    final_step = model[-1]
    if hasattr(final_step, "n_jobs"):
        final_step.n_jobs = 1

    preprocessor = model.named_steps["preprocessor"]

    transformers = {
        name: columns
        for name, _, columns in preprocessor.transformers_
    }

    categorical_cols = list(transformers["cat"])

    encoder = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )

    # Dropdown options for every categorical column, built once.
    category_options = {}

    for column, categories in zip(categorical_cols, encoder.categories_):

        values = sorted(
            str(value)
            for value in categories
            if str(value) != "Missing"
        )

        category_options[column] = [NOT_SPECIFIED] + values

    feature_columns = list(preprocessor.feature_names_in_)

    return model, feature_columns, category_options


try:

    with st.spinner("Loading trained Random Forest model..."):
        model, feature_columns, category_options = load_assets()

except Exception as e:

    st.error("Unable to load the trained model.")
    st.code(str(e))
    st.stop()


def get_category_options(column):
    return category_options.get(column, [NOT_SPECIFIED])


# --------------------------------------------------
# 5. APPLICATION INTRODUCTION
# --------------------------------------------------

st.subheader("Equipment Specifications")

st.write(
    "Enter the bulldozer details below to estimate its "
    "historical auction selling price."
)

st.divider()


# --------------------------------------------------
# 6. USER INPUT FORM
# --------------------------------------------------

with st.form("prediction_form"):

    st.markdown("### Basic Information")

    col1, col2 = st.columns(2)

    with col1:

        year_made = st.number_input(
            "Year Manufactured",
            min_value=1900,
            max_value=2012,
            value=2005,
            step=1
        )

        machine_hours = st.number_input(
            "Machine Hours",
            min_value=0,
            max_value=1000000,
            value=5000,
            step=100
        )

    with col2:

        sale_date = st.date_input(
            "Auction Sale Date",
            value=dt.date(2010, 1, 1),
            min_value=dt.date(1989, 1, 17),
            max_value=dt.date(2012, 4, 28)
        )

        usage_band = st.selectbox(
            "Usage Band",
            get_category_options("UsageBand")
        )

    st.divider()

    st.markdown("### Equipment Details")

    col1, col2 = st.columns(2)

    with col1:

        product_size = st.selectbox(
            "Product Size",
            get_category_options("ProductSize")
        )

        product_group = st.selectbox(
            "Product Group",
            get_category_options("ProductGroup")
        )

        state = st.selectbox(
            "Auction State",
            get_category_options("state")
        )

        model_description = st.selectbox(
            "Machine Model Description",
            get_category_options("fiModelDesc")
        )

        drive_system = st.selectbox(
            "Drive System",
            get_category_options("Drive_System")
        )

        enclosure = st.selectbox(
            "Enclosure",
            get_category_options("Enclosure")
        )

    with col2:

        transmission = st.selectbox(
            "Transmission",
            get_category_options("Transmission")
        )

        hydraulics = st.selectbox(
            "Hydraulics",
            get_category_options("Hydraulics")
        )

        coupler = st.selectbox(
            "Coupler",
            get_category_options("Coupler")
        )

        track_type = st.selectbox(
            "Track Type",
            get_category_options("Track_Type")
        )

        tire_size = st.selectbox(
            "Tire Size",
            get_category_options("Tire_Size")
        )

    st.divider()

    submit = st.form_submit_button(
        "🚜 Predict Bulldozer Price"
    )


# --------------------------------------------------
# 7. CREATE INPUT DATAFRAME
# --------------------------------------------------

def create_input_data():

    # Start with all training features.
    # Missing values are handled by the fitted pipeline.

    input_data = {
        column: np.nan
        for column in feature_columns
    }

    # Numerical inputs

    numerical_values = {
        "YearMade": year_made,
        "MachineHoursCurrentMeter": machine_hours,
        "saleYear": sale_date.year,
        "saleMonth": sale_date.month,
        "saleDay": sale_date.day,
        "saleDayOfWeek": sale_date.weekday(),
        "saleDayOfYear": sale_date.timetuple().tm_yday,
        "saleQuarter": (sale_date.month - 1) // 3 + 1,
        "MachineAge": max(0, sale_date.year - year_made)
    }

    for column, value in numerical_values.items():

        if column in input_data:
            input_data[column] = value

    # Categorical inputs

    categorical_values = {
        "UsageBand": usage_band,
        "ProductSize": product_size,
        "ProductGroup": product_group,
        "state": state,
        "fiModelDesc": model_description,
        "Drive_System": drive_system,
        "Enclosure": enclosure,
        "Transmission": transmission,
        "Hydraulics": hydraulics,
        "Coupler": coupler,
        "Track_Type": track_type,
        "Tire_Size": tire_size
    }

    for column, value in categorical_values.items():

        if column in input_data:

            input_data[column] = (
                np.nan
                if value == NOT_SPECIFIED
                else value
            )

    return pd.DataFrame(
        [input_data],
        columns=feature_columns
    )


# --------------------------------------------------
# 8. MAKE PREDICTION (only runs when the button is clicked)
# --------------------------------------------------

if submit:

    input_df = create_input_data()

    try:

        prediction = model.predict(input_df)[0]

        prediction = max(0, float(prediction))

        machine_age = max(0, sale_date.year - year_made)

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Estimated Auction Price",
                f"${prediction:,.2f}"
            )

        with col2:

            st.metric(
                "Machine Age",
                f"{machine_age} Years"
            )

        st.success(
            "Bulldozer price prediction completed successfully!"
        )

        with st.expander("View Input Data"):

            # Shown vertically (feature -> value): easier to read than one
            # very wide row. astype(str) avoids mixed-type Arrow warnings.
            st.dataframe(
                input_df.T.rename(columns={0: "Value"}).astype(str)
            )

        st.info(
            "This estimate is based on historical auction records "
            "from 1989 to 2012. It is not a live market valuation."
        )

    except Exception as e:

        st.error("Prediction failed.")
        st.exception(e)


# --------------------------------------------------
# 9. MODEL INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Algorithm",
    "Random Forest"
)

col2.metric(
    "Validation RMSLE",
    "0.2883"
)

col3.metric(
    "Training Records",
    "330,158"
)

st.caption(
    "Built using Python, Pandas, Scikit-learn, "
    "Hugging Face and Streamlit."
)