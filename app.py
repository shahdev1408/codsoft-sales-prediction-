import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# --- Page Configuration ---
# Set the page to a wide layout with a custom title and icon.
st.set_page_config(
    page_title="FutureFlow | AI Sales Forecasting",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
# Inject custom CSS for a professional, "big tech" aesthetic.
def load_custom_css():
    st.markdown("""
    <style>
        /* Main font and background */
        html, body, [class*="st-"] {
            font-family: 'Inter', sans-serif;
            background-color: #0A0A0A; /* Near-black background */
            color: #E0E0E0;
        }

        /* Main app container */
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            padding-left: 3rem;
            padding-right: 3rem;
        }

        /* Sidebar styling */
        .st-emotion-cache-16txtl3 {
            background-color: #121212; /* Darker sidebar */
            border-right: 1px solid #2a2a2a;
        }
        .st-emotion-cache-16txtl3 h1 {
            color: #FFFFFF;
            font-weight: 700;
        }
        .st-emotion-cache-16txtl3 .st-emotion-cache-1d05954 { /* Sidebar header */
             border-bottom: 1px solid #2a2a2a;
             padding-bottom: 1rem;
        }

        /* Metric card styling */
        .metric-card {
            background-color: #1a1a1a;
            border-radius: 12px;
            padding: 25px;
            border: 1px solid #2a2a2a;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(5px);
            -webkit-backdrop-filter: blur(5px);
        }
        .metric-card h3 {
            font-size: 1.2rem;
            color: #a0a0a0;
            margin-bottom: 0.5rem;
            font-weight: 500;
        }
        .metric-card .value {
            font-size: 2.8rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .metric-card .delta {
            font-size: 1.1rem;
            font-weight: 500;
        }

        /* Tab styling */
        .st-emotion-cache-1h9usn1 button {
            background-color: transparent;
            color: #a0a0a0;
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 600;
        }
        .st-emotion-cache-1h9usn1 button[aria-selected="true"] {
            background-color: #2a2a2a;
            color: #FFFFFF;
        }

        /* Slider styling */
        .stSlider [data-baseweb="slider"] {
            background-color: #2a2a2a;
        }
        .stSlider [data-baseweb="slider"] > div:nth-child(2) {
            background: linear-gradient(90deg, #4A90E2, #8A2BE2);
        }

    </style>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    """, unsafe_allow_html=True)


# --- Data and Model Loading ---
# Use Streamlit's caching to load data and model only once.
@st.cache_data
def load_data(filepath):
    # Loads the sales dataset from a CSV file.
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        st.error(f"Error: Data file not found at '{filepath}'. Please check the path.")
        return None

@st.cache_resource
def load_model(filepath):
    # Loads the pre-trained sales prediction model.
    try:
        return joblib.load(filepath)
    except FileNotFoundError:
        st.error(f"Error: Model file not found at '{filepath}'. Please check the path.")
        return None

# --- Main Dashboard Application ---
def main():
    # Define file paths for the data and model.
    # Using raw strings (r"...") is a good practice for Windows paths.
    DATA_PATH = r"E:\codsoft data science\sales prediction\advertising.csv"
    MODEL_PATH = r"E:\codsoft data science\sales prediction\model.pkl"

    load_custom_css()

    # --- Sidebar for User Inputs ---
    with st.sidebar:
        st.markdown("<h1 style='font-weight: 700;'>FutureFlow AI</h1>", unsafe_allow_html=True)
        st.markdown("Forecasting Controls")
        st.markdown("---")

        df = load_data(DATA_PATH)
        if df is None:
            st.stop() # Stop execution if data isn't loaded

        # The feature names here must match your dataset's column names.
        feature_cols = ['TV', 'Radio', 'Newspaper']
        if not all(col in df.columns for col in feature_cols):
            st.error(f"Dataset is missing required columns. It must contain: {feature_cols}")
            st.stop()

        st.header("Investment Parameters")
        # Create sliders for each advertising channel.
        tv_spend = st.slider("📺 TV Advertising ($K)", int(df['TV'].min()), int(df['TV'].max()), int(df['TV'].mean()))
        radio_spend = st.slider("📻 Radio Advertising ($K)", int(df['Radio'].min()), int(df['Radio'].max()), int(df['Radio'].mean()))
        newspaper_spend = st.slider("📰 Newspaper Advertising ($K)", int(df['Newspaper'].min()), int(df['Newspaper'].max()), int(df['Newspaper'].mean()))
        
        st.markdown("---")
        st.info("Adjust the sliders to see the real-time impact on predicted sales.")


    # --- Main Panel Display ---
    st.title("AI-Powered Sales Forecasting Dashboard")
    st.markdown("Harnessing predictive analytics to unlock future revenue streams.")

    model = load_model(MODEL_PATH)
    if model is None:
        st.stop() # Stop execution if model isn't loaded

    # --- Prediction Logic ---
    # Create a DataFrame from the sidebar inputs.
    # The column names MUST exactly match the feature names the model was trained on.
    input_data = pd.DataFrame({
        'TV': [tv_spend],
        'Radio': [radio_spend],
        'Newspaper': [newspaper_spend],
    })

    # Get the prediction from the loaded model.
    prediction = model.predict(input_data)[0]
    avg_sales = df['Sales'].mean()
    delta = ((prediction - avg_sales) / avg_sales) * 100

    # --- KPI Metrics Display ---
    st.markdown("### Predicted Sales Revenue")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Predicted Sales</h3>
            <p class="value">${prediction:,.2f}K</p>
            <p class="delta" style="color: {'#3D9970' if delta >= 0 else '#FF4136'};">
                {'▲' if delta >= 0 else '▼'} {delta:.2f}% vs. Average
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        total_investment = input_data.sum(axis=1).iloc[0]
        # Avoid division by zero if investment is 0
        roi = ((prediction - total_investment) / total_investment) * 100 if total_investment > 0 else 0
        st.markdown(f"""
        <div class="metric-card">
            <h3>Predicted ROI</h3>
            <p class="value">{roi:.2f}%</p>
            <p class="delta" style="color: #a0a0a0;">Based on current investment</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Total Investment</h3>
            <p class="value">${total_investment:,.2f}K</p>
            <p class="delta" style="color: #a0a0a0;">Sum of all channels</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Tabs for Deeper Analysis ---
    tab1, tab2, tab3 = st.tabs(["📊 Historical Performance", "🔬 Feature Impact Analysis", "💡 Scenario Planner"])

    with tab1:
        st.header("Historical Sales Performance")
        # Simulate a date range for plotting purposes
        df['Date'] = pd.to_datetime(pd.date_range(start='2023-01-01', periods=len(df)))
        fig_hist = px.line(df, x='Date', y='Sales', title='Sales Trend Over Time', template="plotly_dark")
        fig_hist.update_layout(paper_bgcolor="#1a1a1a", plot_bgcolor="#1a1a1a", font_color="#E0E0E0", title_font_size=20, xaxis=dict(gridcolor='#2a2a2a'), yaxis=dict(gridcolor='#2a2a2a'))
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Correlation Between Investments and Sales")
        corr = df.corr()
        fig_corr = go.Figure(data=go.Heatmap(z=corr.values, x=corr.index.values, y=corr.columns.values, colorscale='Viridis', colorbar=dict(title='Correlation')))
        fig_corr.update_layout(title='Investment Channel Correlation Matrix', template="plotly_dark", paper_bgcolor="#1a1a1a", plot_bgcolor="#1a1a1a")
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab2:
        st.header("Understanding the Drivers of Sales")
        st.write("This chart shows the relative importance of each investment channel in the AI model's predictions.")
        
        # Check for feature_importances_ (for tree-based models) or coef_ (for linear models)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            importance_type = "Importance"
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_) # Use absolute value for magnitude
            importance_type = "Coefficient Magnitude"
        else:
            importances = None

        if importances is not None:
            feature_importance_df = pd.DataFrame({'feature': input_data.columns, 'importance': importances}).sort_values('importance', ascending=False)
            fig_imp = px.bar(feature_importance_df, x='importance', y='feature', orientation='h', title=f'Feature {importance_type}', template="plotly_dark", text='importance')
            fig_imp.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig_imp.update_layout(paper_bgcolor="#1a1a1a", plot_bgcolor="#1a1a1a", uniformtext_minsize=8, uniformtext_mode='hide')
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("The loaded model type (e.g., SVR) does not directly provide feature importances.")

    with tab3:
        st.header("Investment Scenario Planner")
        st.write("Simulate how changes in one investment channel affect sales, keeping others constant.")

        channel_to_analyze = st.selectbox('Select an investment channel to analyze:', options=input_data.columns, index=0)

        # Generate a range of values for the selected channel
        min_val = df[channel_to_analyze].min()
        max_val = df[channel_to_analyze].max()
        scenario_range = np.linspace(min_val, max_val, 50)

        # Create a temporary dataframe for prediction
        scenario_df = pd.DataFrame([input_data.iloc[0].to_dict()] * 50)
        scenario_df[channel_to_analyze] = scenario_range

        # Predict for all scenarios
        scenario_predictions = model.predict(scenario_df)

        # Plot the results
        fig_scenario = go.Figure()
        fig_scenario.add_trace(go.Scatter(x=scenario_range, y=scenario_predictions, mode='lines', name='Predicted Sales', line=dict(color='#4A90E2', width=3)))
        fig_scenario.add_vline(x=input_data[channel_to_analyze].iloc[0], line_width=2, line_dash="dash", line_color="red", annotation_text="Current Setting", annotation_position="top right")
        fig_scenario.update_layout(title=f'Impact of {channel_to_analyze} on Sales', xaxis_title=f'{channel_to_analyze} ($K)', yaxis_title='Predicted Sales ($K)', template="plotly_dark", paper_bgcolor="#1a1a1a", plot_bgcolor="#1a1a1a")
        st.plotly_chart(fig_scenario, use_container_width=True)


if __name__ == "__main__":
    main()
