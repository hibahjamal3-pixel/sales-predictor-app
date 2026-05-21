import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Set page configurations
st.set_page_config(
    page_title="AdROI - Advertising Sales Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling via CSS injection
st.markdown("""
<style>
    /* Main container background & font styling */
    .main {
        background-color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    
    /* Header styling */
    .title-text {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4F46E5 0%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle-text {
        font-size: 1.2rem;
        color: #64748B;
        font-weight: 400;
        margin-bottom: 2rem;
    }
    
    /* Custom KPI Card Styling */
    .kpi-container {
        display: flex;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    .kpi-card {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05), 0 2px 4px -2px rgb(0 0 0 / 0.05);
        border: 1px solid #e2e8f0;
        flex: 1;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
    }
    .kpi-val {
        font-size: 2rem;
        font-weight: 700;
        color: #1e293b;
        margin: 0.5rem 0;
    }
    .kpi-val-poly {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.5rem 0;
    }
    .kpi-label {
        font-size: 0.875rem;
        color: #64748B;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a;
        color: #f8fafc;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label {
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] .stSlider {
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    
    /* Section containers */
    .content-section {
        background: white;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05);
        border: 1px solid #e2e8f0;
        margin-bottom: 2rem;
    }
    
    /* Model comparison styling */
    .metric-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.875rem;
        font-weight: 600;
    }
    .badge-lr {
        background-color: #dbeafe;
        color: #1e40af;
    }
    .badge-poly {
        background-color: #d1fae5;
        color: #065f46;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------
# SESSION STATE & CALLBACKS FOR DYNAMIC SIDEBAR
# ---------------------------------------------

# Initialize values if not present
if 'tv' not in st.session_state:
    st.session_state.tv = 150.0
if 'radio' not in st.session_state:
    st.session_state.radio = 25.0
if 'newspaper' not in st.session_state:
    st.session_state.newspaper = 30.0
if 'campaign_preset' not in st.session_state:
    st.session_state.campaign_preset = "Balanced Mix"

def preset_changed():
    preset = st.session_state.campaign_preset
    if preset == "High TV Campaign":
        st.session_state.tv = 250.0
        st.session_state.radio = 40.0
        st.session_state.newspaper = 20.0
    elif preset == "Balanced Mix":
        st.session_state.tv = 150.0
        st.session_state.radio = 25.0
        st.session_state.newspaper = 30.0
    elif preset == "Digital/Radio Heavy":
        st.session_state.tv = 50.0
        st.session_state.radio = 45.0
        st.session_state.newspaper = 10.0
    elif preset == "Conservative/Low Budget":
        st.session_state.tv = 20.0
        st.session_state.radio = 10.0
        st.session_state.newspaper = 15.0

def slider_moved():
    # If the user adjusts sliders manually, reset the select box to "Manual Tuning"
    # only if it was set to some preset
    if st.session_state.campaign_preset != "Manual Tuning":
        st.session_state.campaign_preset = "Manual Tuning"

# ---------------------------------------------
# DATA LOAD & MODEL CACHING
# ---------------------------------------------

@st.cache_data
def load_and_train_models():
    # Load dataset
    df = pd.read_csv("advertising.csv")
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    
    # Train/Test Split (as in Jupyter Notebook)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 1. Train Simple Linear Regression Model
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    lr_metrics = {
        'mse': mean_squared_error(y_test, y_pred_lr),
        'r2': r2_score(y_test, y_pred_lr)
    }
    
    # 2. Train Polynomial Regression Model (Degree 2)
    poly = PolynomialFeatures(degree=2)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    
    poly_model = LinearRegression()
    poly_model.fit(X_train_poly, y_train)
    y_pred_poly = poly_model.predict(X_test_poly)
    poly_metrics = {
        'mse': mean_squared_error(y_test, y_pred_poly),
        'r2': r2_score(y_test, y_pred_poly)
    }
    
    return (df, lr_model, poly, poly_model, lr_metrics, poly_metrics, 
            X_train, X_test, y_train, y_test, y_pred_lr, y_pred_poly)

# Load data and models
(df, lr_model, poly, poly_model, lr_metrics, poly_metrics, 
 X_train, X_test, y_train, y_test, y_pred_lr, y_pred_poly) = load_and_train_models()

# ---------------------------------------------
# SIDEBAR CONTROL PANEL
# ---------------------------------------------

st.sidebar.markdown("<h2 style='text-align: center; color: white;'>⚙️ Control Panel</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Adjust the advertising budgets below or select a predefined scenario to see predictions instantly.")

# Preset selector
st.sidebar.selectbox(
    "Campaign Scenario Presets",
    options=["Manual Tuning", "High TV Campaign", "Balanced Mix", "Digital/Radio Heavy", "Conservative/Low Budget"],
    key="campaign_preset",
    on_change=preset_changed
)

st.sidebar.markdown("---")

# Sliders
tv = st.sidebar.slider(
    "TV Budget ($K)",
    min_value=0.0,
    max_value=350.0,
    step=1.0,
    key="tv",
    on_change=slider_moved
)

radio = st.sidebar.slider(
    "Radio Budget ($K)",
    min_value=0.0,
    max_value=100.0,
    step=0.5,
    key="radio",
    on_change=slider_moved
)

newspaper = st.sidebar.slider(
    "Newspaper Budget ($K)",
    min_value=0.0,
    max_value=150.0,
    step=0.5,
    key="newspaper",
    on_change=slider_moved
)

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Quick Tip:** Polynomial Regression (degree 2) includes cross-product terms like (TV × Radio), "
    "which models the synergistic effect of marketing channels working together!"
)

# ---------------------------------------------
# MAIN APP BODY
# ---------------------------------------------

# Title banner
st.markdown("<h1 class='title-text'>📊 AdROI Advertising Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>A state-of-the-art interactive machine learning dashboard for sales optimization and ROI calculation.</p>", unsafe_allow_html=True)

# Make Predictions for selected slider values
# Prepare input array
input_data = pd.DataFrame({'TV': [tv], 'Radio': [radio], 'Newspaper': [newspaper]})

# 1. Simple Linear Regression prediction
pred_lr = lr_model.predict(input_data)[0]

# 2. Polynomial Regression prediction
input_poly = poly.transform(input_data)
pred_poly = poly_model.predict(input_poly)[0]

# Calculate total budget
total_budget = tv + radio + newspaper

# Custom metrics display using premium HTML cards
st.markdown(f"""
<div class="kpi-container">
    <div class="kpi-card">
        <div class="kpi-label">📊 Total Marketing Spend</div>
        <div class="kpi-val">${total_budget:,.1f}K</div>
        <div style="font-size: 0.85rem; color: #64748B;">TV, Radio, & Newspaper combined</div>
    </div>
    <div class="kpi-card" style="border-left: 4px solid #4F46E5;">
        <div class="kpi-label">🔮 Linear Regression Prediction</div>
        <div class="kpi-val" style="color: #4F46E5;">{pred_lr:.2f}K</div>
        <div style="font-size: 0.85rem; color: #64748B;">Units Sold (R²: {lr_metrics['r2']:.4f})</div>
    </div>
    <div class="kpi-card" style="border-left: 4px solid #10B981; background-color: #f0fdf4;">
        <div class="kpi-label">🚀 Polynomial Regression (Recommended)</div>
        <div class="kpi-val-poly">{pred_poly:.2f}K</div>
        <div style="font-size: 0.85rem; color: #065f46; font-weight: 500;">Units Sold (R²: {poly_metrics['r2']:.4f})</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main tabs for different visualization/exploration features
tab_marginal, tab_3d, tab_diagnostics, tab_explorer = st.tabs([
    "📈 Marginal Channel Analysis", 
    "🌍 Multi-Channel Space (3D)", 
    "⚙️ Model Diagnostics", 
    "📁 Dataset Explorer"
])

# ---------------------------------------------
# TAB 1: MARGINAL CHANNEL ANALYSIS
# ---------------------------------------------
with tab_marginal:
    st.markdown("### Marginal Effect Curves")
    st.markdown(
        "These interactive plots display the actual dataset points alongside the predicted sales curve as you vary a single channel's budget, "
        "while keeping the other two channels fixed at the **Control Panel sliders' current values**."
    )
    
    col1, col2, col3 = st.columns(3)
    
    # Marginal TV Plot
    with col1:
        st.subheader("TV Advertising Effect")
        tv_vals = np.linspace(0, 350, 100)
        X_tv = pd.DataFrame({'TV': tv_vals, 'Radio': [radio]*100, 'Newspaper': [newspaper]*100})
        
        # Predictions
        y_tv_lr = lr_model.predict(X_tv)
        y_tv_poly = poly_model.predict(poly.transform(X_tv))
        
        fig_tv = go.Figure()
        # Scatter actual data
        fig_tv.add_trace(go.Scatter(x=df['TV'], y=df['Sales'], mode='markers', name='Actual Data', marker=dict(color='#94a3b8', opacity=0.5)))
        # Line for Linear
        fig_tv.add_trace(go.Scatter(x=tv_vals, y=y_tv_lr, mode='lines', name='Linear Fit', line=dict(color='#4F46E5', width=2, dash='dash')))
        # Line for Poly
        fig_tv.add_trace(go.Scatter(x=tv_vals, y=y_tv_poly, mode='lines', name='Polynomial Fit (Deg 2)', line=dict(color='#10B981', width=3)))
        # Indicator for current value
        fig_tv.add_trace(go.Scatter(x=[tv], y=[pred_poly], mode='markers+text', name='Current TV Point', 
                                    marker=dict(color='#EF4444', size=12, symbol='star'),
                                    text=[f"${tv}k Spend"], textposition="top center"))
        
        fig_tv.update_layout(
            xaxis_title="TV Budget ($K)",
            yaxis_title="Predicted Sales (K units)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(248, 250, 252, 0.8)',
            height=400
        )
        st.plotly_chart(fig_tv, use_container_width=True)

    # Marginal Radio Plot
    with col2:
        st.subheader("Radio Advertising Effect")
        radio_vals = np.linspace(0, 100, 100)
        X_rad = pd.DataFrame({'TV': [tv]*100, 'Radio': radio_vals, 'Newspaper': [newspaper]*100})
        
        # Predictions
        y_rad_lr = lr_model.predict(X_rad)
        y_rad_poly = poly_model.predict(poly.transform(X_rad))
        
        fig_rad = go.Figure()
        # Scatter actual data
        fig_rad.add_trace(go.Scatter(x=df['Radio'], y=df['Sales'], mode='markers', name='Actual Data', marker=dict(color='#94a3b8', opacity=0.5), showlegend=False))
        # Line for Linear
        fig_rad.add_trace(go.Scatter(x=radio_vals, y=y_rad_lr, mode='lines', name='Linear Fit', line=dict(color='#4F46E5', width=2, dash='dash'), showlegend=False))
        # Line for Poly
        fig_rad.add_trace(go.Scatter(x=radio_vals, y=y_rad_poly, mode='lines', name='Polynomial Fit (Deg 2)', line=dict(color='#10B981', width=3), showlegend=False))
        # Indicator for current value
        fig_rad.add_trace(go.Scatter(x=[radio], y=[pred_poly], mode='markers+text', name='Current Radio Point', 
                                    marker=dict(color='#EF4444', size=12, symbol='star'),
                                    text=[f"${radio}k Spend"], textposition="top center", showlegend=False))
        
        fig_rad.update_layout(
            xaxis_title="Radio Budget ($K)",
            yaxis_title="Predicted Sales (K units)",
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(248, 250, 252, 0.8)',
            height=400
        )
        st.plotly_chart(fig_rad, use_container_width=True)

    # Marginal Newspaper Plot
    with col3:
        st.subheader("Newspaper Advertising Effect")
        news_vals = np.linspace(0, 150, 100)
        X_news = pd.DataFrame({'TV': [tv]*100, 'Radio': [radio]*100, 'Newspaper': news_vals})
        
        # Predictions
        y_news_lr = lr_model.predict(X_news)
        y_news_poly = poly_model.predict(poly.transform(X_news))
        
        fig_news = go.Figure()
        # Scatter actual data
        fig_news.add_trace(go.Scatter(x=df['Newspaper'], y=df['Sales'], mode='markers', name='Actual Data', marker=dict(color='#94a3b8', opacity=0.5), showlegend=False))
        # Line for Linear
        fig_news.add_trace(go.Scatter(x=news_vals, y=y_news_lr, mode='lines', name='Linear Fit', line=dict(color='#4F46E5', width=2, dash='dash'), showlegend=False))
        # Line for Poly
        fig_news.add_trace(go.Scatter(x=news_vals, y=y_news_poly, mode='lines', name='Polynomial Fit (Deg 2)', line=dict(color='#10B981', width=3), showlegend=False))
        # Indicator for current value
        fig_news.add_trace(go.Scatter(x=[newspaper], y=[pred_poly], mode='markers+text', name='Current Newspaper Point', 
                                    marker=dict(color='#EF4444', size=12, symbol='star'),
                                    text=[f"${newspaper}k Spend"], textposition="top center", showlegend=False))
        
        fig_news.update_layout(
            xaxis_title="Newspaper Budget ($K)",
            yaxis_title="Predicted Sales (K units)",
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(248, 250, 252, 0.8)',
            height=400
        )
        st.plotly_chart(fig_news, use_container_width=True)

# ---------------------------------------------
# TAB 2: MULTI-CHANNEL SPACE (3D)
# ---------------------------------------------
with tab_3d:
    st.markdown("### Interactive 3D Advertising Space")
    st.markdown(
        "Visualize the entire multi-channel marketing landscape in interactive 3D space. "
        "Each data point shows the combination of TV, Radio, and Newspaper spending, with the color representing Sales volume. "
        "The red marker represents your **current selected campaign spending values** from the Control Panel."
    )
    
    # 3D Scatter Plot
    fig_3d = go.Figure()
    
    # Add historical dataset points
    fig_3d.add_trace(go.Scatter3d(
        x=df['TV'],
        y=df['Radio'],
        z=df['Newspaper'],
        mode='markers',
        marker=dict(
            size=5,
            color=df['Sales'],
            colorscale='Viridis',
            colorbar=dict(title='Sales (K units)', thickness=15, len=0.8),
            opacity=0.7
        ),
        name='Historical Sales',
        text=[f"Sales: {s}k" for s in df['Sales']],
        hoverinfo='text+x+y+z'
    ))
    
    # Add current slider point
    fig_3d.add_trace(go.Scatter3d(
        x=[tv],
        y=[radio],
        z=[newspaper],
        mode='markers',
        marker=dict(
            size=12,
            color='#EF4444',
            symbol='diamond',
            line=dict(color='white', width=2)
        ),
        name='Your Current Selection',
        text=[f"Current Prediction: {pred_poly:.2f}k Sales"],
        hoverinfo='text'
    ))
    
    fig_3d.update_layout(
        scene=dict(
            xaxis_title='TV Spend ($K)',
            yaxis_title='Radio Spend ($K)',
            zaxis_title='Newspaper Spend ($K)',
            bgcolor="rgb(248, 250, 252)",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=650,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    
    st.plotly_chart(fig_3d, use_container_width=True)

# ---------------------------------------------
# TAB 3: MODEL DIAGNOSTICS & COMPARISON
# ---------------------------------------------
with tab_diagnostics:
    st.markdown("### Model Comparison & Diagnostic plots")
    st.markdown("Compare the baseline Linear Regression model with the Polynomial Regression (degree=2) model.")
    
    # Metrics Table
    comparison_data = {
        "Metric": ["Mean Squared Error (MSE) ⬇️", "R² Score (Accuracy) ⬆️", "Complexity (Features)"],
        "Multiple Linear Regression": [f"{lr_metrics['mse']:.4f}", f"{lr_metrics['r2']:.4f}", "3 features"],
        "Polynomial Regression (Degree 2)": [f"{poly_metrics['mse']:.4f}", f"{poly_metrics['r2']:.4f}", f"{poly.n_output_features_} features"]
    }
    st.table(pd.DataFrame(comparison_data).set_index("Metric"))
    
    st.markdown(
        "**Why does Polynomial Regression perform better?**  \n"
        "By introducing squared terms (e.g. $TV^2$, $Radio^2$) and interaction terms (e.g. $TV \\times Radio$), the polynomial model "
        "learns how different channels interact. For instance, TV and Radio spending have a strong synergy—running campaigns on both "
        "simultaneously yields significantly higher sales than the sum of their individual effects. Simple linear regression fails to capture this."
    )
    
    col_diag1, col_diag2 = st.columns(2)
    
    with col_diag1:
        st.subheader("Actual vs. Predicted Sales")
        # Scatter actual vs pred on test set
        fig_eval = go.Figure()
        # LR
        fig_eval.add_trace(go.Scatter(x=y_test, y=y_pred_lr, mode='markers', name='Linear Regression', marker=dict(color='#4F46E5', opacity=0.6)))
        # Poly
        fig_eval.add_trace(go.Scatter(x=y_test, y=y_pred_poly, mode='markers', name='Polynomial Regression', marker=dict(color='#10B981', opacity=0.7)))
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred_poly.min())
        max_val = max(y_test.max(), y_pred_poly.max())
        fig_eval.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode='lines', name='Perfect Prediction', line=dict(color='#EF4444', width=2, dash='dash')))
        
        fig_eval.update_layout(
            xaxis_title="Actual Sales (K units)",
            yaxis_title="Predicted Sales (K units)",
            margin=dict(l=20, r=20, t=30, b=20),
            plot_bgcolor='rgba(248, 250, 252, 0.8)',
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        st.plotly_chart(fig_eval, use_container_width=True)
        
    with col_diag2:
        st.subheader("Residual Distributions")
        # Residuals
        res_lr = y_test - y_pred_lr
        res_poly = y_test - y_pred_poly
        
        fig_res = go.Figure()
        fig_res.add_trace(go.Histogram(x=res_lr, name='Linear Residuals', marker_color='#4F46E5', opacity=0.6, nbinsx=15))
        fig_res.add_trace(go.Histogram(x=res_poly, name='Polynomial Residuals', marker_color='#10B981', opacity=0.7, nbinsx=15))
        
        fig_res.update_layout(
            barmode='overlay',
            xaxis_title="Residual Value (Actual - Predicted)",
            yaxis_title="Count",
            margin=dict(l=20, r=20, t=30, b=20),
            plot_bgcolor='rgba(248, 250, 252, 0.8)',
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        st.plotly_chart(fig_res, use_container_width=True)

# ---------------------------------------------
# TAB 4: DATASET EXPLORER
# ---------------------------------------------
with tab_explorer:
    st.markdown("### Raw Dataset Explorer")
    st.markdown(
        "Examine the underlying advertising metrics dataset. You can filter the data by maximum sales, "
        "view dataset stats, and export the file."
    )
    
    # Filter slider
    max_sales_filter = st.slider("Filter: Show rows with Sales less than or equal to:", float(df['Sales'].min()), float(df['Sales'].max()), float(df['Sales'].max()))
    filtered_df = df[df['Sales'] <= max_sales_filter]
    
    col_exp1, col_exp2 = st.columns([2, 1])
    
    with col_exp1:
        st.subheader("Data Table")
        st.dataframe(filtered_df, use_container_width=True, height=350)
        
        # Download button
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered Data (CSV)",
            data=csv_data,
            file_name="advertising_filtered.csv",
            mime="text/csv"
        )
        
    with col_exp2:
        st.subheader("Summary Statistics")
        st.dataframe(filtered_df.describe().round(2), use_container_width=True)
        
        # Correlation Heatmap
        corr = df.corr()
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            labels=dict(color="Correlation"),
            x=['TV', 'Radio', 'Newspaper', 'Sales'],
            y=['TV', 'Radio', 'Newspaper', 'Sales'],
            title="Correlation Matrix Heatmap"
        )
        fig_corr.update_layout(
            margin=dict(l=20, r=20, t=40, b=20),
            height=250
        )
        st.plotly_chart(fig_corr, use_container_width=True)
