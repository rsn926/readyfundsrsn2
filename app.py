import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

st.set_page_config(
    page_title="ReadyFunds Analytics Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 1px 1px 5px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">💰 ReadyFunds Analytics Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Data-Driven Credit Solutions for MSMEs</p>', unsafe_allow_html=True)

# Check if models are trained
if not os.path.exists('models/classification_model.pkl'):
    st.error("⚠️ Models not found! Please run `python train_models.py` first.")
    st.info("""
    **Setup Instructions:**
    1. Ensure `msme_refined_dataset.xlsx` is in the root directory
    2. Run: `python train_models.py`
    3. Wait for training to complete (~2-3 minutes)
    4. Refresh this page
    """)
    st.stop()

# Load processed data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('processed_data.csv')
        df_clustered = pd.read_csv('clustered_data.csv')
        return df, df_clustered
    except:
        st.error("Data files not found. Please run train_models.py first.")
        st.stop()

df, df_clustered = load_data()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/money-bag.png", width=100)
    st.title("Navigation")
    st.info("""
    **Dashboard Pages:**
    - 🏠 Home (Current)
    - 📊 Executive Dashboard
    - 🎯 Customer Intelligence
    - 🔮 Predictive Engine
    - 🛡️ Risk Analytics
    """)
    
    st.markdown("---")
    st.markdown("### About ReadyFunds")
    st.markdown("""
    Offering financial services for MSMEs:
    - Invoice Financing
    - Revenue-Based Financing
    - Inventory Financing
    - Embedded POS Credit
    - Supply Chain Financing
    """)

# Main content
st.markdown("## 🎯 Welcome to Your Command Center")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="📋 Total MSMEs Surveyed",
        value=f"{len(df):,}",
        delta="100% Data Coverage"
    )

with col2:
    likely_users = len(df[df['Likelihood to Use Platform'].isin(['Very Likely', 'Likely'])])
    percentage = (likely_users / len(df)) * 100
    st.metric(
        label="✅ High Adoption Probability",
        value=f"{likely_users:,}",
        delta=f"{percentage:.1f}% of Total"
    )

with col3:
    avg_credit = df['Expected Credit Need (12 months)'].map({
        '<2 lakh': 1.0, '2–10 lakh': 6.0, '10–50 lakh': 30.0, 
        '50 lakh–1 crore': 75.0, '1 crore+': 150.0
    }).mean()
    st.metric(
        label="💰 Avg Credit Need",
        value=f"₹{avg_credit:.1f}L",
        delta="Next 12 Months"
    )

with col4:
    digital_ready = len(df[df['Comfort with App'] == 'Yes'])
    digital_pct = (digital_ready / len(df)) * 100
    st.metric(
        label="📱 Digital Ready",
        value=f"{digital_pct:.0f}%",
        delta="App Comfortable"
    )

st.markdown("---")

# Market Overview
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🏢 Industry Distribution")
    industry_counts = df['Industry'].value_counts()
    fig = px.pie(
        values=industry_counts.values,
        names=industry_counts.index,
        color_discrete_sequence=px.colors.qualitative.Set3,
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### 📊 Business Type Distribution")
    business_counts = df['Business Type'].value_counts()
    fig = px.bar(
        x=business_counts.index,
        y=business_counts.values,
        color=business_counts.values,
        color_continuous_scale='Blues'
    )
    fig.update_layout(
        xaxis_title="Business Type",
        yaxis_title="Count",
        showlegend=False,
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Adoption Analysis
st.markdown("### 📈 Platform Adoption Likelihood")

col1, col2 = st.columns([2, 1])

with col1:
    adoption_counts = df['Likelihood to Use Platform'].value_counts()
    adoption_order = ['Very Likely', 'Likely', 'Neutral', 'Unlikely', 'Very Unlikely']
    adoption_counts = adoption_counts.reindex(adoption_order)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=adoption_counts.index,
        y=adoption_counts.values,
        marker_color=['#2ecc71', '#27ae60', '#f39c12', '#e67e22', '#e74c3c'],
        text=adoption_counts.values,
        textposition='auto'
    ))
    fig.update_layout(
        xaxis_title="Adoption Likelihood",
        yaxis_title="Number of MSMEs",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("#### Key Insights")
    st.success(f"""
    **Positive Signals:**
    - {adoption_counts.get('Very Likely', 0)} Very Likely
    - {adoption_counts.get('Likely', 0)} Likely
    - **Total: {adoption_counts.get('Very Likely', 0) + adoption_counts.get('Likely', 0)} ({(adoption_counts.get('Very Likely', 0) + adoption_counts.get('Likely', 0)) / len(df) * 100:.1f}%)**
    """)
    
    st.warning(f"""
    **Neutral:**
    - {adoption_counts.get('Neutral', 0)} ({adoption_counts.get('Neutral', 0) / len(df) * 100:.1f}%)
    """)
    
    st.error(f"""
    **Unlikely:**
    - {adoption_counts.get('Unlikely', 0) + adoption_counts.get('Very Unlikely', 0)} ({(adoption_counts.get('Unlikely', 0) + adoption_counts.get('Very Unlikely', 0)) / len(df) * 100:.1f}%)
    """)

st.markdown("---")

# Credit Demand
st.markdown("### 💳 Credit Demand Analysis")

col1, col2 = st.columns(2)

with col1:
    credit_demand = df['Expected Credit Need (12 months)'].value_counts()
    credit_order = ['<2 lakh', '2–10 lakh', '10–50 lakh', '50 lakh–1 crore', '1 crore+']
    credit_demand = credit_demand.reindex(credit_order)
    
    fig = px.funnel(
        y=credit_demand.index,
        x=credit_demand.values,
        color=credit_demand.values,
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("#### Revenue vs Credit Need")
    
    # Create heatmap data
    revenue_credit = pd.crosstab(df['Monthly Revenue'], df['Expected Credit Need (12 months)'])
    
    fig = px.imshow(
        revenue_credit,
        labels=dict(x="Credit Need", y="Monthly Revenue", color="Count"),
        color_continuous_scale="YlOrRd",
        aspect="auto"
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Product Interest
st.markdown("### 🎁 Product Interest Analysis")

# Extract all products
all_products = []
for products in df['Interested Products'].dropna():
    all_products.extend([p.strip() for p in str(products).split(',')])

product_counts = pd.Series(all_products).value_counts()

fig = px.bar(
    x=product_counts.values,
    y=product_counts.index,
    orientation='h',
    color=product_counts.values,
    color_continuous_scale='Teal'
)
fig.update_layout(
    xaxis_title="Number of Interested MSMEs",
    yaxis_title="Product",
    height=400,
    showlegend=False
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Quick Stats
st.markdown("### 📌 Quick Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 💼 Credit Behavior")
    uses_credit = len(df[df['Uses Credit Currently'] == 'Yes'])
    st.info(f"**Current Credit Users:** {uses_credit} ({uses_credit/len(df)*100:.1f}%)")
    
    never_default = len(df[df['Default History'] == 'Never'])
    st.success(f"**Never Defaulted:** {never_default} ({never_default/len(df)*100:.1f}%)")

with col2:
    st.markdown("#### 📱 Technology Adoption")
    app_comfort = len(df[df['Comfort with App'] == 'Yes'])
    st.info(f"**App Comfortable:** {app_comfort} ({app_comfort/len(df)*100:.1f}%)")
    
    data_share = len(df[df['Willing to Share Data'] == 'Yes'])
    st.success(f"**Data Sharing OK:** {data_share} ({data_share/len(df)*100:.1f}%)")

with col3:
    st.markdown("#### 🏛️ Compliance")
    gst_filed = len(df[df['GST Filing'] == 'Yes'])
    st.info(f"**GST Compliant:** {gst_filed} ({gst_filed/len(df)*100:.1f}%)")
    
    digital_high = len(df[df['Digital Transactions %'].isin(['50–80%', '80%+'])])
    st.success(f"**High Digital Trans:** {digital_high} ({digital_high/len(df)*100:.1f}%)")

st.markdown("---")

# Call to action
st.markdown("## 🚀 Ready to Dive Deeper?")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("📊 Executive Dashboard", use_container_width=True):
        st.switch_page("pages/1_📊_Executive_Dashboard.py")

with col2:
    if st.button("🎯 Customer Intelligence", use_container_width=True):
        st.switch_page("pages/2_🎯_Customer_Intelligence.py")

with col3:
    if st.button("🔮 Predictive Engine", use_container_width=True):
        st.switch_page("pages/3_🔮_Predictive_Engine.py")

with col4:
    if st.button("🛡️ Risk Analytics", use_container_width=True):
        st.switch_page("pages/4_🛡️_Risk_Analytics.py")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 20px;'>
    <p><strong>ReadyFunds Analytics Dashboard</strong> | Built with ❤️ using Streamlit</p>
    <p>Data-Driven Decisions for Sustainable Growth</p>
</div>
""", unsafe_allow_html=True)
