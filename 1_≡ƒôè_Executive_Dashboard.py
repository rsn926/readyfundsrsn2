import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

st.set_page_config(page_title="Executive Dashboard", page_icon="📊", layout="wide")

st.title("📊 Executive Dashboard")
st.markdown("### High-Level Business Metrics & Performance Overview")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('processed_data.csv')
    df_clustered = pd.read_csv('clustered_data.csv')
    return df, df_clustered

@st.cache_resource
def load_models():
    classification_results = joblib.load('models/classification_results.pkl')
    regression_results = joblib.load('models/regression_results.pkl')
    metadata = joblib.load('models/metadata.pkl')
    return classification_results, regression_results, metadata

df, df_clustered = load_data()
classification_results, regression_results, metadata = load_models()

# Key Performance Indicators
st.markdown("## 🎯 Key Performance Indicators")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Total Market Size", f"{len(df):,}", delta="MSMEs Surveyed")

with col2:
    likely = len(df[df['Likelihood to Use Platform'].isin(['Very Likely', 'Likely'])])
    st.metric("Addressable Market", f"{likely:,}", delta=f"{likely/len(df)*100:.1f}%")

with col3:
    credit_mapping = {'<2 lakh': 1, '2–10 lakh': 6, '10–50 lakh': 30, '50 lakh–1 crore': 75, '1 crore+': 150}
    total_credit_demand = df['Expected Credit Need (12 months)'].map(credit_mapping).sum()
    st.metric("Total Credit Demand", f"₹{total_credit_demand:.0f}Cr", delta="Next 12 Months")

with col4:
    avg_ticket = df['Expected Credit Need (12 months)'].map(credit_mapping).mean()
    st.metric("Avg Ticket Size", f"₹{avg_ticket:.1f}L", delta="Per Customer")

with col5:
    # Calculate potential revenue (2% monthly on credit demand)
    potential_revenue = total_credit_demand * 0.02 * 12 * 10000000  # Convert to actual rupees
    st.metric("Potential Revenue", f"₹{potential_revenue/10000000:.1f}Cr", delta="@ 2% monthly")

st.markdown("---")

# Model Performance Summary
st.markdown("## 🤖 ML Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Classification Model Performance")
    
    # Get XGBoost results
    xgb_results = classification_results['XGBoost']
    
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        'Score': [
            xgb_results['accuracy'],
            xgb_results['precision'],
            xgb_results['recall'],
            xgb_results['f1'],
            xgb_results['roc_auc']
        ]
    })
    
    fig = px.bar(
        metrics_df,
        x='Metric',
        y='Score',
        text='Score',
        color='Score',
        color_continuous_scale='Greens'
    )
    fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    st.success(f"✅ Model Accuracy: {xgb_results['accuracy']:.2%}")

with col2:
    st.markdown("### Regression Model Performance")
    
    xgb_reg_results = regression_results['XGBoost']
    
    metrics_df = pd.DataFrame({
        'Metric': ['R² Score', 'RMSE', 'MAE'],
        'Score': [
            xgb_reg_results['r2'],
            xgb_reg_results['rmse'],
            xgb_reg_results['mae']
        ]
    })
    
    fig = px.bar(
        metrics_df,
        x='Metric',
        y='Score',
        text='Score',
        color='Score',
        color_continuous_scale='Blues'
    )
    fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    st.success(f"✅ R² Score: {xgb_reg_results['r2']:.2%}")

st.markdown("---")

# Market Segmentation
st.markdown("## 🏢 Market Segmentation Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### By Industry")
    industry_revenue = df.groupby('Industry').agg({
        'Industry': 'count',
        'Monthly Revenue': lambda x: x.map({
            '<50,000': 0.25, '50,000–2,00,000': 1.25, '2–10 lakh': 6,
            '10–50 lakh': 30, '50 lakh+': 75
        }).mean()
    }).rename(columns={'Industry': 'Count', 'Monthly Revenue': 'Avg Revenue (L)'})
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Bar(name='Count', x=industry_revenue.index, y=industry_revenue['Count'],
               marker_color='lightblue'),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(name='Avg Revenue', x=industry_revenue.index, y=industry_revenue['Avg Revenue (L)'],
                   mode='lines+markers', marker_color='red', line=dict(width=3)),
        secondary_y=True
    )
    
    fig.update_layout(height=400, showlegend=True)
    fig.update_yaxes(title_text="Count", secondary_y=False)
    fig.update_yaxes(title_text="Avg Revenue (L)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### By Business Type")
    biztype_adoption = pd.crosstab(
        df['Business Type'],
        df['Likelihood to Use Platform'].isin(['Very Likely', 'Likely']),
        normalize='index'
    ) * 100
    
    if True in biztype_adoption.columns:
        adoption_rates = biztype_adoption[True].sort_values(ascending=True)
        
        fig = px.bar(
            x=adoption_rates.values,
            y=adoption_rates.index,
            orientation='h',
            text=adoption_rates.values,
            color=adoption_rates.values,
            color_continuous_scale='RdYlGn'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            xaxis_title="Adoption Rate (%)",
            yaxis_title="Business Type",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Customer Journey Funnel
st.markdown("## 🎯 Customer Acquisition Funnel")

col1, col2 = st.columns([2, 1])

with col1:
    # Create funnel data
    total_market = len(df)
    digital_ready = len(df[df['Comfort with App'] == 'Yes'])
    data_willing = len(df[(df['Comfort with App'] == 'Yes') & (df['Willing to Share Data'] == 'Yes')])
    likely_users = len(df[(df['Comfort with App'] == 'Yes') & 
                          (df['Willing to Share Data'] == 'Yes') & 
                          (df['Likelihood to Use Platform'].isin(['Very Likely', 'Likely']))])
    
    funnel_data = pd.DataFrame({
        'Stage': ['Total Market', 'Digital Ready', 'Data Sharing OK', 'Likely to Use'],
        'Count': [total_market, digital_ready, data_willing, likely_users],
        'Percentage': [100, digital_ready/total_market*100, data_willing/total_market*100, likely_users/total_market*100]
    })
    
    fig = go.Figure()
    fig.add_trace(go.Funnel(
        y=funnel_data['Stage'],
        x=funnel_data['Count'],
        textinfo="value+percent initial",
        marker={"color": ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]}
    ))
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Conversion Rates")
    st.metric("Total Market", f"{total_market:,}", "100%")
    st.metric("Digital Ready", f"{digital_ready:,}", f"{digital_ready/total_market*100:.1f}%")
    st.metric("Data Willing", f"{data_willing:,}", f"{data_willing/total_market*100:.1f}%")
    st.metric("Likely Users", f"{likely_users:,}", f"{likely_users/total_market*100:.1f}%")
    
    st.markdown("---")
    st.info(f"""
    **Conversion Rate:** {likely_users/total_market*100:.1f}%
    
    **Expected Customers (Year 1):**  
    {int(likely_users * 0.6)} to {int(likely_users * 0.8)}
    
    **Realistic Target:** {int(likely_users * 0.7):,} customers
    """)

st.markdown("---")

# Revenue Projections
st.markdown("## 💰 Revenue Projections")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Conservative Scenario")
    conservative_customers = int(likely_users * 0.5)
    conservative_ticket = avg_ticket * 0.8
    conservative_revenue = conservative_customers * conservative_ticket * 0.02 * 12
    
    st.metric("Customers", f"{conservative_customers:,}")
    st.metric("Avg Ticket", f"₹{conservative_ticket:.1f}L")
    st.metric("Annual Revenue", f"₹{conservative_revenue:.1f}Cr")

with col2:
    st.markdown("### Base Scenario")
    base_customers = int(likely_users * 0.7)
    base_ticket = avg_ticket
    base_revenue = base_customers * base_ticket * 0.02 * 12
    
    st.metric("Customers", f"{base_customers:,}")
    st.metric("Avg Ticket", f"₹{base_ticket:.1f}L")
    st.metric("Annual Revenue", f"₹{base_revenue:.1f}Cr")

with col3:
    st.markdown("### Aggressive Scenario")
    aggressive_customers = int(likely_users * 0.9)
    aggressive_ticket = avg_ticket * 1.2
    aggressive_revenue = aggressive_customers * aggressive_ticket * 0.02 * 12
    
    st.metric("Customers", f"{aggressive_customers:,}")
    st.metric("Avg Ticket", f"₹{aggressive_ticket:.1f}L")
    st.metric("Annual Revenue", f"₹{aggressive_revenue:.1f}Cr")

st.markdown("---")

# Risk Analysis
st.markdown("## 🛡️ Risk Profile Distribution")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Default History Analysis")
    default_dist = df['Default History'].value_counts()
    
    fig = px.pie(
        values=default_dist.values,
        names=default_dist.index,
        color_discrete_sequence=['#2ecc71', '#f39c12', '#e74c3c'],
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Revenue Stability Distribution")
    stability_dist = df['Revenue Stability'].value_counts()
    
    fig = px.bar(
        x=stability_dist.index,
        y=stability_dist.values,
        color=stability_dist.values,
        color_continuous_scale='RdYlGn_r'
    )
    fig.update_layout(
        xaxis_title="Stability Level",
        yaxis_title="Count",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Strategic Recommendations
st.markdown("## 💡 Strategic Recommendations")

col1, col2 = st.columns(2)

with col1:
    st.success("""
    ### ✅ Strengths
    - **60.5%** of MSMEs show strong adoption intent
    - **69%** are comfortable with mobile apps
    - **62%** have never defaulted on loans
    - **68.7%** already use credit (existing demand)
    """)
    
    st.info("""
    ### 🎯 Target Segments
    1. **Retail** (31.4% of market) - High volume
    2. **E-commerce/D2C** (14.7%) - Digital-first
    3. **Manufacturing** (19.4%) - Large tickets
    """)

with col2:
    st.warning("""
    ### ⚠️ Challenges
    - **20.15%** are unlikely to adopt
    - **36.8%** have data privacy concerns
    - **29%** cite lack of trust as barrier
    - **31%** not GST compliant
    """)
    
    st.error("""
    ### 🔴 Risk Factors
    - **28.95%** have delayed payments (occasionally)
    - **8.95%** frequently default
    - **Variable** revenue stability in 60%+ cases
    """)

# Action Items
st.markdown("## 🚀 Recommended Action Items")

action_col1, action_col2, action_col3 = st.columns(3)

with action_col1:
    st.markdown("### Phase 1: Launch (Months 1-3)")
    st.markdown("""
    - Target Retail + E-commerce segments
    - Launch Invoice + Inventory Financing
    - Focus on digital-ready MSMEs
    - Target: 100-200 customers
    - Capital needed: ₹10-15Cr
    """)

with action_col2:
    st.markdown("### Phase 2: Scale (Months 4-9)")
    st.markdown("""
    - Add Manufacturing segment
    - Launch Supply Chain Financing
    - Expand to Tier-2 cities
    - Target: 500-800 customers
    - Capital needed: ₹40-60Cr
    """)

with action_col3:
    st.markdown("### Phase 3: Optimize (Months 10-12)")
    st.markdown("""
    - Full product suite
    - Risk-based pricing
    - Partnership channels
    - Target: 1,200-1,500 customers
    - Capital needed: ₹80-100Cr
    """)

st.markdown("---")
st.info("💡 **Next Steps:** Navigate to Customer Intelligence for persona analysis or Predictive Engine to score new leads!")
