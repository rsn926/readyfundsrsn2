import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

st.set_page_config(page_title="Risk Analytics", page_icon="🛡️", layout="wide")

st.title("🛡️ Risk Analytics Dashboard")
st.markdown("### Portfolio Risk Management & Credit Scoring")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('processed_data.csv')
    df_clustered = pd.read_csv('clustered_data.csv')
    return df, df_clustered

df, df_clustered = load_data()

# Calculate risk scores for all customers
df['Risk_Score'] = (
    df['Credit_Health_Score'] * 0.4 +
    df['Digital_Readiness_Score'] * 0.3 +
    df['Business_Maturity_Index'] * 0.3
)

# Risk categorization
df['Risk_Category'] = pd.cut(
    df['Risk_Score'],
    bins=[0, 40, 60, 80, 100],
    labels=['High Risk', 'Medium Risk', 'Low Risk', 'Very Low Risk']
)

# Portfolio Overview
st.markdown("## 📊 Portfolio Risk Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    low_risk = len(df[df['Risk_Category'].isin(['Very Low Risk', 'Low Risk'])])
    st.metric("Low Risk Customers", f"{low_risk:,}", f"{low_risk/len(df)*100:.1f}%")

with col2:
    medium_risk = len(df[df['Risk_Category'] == 'Medium Risk'])
    st.metric("Medium Risk Customers", f"{medium_risk:,}", f"{medium_risk/len(df)*100:.1f}%")

with col3:
    high_risk = len(df[df['Risk_Category'] == 'High Risk'])
    st.metric("High Risk Customers", f"{high_risk:,}", f"{high_risk/len(df)*100:.1f}%")

with col4:
    never_default = len(df[df['Default History'] == 'Never'])
    st.metric("Clean Credit History", f"{never_default/len(df)*100:.0f}%", "Never Defaulted")

st.markdown("---")

# Risk Distribution
st.markdown("## 🎯 Risk Distribution Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Risk Category Distribution")
    
    risk_counts = df['Risk_Category'].value_counts()
    
    fig = px.pie(
        values=risk_counts.values,
        names=risk_counts.index,
        color=risk_counts.index,
        color_discrete_map={
            'Very Low Risk': '#2ecc71',
            'Low Risk': '#27ae60',
            'Medium Risk': '#f39c12',
            'High Risk': '#e74c3c'
        },
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Risk Score Distribution")
    
    fig = px.histogram(
        df,
        x='Risk_Score',
        nbins=30,
        color_discrete_sequence=['#3498db']
    )
    fig.update_layout(
        xaxis_title="Risk Score",
        yaxis_title="Number of Customers",
        height=400
    )
    
    # Add mean line
    mean_score = df['Risk_Score'].mean()
    fig.add_vline(x=mean_score, line_dash="dash", line_color="red", 
                  annotation_text=f"Mean: {mean_score:.1f}")
    
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Default Analysis
st.markdown("## ⚠️ Default History Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Default History Distribution")
    
    default_counts = df['Default History'].value_counts()
    
    fig = px.bar(
        x=default_counts.index,
        y=default_counts.values,
        color=default_counts.index,
        color_discrete_map={
            'Never': '#2ecc71',
            'Occasionally': '#f39c12',
            'Frequently': '#e74c3c'
        },
        text=default_counts.values
    )
    fig.update_traces(texttemplate='%{text}', textposition='outside')
    fig.update_layout(
        xaxis_title="Default History",
        yaxis_title="Count",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Default Rate by Industry")
    
    default_by_industry = pd.crosstab(
        df['Industry'],
        df['Default History'] != 'Never',
        normalize='index'
    ) * 100
    
    if True in default_by_industry.columns:
        default_rates = default_by_industry[True].sort_values(ascending=True)
        
        fig = px.bar(
            x=default_rates.values,
            y=default_rates.index,
            orientation='h',
            text=default_rates.values,
            color=default_rates.values,
            color_continuous_scale='Reds'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            xaxis_title="Default Rate (%)",
            yaxis_title="Industry",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Risk vs Revenue
st.markdown("## 💰 Risk vs Revenue Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Risk Score by Revenue Band")
    
    fig = px.box(
        df,
        x='Monthly Revenue',
        y='Risk_Score',
        color='Monthly Revenue',
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig.update_layout(
        xaxis_title="Monthly Revenue",
        yaxis_title="Risk Score",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Risk Matrix: Revenue vs Years")
    
    # Create risk matrix
    risk_matrix = df.pivot_table(
        values='Risk_Score',
        index='Years in Operation',
        columns='Monthly Revenue',
        aggfunc='mean'
    )
    
    fig = px.imshow(
        risk_matrix,
        labels=dict(x="Monthly Revenue", y="Years in Operation", color="Avg Risk Score"),
        color_continuous_scale='RdYlGn',
        aspect="auto",
        text_auto='.1f'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Credit Health Metrics
st.markdown("## 🏥 Credit Health Indicators")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Revenue Stability")
    
    stability_counts = df['Revenue Stability'].value_counts()
    
    fig = px.bar(
        x=stability_counts.values,
        y=stability_counts.index,
        orientation='h',
        color=stability_counts.values,
        color_continuous_scale='RdYlGn_r'
    )
    fig.update_layout(
        xaxis_title="Count",
        yaxis_title="Stability Level",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### GST Compliance")
    
    gst_risk = pd.crosstab(
        df['GST Filing'],
        df['Risk_Category']
    )
    
    fig = px.bar(
        gst_risk,
        barmode='group',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_layout(
        xaxis_title="GST Filing Status",
        yaxis_title="Count",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

with col3:
    st.markdown("### Digital Transaction Level")
    
    digital_counts = df['Digital Transactions %'].value_counts()
    
    fig = px.funnel(
        y=digital_counts.index,
        x=digital_counts.values,
        color=digital_counts.values,
        color_continuous_scale='Greens'
    )
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Portfolio Concentration Risk
st.markdown("## 🎲 Concentration Risk Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Industry Concentration")
    
    # Calculate credit exposure by industry
    credit_mapping = {
        '<2 lakh': 1, '2–10 lakh': 6, '10–50 lakh': 30,
        '50 lakh–1 crore': 75, '1 crore+': 150
    }
    
    df['Credit_Exposure'] = df['Expected Credit Need (12 months)'].map(credit_mapping)
    
    industry_exposure = df.groupby('Industry')['Credit_Exposure'].sum().sort_values(ascending=False)
    industry_exposure_pct = (industry_exposure / industry_exposure.sum()) * 100
    
    fig = px.bar(
        x=industry_exposure_pct.values,
        y=industry_exposure_pct.index,
        orientation='h',
        text=industry_exposure_pct.values,
        color=industry_exposure_pct.values,
        color_continuous_scale='Reds'
    )
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(
        xaxis_title="Exposure (%)",
        yaxis_title="Industry",
        height=400,
        showlegend=False
    )
    
    # Add concentration warning
    max_concentration = industry_exposure_pct.max()
    if max_concentration > 30:
        fig.add_vline(x=30, line_dash="dash", line_color="red",
                     annotation_text="Risk Threshold (30%)")
    
    st.plotly_chart(fig, use_container_width=True)
    
    if max_concentration > 30:
        st.warning(f"⚠️ High concentration risk: {industry_exposure_pct.idxmax()} accounts for {max_concentration:.1f}% of portfolio")

with col2:
    st.markdown("### Risk Category Exposure")
    
    risk_exposure = df.groupby('Risk_Category')['Credit_Exposure'].sum().sort_values(ascending=False)
    risk_exposure_pct = (risk_exposure / risk_exposure.sum()) * 100
    
    fig = px.pie(
        values=risk_exposure_pct.values,
        names=risk_exposure_pct.index,
        color=risk_exposure_pct.index,
        color_discrete_map={
            'Very Low Risk': '#2ecc71',
            'Low Risk': '#27ae60',
            'Medium Risk': '#f39c12',
            'High Risk': '#e74c3c'
        },
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    high_risk_exposure = risk_exposure_pct.get('High Risk', 0)
    if high_risk_exposure > 15:
        st.error(f"⚠️ High risk exposure: {high_risk_exposure:.1f}% of portfolio")
    else:
        st.success(f"✅ Healthy risk distribution: Only {high_risk_exposure:.1f}% in high risk")

st.markdown("---")

# Risk-Based Pricing Recommendations
st.markdown("## 💵 Risk-Based Pricing Matrix")

# Create pricing matrix
def get_pricing_rate(risk_score):
    if risk_score >= 75:
        return 1.65  # Premium pricing (midpoint of 1.5-1.8)
    elif risk_score >= 60:
        return 2.0   # Standard pricing (midpoint of 1.8-2.2)
    else:
        return 2.75  # Risk premium (midpoint of 2.5-3.0)

df['Suggested_Rate'] = df['Risk_Score'].apply(get_pricing_rate)
df['Expected_Revenue'] = df['Credit_Exposure'] * (df['Suggested_Rate'] / 100) * 12

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Average Pricing by Risk Category")
    
    avg_pricing = df.groupby('Risk_Category')['Suggested_Rate'].mean().sort_values(ascending=False)
    
    fig = px.bar(
        x=avg_pricing.index,
        y=avg_pricing.values,
        text=avg_pricing.values,
        color=avg_pricing.values,
        color_continuous_scale='RdYlGn_r'
    )
    fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    fig.update_layout(
        xaxis_title="Risk Category",
        yaxis_title="Monthly Rate (%)",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Expected Revenue by Risk Segment")
    
    revenue_by_risk = df.groupby('Risk_Category')['Expected_Revenue'].sum().sort_values(ascending=False)
    
    fig = px.bar(
        x=revenue_by_risk.index,
        y=revenue_by_risk.values,
        text=revenue_by_risk.values,
        color=revenue_by_risk.values,
        color_continuous_scale='Blues'
    )
    fig.update_traces(texttemplate='₹%{text:.0f}L', textposition='outside')
    fig.update_layout(
        xaxis_title="Risk Category",
        yaxis_title="Expected Annual Revenue (₹L)",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Early Warning System
st.markdown("## 🚨 Early Warning Indicators")

# Identify high-risk customers
high_risk_customers = df[
    (df['Risk_Score'] < 50) |
    (df['Default History'] == 'Frequently') |
    (df['Revenue Stability'] == 'Highly unpredictable')
].copy()

st.markdown(f"### 🔴 {len(high_risk_customers)} Customers Require Monitoring")

if len(high_risk_customers) > 0:
    # Group by warning signals
    warning_signals = {
        'Low Risk Score (<50)': len(df[df['Risk_Score'] < 50]),
        'Frequent Defaults': len(df[df['Default History'] == 'Frequently']),
        'Unstable Revenue': len(df[df['Revenue Stability'] == 'Highly unpredictable']),
        'No GST Compliance': len(df[df['GST Filing'] == 'No']),
        'Low Digital Adoption': len(df[df['Digital Transactions %'] == '<20%'])
    }
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = px.bar(
            x=list(warning_signals.values()),
            y=list(warning_signals.keys()),
            orientation='h',
            text=list(warning_signals.values()),
            color=list(warning_signals.values()),
            color_continuous_scale='Reds'
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(
            xaxis_title="Number of Customers",
            yaxis_title="Warning Signal",
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Recommended Actions")
        st.error("""
        **Immediate Actions:**
        - Review credit limits
        - Increase monitoring frequency
        - Require additional documentation
        - Consider guarantors/collateral
        - Restrict new credit
        """)
        
        st.info("""
        **Preventive Measures:**
        - Monthly revenue tracking
        - Payment behavior monitoring
        - Business health check-ins
        - Early restructuring offers
        """)

st.markdown("---")

# Risk Mitigation Recommendations
st.markdown("## 💡 Risk Mitigation Strategies")

col1, col2, col3 = st.columns(3)

with col1:
    st.success("""
    ### ✅ Portfolio Diversification
    
    **Current State:**
    - Industry concentration: {:.1f}%
    - Risk category balance: OK
    
    **Recommendations:**
    - Cap single industry at 25%
    - Maintain 60%+ in low risk
    - Limit high risk to 10%
    - Geographic expansion
    """.format(industry_exposure_pct.max()))

with col2:
    st.info("""
    ### 🎯 Risk-Based Limits
    
    **Credit Limits by Risk:**
    - Very Low Risk: Up to ₹50L
    - Low Risk: Up to ₹20L
    - Medium Risk: Up to ₹10L
    - High Risk: ₹2-5L with collateral
    
    **Monitoring:**
    - Low Risk: Quarterly
    - Medium Risk: Monthly
    - High Risk: Weekly
    """)

with col3:
    st.warning("""
    ### ⚠️ Risk Triggers
    
    **Auto-Flag Conditions:**
    - Revenue drop >30%
    - Payment delay >15 days
    - Industry distress signals
    - Multiple borrowing sources
    - GST non-compliance
    
    **Actions:**
    - Immediate review
    - Restrict new credit
    - Offer restructuring
    """)

st.markdown("---")

# Portfolio Health Score
st.markdown("## 📊 Overall Portfolio Health")

# Calculate portfolio health metrics
portfolio_health_score = (
    (low_risk / len(df)) * 40 +  # 40% weight on low risk
    (never_default / len(df)) * 30 +  # 30% weight on clean history
    (len(df[df['GST Filing'] == 'Yes']) / len(df)) * 15 +  # 15% weight on compliance
    (len(df[df['Digital Transactions %'].isin(['50–80%', '80%+'])]) / len(df)) * 15  # 15% weight on digital
) * 100

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    # Create gauge chart
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=portfolio_health_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Portfolio Health Score"},
        delta={'reference': 70},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "#e74c3c"},
                {'range': [50, 70], 'color': "#f39c12"},
                {'range': [70, 100], 'color': "#2ecc71"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

if portfolio_health_score >= 70:
    st.success(f"✅ Excellent portfolio health! Score: {portfolio_health_score:.1f}/100")
elif portfolio_health_score >= 50:
    st.warning(f"⚠️ Good portfolio health, room for improvement. Score: {portfolio_health_score:.1f}/100")
else:
    st.error(f"🔴 Portfolio requires attention. Score: {portfolio_health_score:.1f}/100")

st.markdown("---")
st.info("💡 **Remember:** Continuous monitoring and proactive risk management are key to sustainable growth!")
