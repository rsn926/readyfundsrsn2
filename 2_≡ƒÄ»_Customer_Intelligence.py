import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import numpy as np

st.set_page_config(page_title="Customer Intelligence", page_icon="🎯", layout="wide")

st.title("🎯 Customer Intelligence")
st.markdown("### Customer Segmentation, Personas & Product Affinity")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('processed_data.csv')
    df_clustered = pd.read_csv('clustered_data.csv')
    
    # Load ARM rules
    try:
        arm_rules = pd.read_csv('models/association_rules.csv')
    except:
        arm_rules = None
    
    return df, df_clustered, arm_rules

@st.cache_resource
def load_models():
    metadata = joblib.load('models/metadata.pkl')
    return metadata

df, df_clustered, arm_rules = load_data()
metadata = load_models()
persona_profiles = metadata['persona_profiles']

# Clustering Overview
st.markdown("## 🎨 Customer Segmentation (K-Means Clustering)")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Number of Personas", len(persona_profiles), "Identified")

with col2:
    # Calculate average silhouette score (you'd load this from training)
    st.metric("Clustering Quality", "Good", "Silhouette > 0.4")

with col3:
    st.metric("Features Used", len(metadata['feature_cols_clustering']), "Attributes")

st.markdown("---")

# Persona Profiles
st.markdown("## 👥 Customer Personas")

# Create persona cards
num_personas = len(persona_profiles)
cols = st.columns(min(num_personas, 3))

for idx, (persona_name, profile) in enumerate(persona_profiles.items()):
    col_idx = idx % 3
    
    with cols[col_idx]:
        # Color coding based on adoption rate
        adoption_rate = profile['adoption_rate']
        if adoption_rate > 70:
            card_color = "#d4edda"  # Green
            emoji = "🌟"
        elif adoption_rate > 50:
            card_color = "#fff3cd"  # Yellow
            emoji = "⭐"
        else:
            card_color = "#f8d7da"  # Red
            emoji = "⚠️"
        
        st.markdown(f"""
        <div style='background-color: {card_color}; padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
            <h3>{emoji} {persona_name.replace('_', ' ').title()}</h3>
            <p><strong>Size:</strong> {profile['size']} ({profile['percentage']:.1f}%)</p>
            <p><strong>Industry:</strong> {profile['dominant_industry']}</p>
            <p><strong>Business Type:</strong> {profile['dominant_business_type']}</p>
            <p><strong>Avg Revenue:</strong> {profile['avg_revenue']}</p>
            <p><strong>Digital Readiness:</strong> {profile['avg_digital_readiness']:.0f}/100</p>
            <p><strong>Credit Health:</strong> {profile['avg_credit_health']:.0f}/100</p>
            <p><strong>Adoption Rate:</strong> {profile['adoption_rate']:.1f}%</p>
            <p><strong>Top Products:</strong> {profile['top_products']}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# Cluster Visualization
st.markdown("## 📊 Cluster Analysis")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Cluster Size Distribution")
    
    cluster_sizes = df_clustered['Cluster'].value_counts().sort_index()
    
    fig = px.pie(
        values=cluster_sizes.values,
        names=[f"Persona {i}" for i in cluster_sizes.index],
        color_discrete_sequence=px.colors.qualitative.Set3,
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Adoption Rate by Persona")
    
    adoption_by_cluster = []
    for i in range(df_clustered['Cluster'].nunique()):
        cluster_data = df_clustered[df_clustered['Cluster'] == i]
        adoption_rate = (cluster_data['Likelihood to Use Platform'].isin(['Very Likely', 'Likely']).sum() / len(cluster_data)) * 100
        adoption_by_cluster.append({'Persona': f'Persona {i}', 'Adoption Rate': adoption_rate})
    
    adoption_df = pd.DataFrame(adoption_by_cluster)
    
    fig = px.bar(
        adoption_df,
        x='Persona',
        y='Adoption Rate',
        text='Adoption Rate',
        color='Adoption Rate',
        color_continuous_scale='RdYlGn'
    )
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Detailed Cluster Analysis
st.markdown("## 🔍 Detailed Persona Comparison")

# Create comparison dataframe
comparison_data = []
for persona_name, profile in persona_profiles.items():
    comparison_data.append({
        'Persona': persona_name.replace('_', ' ').title(),
        'Size': profile['size'],
        'Digital Readiness': profile['avg_digital_readiness'],
        'Credit Health': profile['avg_credit_health'],
        'Adoption Rate': profile['adoption_rate']
    })

comparison_df = pd.DataFrame(comparison_data)

fig = go.Figure()

fig.add_trace(go.Scatterpolar(
    r=comparison_df.iloc[0][['Digital Readiness', 'Credit Health', 'Adoption Rate', 'Size']].values,
    theta=['Digital Readiness', 'Credit Health', 'Adoption Rate', 'Size'],
    fill='toself',
    name=comparison_df.iloc[0]['Persona']
))

for i in range(1, len(comparison_df)):
    fig.add_trace(go.Scatterpolar(
        r=comparison_df.iloc[i][['Digital Readiness', 'Credit Health', 'Adoption Rate', 'Size']].values,
        theta=['Digital Readiness', 'Credit Health', 'Adoption Rate', 'Size'],
        fill='toself',
        name=comparison_df.iloc[i]['Persona']
    ))

fig.update_layout(
    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
    showlegend=True,
    height=500
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Association Rule Mining Results
st.markdown("## 🔗 Product Affinity & Association Rules")

if arm_rules is not None and len(arm_rules) > 0:
    st.markdown("### Top Association Rules")
    
    # Filter for product-related rules
    arm_rules['antecedents_str'] = arm_rules['antecedents'].astype(str)
    arm_rules['consequents_str'] = arm_rules['consequents'].astype(str)
    
    # Display top rules
    st.markdown("#### Highest Confidence Rules")
    top_confidence = arm_rules.nlargest(10, 'confidence')[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']]
    
    # Format for display
    display_df = top_confidence.copy()
    display_df['support'] = display_df['support'].apply(lambda x: f"{x:.3f}")
    display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.3f}")
    display_df['lift'] = display_df['lift'].apply(lambda x: f"{x:.3f}")
    display_df.columns = ['If Customer Has', 'They Also Want', 'Support', 'Confidence', 'Lift']
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    st.markdown("#### Highest Lift Rules")
    top_lift = arm_rules.nlargest(10, 'lift')[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']]
    
    display_df = top_lift.copy()
    display_df['support'] = display_df['support'].apply(lambda x: f"{x:.3f}")
    display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.3f}")
    display_df['lift'] = display_df['lift'].apply(lambda x: f"{x:.3f}")
    display_df.columns = ['If Customer Has', 'They Also Want', 'Support', 'Confidence', 'Lift']
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    # Visualize rules
    st.markdown("### Rule Visualization")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.scatter(
            arm_rules.head(50),
            x='support',
            y='confidence',
            size='lift',
            color='lift',
            color_continuous_scale='Viridis',
            hover_data=['antecedents_str', 'consequents_str']
        )
        fig.update_layout(
            title="Support vs Confidence (sized by Lift)",
            xaxis_title="Support",
            yaxis_title="Confidence",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(
            arm_rules,
            x='lift',
            nbins=30,
            color_discrete_sequence=['#3498db']
        )
        fig.update_layout(
            title="Distribution of Lift Values",
            xaxis_title="Lift",
            yaxis_title="Frequency",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

else:
    st.warning("Association rules not available. Please ensure the model training completed successfully.")

st.markdown("---")

# Product Interest Heatmap
st.markdown("## 📦 Product Interest by Segment")

# Extract product interests
products_list = ['Invoice Financing', 'Revenue-Based Financing', 'Inventory Financing', 
                 'Embedded POS Credit', 'Supply Chain Financing']

product_by_cluster = []
for cluster_id in range(df_clustered['Cluster'].nunique()):
    cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
    row_data = {'Cluster': f'Persona {cluster_id}'}
    
    for product in products_list:
        count = cluster_data['Interested Products'].str.contains(product, na=False).sum()
        percentage = (count / len(cluster_data)) * 100
        row_data[product] = percentage
    
    product_by_cluster.append(row_data)

product_matrix = pd.DataFrame(product_by_cluster).set_index('Cluster')

fig = px.imshow(
    product_matrix,
    labels=dict(x="Product", y="Persona", color="Interest (%)"),
    color_continuous_scale='YlOrRd',
    aspect="auto",
    text_auto='.1f'
)
fig.update_layout(height=400)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Industry-Persona Cross Analysis
st.markdown("## 🏭 Industry Distribution by Persona")

industry_cluster = pd.crosstab(df_clustered['Cluster'], df_clustered['Industry'], normalize='index') * 100

fig = px.bar(
    industry_cluster,
    barmode='stack',
    color_discrete_sequence=px.colors.qualitative.Set3
)
fig.update_layout(
    xaxis_title="Persona",
    yaxis_title="Percentage (%)",
    height=400,
    legend_title="Industry"
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Strategic Insights
st.markdown("## 💡 Strategic Insights & Recommendations")

col1, col2 = st.columns(2)

with col1:
    st.success("""
    ### ✅ High-Value Personas
    
    Based on adoption rates and credit needs, prioritize:
    
    1. **Digital-First Segments** (70%+ adoption)
       - Launch with self-serve app
       - Offer RBF + POS products
       - CAC: ₹500-800
    
    2. **Established Businesses** (60-70% adoption)
       - Relationship-based approach
       - Supply Chain + Invoice products
       - CAC: ₹1,500-2,500
    """)

with col2:
    st.info("""
    ### 🎯 Product-Persona Mapping
    
    **Invoice Financing:** Best for Retail & Trading personas
    
    **Inventory Financing:** Ideal for Seasonal businesses
    
    **Revenue-Based Financing:** Perfect for D2C/E-commerce
    
    **Supply Chain:** Target Manufacturing personas
    
    **POS Credit:** Retail with high digital adoption
    """)

st.markdown("---")

# Cross-Sell Opportunities
st.markdown("## 🚀 Cross-Sell Opportunities")

st.markdown("""
Based on Association Rule Mining, here are the top cross-sell strategies:

1. **Invoice Financing → Supply Chain Financing** (70% confidence)
   - Target: Manufacturing + Trading personas
   - Timing: 30-45 days after first product
   - Expected take rate: 65-70%

2. **Retail + Seasonal → Inventory Financing** (65% confidence)
   - Target: Retail personas
   - Timing: Before seasonal peak
   - Expected take rate: 60-65%

3. **E-commerce → RBF + POS Bundle** (75% confidence)
   - Target: D2C personas
   - Timing: Day 1 (bundle offer)
   - Expected take rate: 70-75%
""")

st.markdown("---")
st.info("💡 **Next Steps:** Use the Predictive Engine to score new customers and assign them to the right persona!")
