import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Predictive Engine", page_icon="🔮", layout="wide")

st.title("🔮 Predictive Engine")
st.markdown("### Score New Customers & Predict Business Outcomes")

# Load models
@st.cache_resource
def load_all_models():
    classification_model = joblib.load('models/classification_model.pkl')
    regression_model = joblib.load('models/regression_model.pkl')
    clustering_model = joblib.load('models/clustering_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    metadata = joblib.load('models/metadata.pkl')
    
    return classification_model, regression_model, clustering_model, scaler, metadata

classification_model, regression_model, clustering_model, scaler, metadata = load_all_models()

def engineer_features_for_prediction(input_data):
    """Apply same feature engineering as training"""
    df = input_data.copy()
    
    # Digital Readiness Score
    df['Digital_Readiness_Score'] = (
        (df['Comfort with App'].map({'Yes': 50, 'No': 0})) +
        (df['Willing to Share Data'].map({'Yes': 30, 'No': 0})) +
        (df['Digital Transactions %'].map({
            '<20%': 5, '20–50%': 10, '50–80%': 15, '80%+': 20
        }))
    )
    
    # Credit Health Score
    default_weights = {'Never': 40, 'Occasionally': 20, 'Frequently': 0}
    stability_weights = {
        'Highly stable (±10%)': 30, 
        'Moderate variation (±30%)': 20, 
        'Seasonal': 15, 
        'Highly unpredictable': 5
    }
    gst_weights = {'Yes': 30, 'No': 0}
    
    df['Credit_Health_Score'] = (
        df['Default History'].map(default_weights) +
        df['Revenue Stability'].map(stability_weights) +
        df['GST Filing'].map(gst_weights)
    )
    
    # Business Maturity Index
    years_weights = {'<1 year': 10, '1–3 years': 25, '3–5 years': 40, '5–10 years': 60, '10+ years': 80}
    revenue_weights = {
        '<50,000': 5, '50,000–2,00,000': 15, '2–10 lakh': 30, 
        '10–50 lakh': 50, '50 lakh+': 70
    }
    
    df['Business_Maturity_Index'] = (
        df['Years in Operation'].map(years_weights) * 0.6 +
        df['Monthly Revenue'].map(revenue_weights) * 0.4
    )
    
    # Binary encodings
    df['Uses_Credit_Binary'] = df['Uses Credit Currently'].map({'Yes': 1, 'No': 0})
    df['GST_Filed_Binary'] = df['GST Filing'].map({'Yes': 1, 'No': 0})
    df['App_Comfort_Binary'] = df['Comfort with App'].map({'Yes': 1, 'No': 0})
    df['Data_Share_Binary'] = df['Willing to Share Data'].map({'Yes': 1, 'No': 0})
    df['Has_Inventory_Binary'] = df['Maintains Inventory'].map({'Yes': 1, 'No': 0})
    
    # Ordinal encodings
    df['Years_Ordinal'] = df['Years in Operation'].map({
        '<1 year': 1, '1–3 years': 2, '3–5 years': 3, '5–10 years': 4, '10+ years': 5
    })
    
    df['Revenue_Ordinal'] = df['Monthly Revenue'].map({
        '<50,000': 1, '50,000–2,00,000': 2, '2–10 lakh': 3, '10–50 lakh': 4, '50 lakh+': 5
    })
    
    df['Loan_Size_Ordinal'] = df['Typical Loan Size'].map({
        '<1 lakh': 1, '1–5 lakh': 2, '5–20 lakh': 3, '20–50 lakh': 4, '50 lakh+': 5
    })
    
    return df

def prepare_features_for_models(df, model_type='classification'):
    """Prepare features for specific model"""
    if model_type == 'classification':
        feature_cols = [
            'Digital_Readiness_Score', 'Credit_Health_Score', 'Business_Maturity_Index',
            'Uses_Credit_Binary', 'GST_Filed_Binary', 'App_Comfort_Binary', 
            'Data_Share_Binary', 'Has_Inventory_Binary',
            'Years_Ordinal', 'Revenue_Ordinal', 'Loan_Size_Ordinal'
        ]
        categorical_cols = ['Business Type', 'Industry', 'Revenue Stability']
    
    elif model_type == 'regression':
        feature_cols = [
            'Digital_Readiness_Score', 'Credit_Health_Score', 'Business_Maturity_Index',
            'Uses_Credit_Binary', 'GST_Filed_Binary', 
            'Years_Ordinal', 'Revenue_Ordinal', 'Loan_Size_Ordinal'
        ]
        categorical_cols = ['Business Type', 'Industry']
    
    else:  # clustering
        feature_cols = [
            'Digital_Readiness_Score', 'Credit_Health_Score', 'Business_Maturity_Index',
            'Years_Ordinal', 'Revenue_Ordinal', 'Loan_Size_Ordinal',
            'Uses_Credit_Binary', 'GST_Filed_Binary'
        ]
        categorical_cols = []
    
    # Get numeric features
    X_numeric = df[feature_cols]
    
    # Get categorical features if needed
    if categorical_cols:
        X_categorical = pd.get_dummies(df[categorical_cols], prefix=categorical_cols, drop_first=True)
        X = pd.concat([X_numeric, X_categorical], axis=1)
    else:
        X = X_numeric
    
    # Align with training features
    if model_type == 'classification':
        expected_features = metadata['feature_cols_classification']
    elif model_type == 'regression':
        expected_features = metadata['feature_cols_regression']
    else:
        expected_features = metadata['feature_cols_clustering']
    
    # Add missing columns
    for col in expected_features:
        if col not in X.columns:
            X[col] = 0
    
    # Keep only expected columns in the right order
    X = X[expected_features]
    
    return X

# Tabs for different functionalities
tab1, tab2, tab3 = st.tabs(["📝 Single Customer Prediction", "📊 Bulk Upload & Scoring", "📈 Model Performance"])

with tab1:
    st.markdown("## Score a New Customer")
    st.markdown("Enter customer details to get adoption probability, credit need prediction, and persona assignment")
    
    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### Business Profile")
            business_type = st.selectbox("Business Type", 
                ['Sole Proprietorship', 'Partnership', 'Private Limited', 'LLP', 'Others'])
            industry = st.selectbox("Industry",
                ['Retail', 'Manufacturing', 'Wholesale/Trading', 'Services', 'E-commerce/D2C'])
            years_operation = st.selectbox("Years in Operation",
                ['<1 year', '1–3 years', '3–5 years', '5–10 years', '10+ years'])
            monthly_revenue = st.selectbox("Monthly Revenue",
                ['<50,000', '50,000–2,00,000', '2–10 lakh', '10–50 lakh', '50 lakh+'])
        
        with col2:
            st.markdown("### Financial Profile")
            revenue_stability = st.selectbox("Revenue Stability",
                ['Highly stable (±10%)', 'Moderate variation (±30%)', 'Seasonal', 'Highly unpredictable'])
            digital_transactions = st.selectbox("Digital Transactions %",
                ['<20%', '20–50%', '50–80%', '80%+'])
            gst_filing = st.radio("GST Filing", ['Yes', 'No'])
            uses_credit = st.radio("Uses Credit Currently", ['Yes', 'No'])
            default_history = st.selectbox("Default History",
                ['Never', 'Occasionally', 'Frequently'])
        
        with col3:
            st.markdown("### Technology & Preferences")
            loan_size = st.selectbox("Typical Loan Size",
                ['<1 lakh', '1–5 lakh', '5–20 lakh', '20–50 lakh', '50 lakh+'])
            app_comfort = st.radio("Comfortable with App", ['Yes', 'No'])
            data_sharing = st.radio("Willing to Share Data", ['Yes', 'No'])
            maintains_inventory = st.radio("Maintains Inventory", ['Yes', 'No'])
        
        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)
    
    if submitted:
        # Create input dataframe
        input_data = pd.DataFrame([{
            'Business Type': business_type,
            'Industry': industry,
            'Years in Operation': years_operation,
            'Monthly Revenue': monthly_revenue,
            'Revenue Stability': revenue_stability,
            'Digital Transactions %': digital_transactions,
            'GST Filing': gst_filing,
            'Uses Credit Currently': uses_credit,
            'Default History': default_history,
            'Typical Loan Size': loan_size,
            'Comfort with App': app_comfort,
            'Willing to Share Data': data_sharing,
            'Maintains Inventory': maintains_inventory
        }])
        
        # Engineer features
        input_engineered = engineer_features_for_prediction(input_data)
        
        # CLASSIFICATION PREDICTION
        X_class = prepare_features_for_models(input_engineered, 'classification')
        adoption_prob = classification_model.predict_proba(X_class)[0][1]
        adoption_class = classification_model.predict(X_class)[0]
        
        # REGRESSION PREDICTION
        X_reg = prepare_features_for_models(input_engineered, 'regression')
        credit_need_numeric = regression_model.predict(X_reg)[0]
        
        # Convert to category
        if credit_need_numeric < 2:
            credit_need_category = '<2 lakh'
        elif credit_need_numeric < 10:
            credit_need_category = '2-10 lakh'
        elif credit_need_numeric < 50:
            credit_need_category = '10-50 lakh'
        elif credit_need_numeric < 100:
            credit_need_category = '50 lakh-1 crore'
        else:
            credit_need_category = '1 crore+'
        
        # CLUSTERING PREDICTION
        X_cluster = prepare_features_for_models(input_engineered, 'clustering')
        X_cluster_scaled = scaler.transform(X_cluster)
        persona_id = clustering_model.predict(X_cluster_scaled)[0]
        
        # Get persona profile
        persona_profile = metadata['persona_profiles'][f'Persona_{persona_id}']
        
        # Calculate risk score (composite)
        risk_score = (
            adoption_prob * 0.4 +
            (input_engineered['Credit_Health_Score'].values[0] / 100) * 0.3 +
            (input_engineered['Digital_Readiness_Score'].values[0] / 100) * 0.2 +
            (input_engineered['Business_Maturity_Index'].values[0] / 100) * 0.1
        ) * 100
        
        # Pricing recommendation
        if risk_score >= 75:
            pricing = "1.5-1.8% monthly"
            pricing_category = "Premium"
        elif risk_score >= 60:
            pricing = "1.8-2.2% monthly"
            pricing_category = "Standard"
        else:
            pricing = "2.5-3.0% monthly"
            pricing_category = "Risk Premium"
        
        # Display Results
        st.markdown("---")
        st.markdown("## 🎯 Prediction Results")
        
        # Top metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            color = "🟢" if adoption_prob > 0.7 else "🟡" if adoption_prob > 0.5 else "🔴"
            st.metric("Adoption Probability", f"{adoption_prob:.1%}", delta=color)
        
        with col2:
            st.metric("Predicted Credit Need", f"₹{credit_need_numeric:.1f}L", delta=credit_need_category)
        
        with col3:
            st.metric("Customer Persona", f"Persona {persona_id}", delta=persona_profile['dominant_industry'])
        
        with col4:
            st.metric("Risk Score", f"{risk_score:.0f}/100", delta=pricing_category)
        
        # Detailed breakdown
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Detailed Analysis")
            
            if adoption_prob > 0.7:
                st.success(f"""
                **🟢 HIGH PROBABILITY CUSTOMER**
                - Adoption Score: {adoption_prob:.1%}
                - Action: Priority Sales Call
                - Expected Conversion: 70-85%
                - Timeline: 10-15 days
                """)
            elif adoption_prob > 0.5:
                st.warning(f"""
                **🟡 MEDIUM PROBABILITY CUSTOMER**
                - Adoption Score: {adoption_prob:.1%}
                - Action: Nurture with Demo
                - Expected Conversion: 40-60%
                - Timeline: 20-30 days
                """)
            else:
                st.error(f"""
                **🔴 LOW PROBABILITY CUSTOMER**
                - Adoption Score: {adoption_prob:.1%}
                - Action: Educational Content
                - Expected Conversion: 15-30%
                - Timeline: 45-60 days
                """)
            
            st.markdown("---")
            
            st.info(f"""
            **💰 Financial Profile**
            - Credit Need: ₹{credit_need_numeric:.1f}L ({credit_need_category})
            - Suggested Products: {persona_profile['top_products']}
            - Pricing: {pricing}
            - Expected LTV: ₹{credit_need_numeric * 0.02 * 12:.1f}L
            """)
        
        with col2:
            st.markdown("### 🎯 Persona Profile")
            
            st.markdown(f"""
            **Persona {persona_id} Characteristics:**
            - **Industry:** {persona_profile['dominant_industry']}
            - **Business Type:** {persona_profile['dominant_business_type']}
            - **Avg Revenue:** {persona_profile['avg_revenue']}
            - **Segment Size:** {persona_profile['size']} customers ({persona_profile['percentage']:.1f}%)
            - **Adoption Rate:** {persona_profile['adoption_rate']:.1f}%
            """)
            
            st.markdown("---")
            
            st.markdown("### 📈 Composite Scores")
            
            scores_df = pd.DataFrame({
                'Metric': ['Digital Readiness', 'Credit Health', 'Business Maturity', 'Risk Score'],
                'Score': [
                    input_engineered['Digital_Readiness_Score'].values[0],
                    input_engineered['Credit_Health_Score'].values[0],
                    input_engineered['Business_Maturity_Index'].values[0],
                    risk_score
                ]
            })
            
            fig = px.bar(
                scores_df,
                x='Metric',
                y='Score',
                text='Score',
                color='Score',
                color_continuous_scale='RdYlGn'
            )
            fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')
            fig.update_layout(height=300, showlegend=False, yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True)
        
        # Recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommended Actions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🎯 Sales Strategy**")
            if adoption_prob > 0.7:
                st.markdown("- Immediate outreach\n- Fast-track approval\n- Premium service")
            elif adoption_prob > 0.5:
                st.markdown("- Schedule demo\n- Send case studies\n- Follow-up in 1 week")
            else:
                st.markdown("- Educational content\n- Nurture campaign\n- Revisit in 30 days")
        
        with col2:
            st.markdown("**📦 Product Recommendation**")
            st.markdown(f"- Primary: {persona_profile['top_products']}")
            st.markdown(f"- Pricing: {pricing}")
            st.markdown(f"- Initial Limit: ₹{credit_need_numeric * 0.7:.1f}L")
        
        with col3:
            st.markdown("**📱 Channel Strategy**")
            if input_engineered['Digital_Readiness_Score'].values[0] > 60:
                st.markdown("- Self-serve app\n- WhatsApp Business\n- Email automation")
            else:
                st.markdown("- Relationship manager\n- Phone calls\n- In-person meeting")

with tab2:
    st.markdown("## 📊 Bulk Customer Scoring")
    st.markdown("Upload a CSV file with multiple customers to get predictions for all")
    
    # Sample template
    st.markdown("### 📥 Download Sample Template")
    
    sample_data = pd.DataFrame([{
        'Business Type': 'Sole Proprietorship',
        'Industry': 'Retail',
        'Years in Operation': '1–3 years',
        'Monthly Revenue': '50,000–2,00,000',
        'Revenue Stability': 'Moderate variation (±30%)',
        'Digital Transactions %': '20–50%',
        'GST Filing': 'Yes',
        'Uses Credit Currently': 'Yes',
        'Default History': 'Never',
        'Typical Loan Size': '1–5 lakh',
        'Comfort with App': 'Yes',
        'Willing to Share Data': 'Yes',
        'Maintains Inventory': 'Yes'
    }])
    
    csv = sample_data.to_csv(index=False)
    st.download_button(
        label="📥 Download CSV Template",
        data=csv,
        file_name="customer_template.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    
    # File upload
    uploaded_file = st.file_uploader("Upload Customer Data (CSV)", type=['csv'])
    
    if uploaded_file is not None:
        # Read the file
        bulk_df = pd.read_csv(uploaded_file)
        
        st.success(f"✅ Loaded {len(bulk_df)} customers")
        
        # Show preview
        with st.expander("📋 Preview Data"):
            st.dataframe(bulk_df.head(), use_container_width=True)
        
        if st.button("🔮 Score All Customers", use_container_width=True):
            with st.spinner("Processing predictions..."):
                # Engineer features
                bulk_engineered = engineer_features_for_prediction(bulk_df)
                
                # Classification
                X_class = prepare_features_for_models(bulk_engineered, 'classification')
                adoption_probs = classification_model.predict_proba(X_class)[:, 1]
                
                # Regression
                X_reg = prepare_features_for_models(bulk_engineered, 'regression')
                credit_needs = regression_model.predict(X_reg)
                
                # Clustering
                X_cluster = prepare_features_for_models(bulk_engineered, 'clustering')
                X_cluster_scaled = scaler.transform(X_cluster)
                personas = clustering_model.predict(X_cluster_scaled)
                
                # Create results dataframe
                results_df = bulk_df.copy()
                results_df['Adoption_Probability'] = adoption_probs
                results_df['Predicted_Credit_Need_L'] = credit_needs
                results_df['Persona'] = personas
                results_df['Risk_Score'] = (
                    adoption_probs * 0.4 +
                    (bulk_engineered['Credit_Health_Score'].values / 100) * 0.3 +
                    (bulk_engineered['Digital_Readiness_Score'].values / 100) * 0.2 +
                    (bulk_engineered['Business_Maturity_Index'].values / 100) * 0.1
                ) * 100
                
                # Priority classification
                results_df['Priority'] = pd.cut(
                    results_df['Adoption_Probability'],
                    bins=[0, 0.5, 0.7, 1.0],
                    labels=['Low', 'Medium', 'High']
                )
                
                # Display summary
                st.markdown("### 📊 Scoring Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    high_priority = len(results_df[results_df['Priority'] == 'High'])
                    st.metric("High Priority", high_priority, f"{high_priority/len(results_df)*100:.1f}%")
                
                with col2:
                    medium_priority = len(results_df[results_df['Priority'] == 'Medium'])
                    st.metric("Medium Priority", medium_priority, f"{medium_priority/len(results_df)*100:.1f}%")
                
                with col3:
                    avg_credit = results_df['Predicted_Credit_Need_L'].mean()
                    st.metric("Avg Credit Need", f"₹{avg_credit:.1f}L")
                
                with col4:
                    total_pipeline = results_df['Predicted_Credit_Need_L'].sum()
                    st.metric("Total Pipeline", f"₹{total_pipeline:.0f}L")
                
                # Priority distribution
                st.markdown("### 🎯 Priority Distribution")
                
                priority_counts = results_df['Priority'].value_counts()
                
                fig = px.pie(
                    values=priority_counts.values,
                    names=priority_counts.index,
                    color=priority_counts.index,
                    color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'},
                    hole=0.4
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
                
                # Show results table
                st.markdown("### 📋 Detailed Results")
                
                display_cols = ['Business Type', 'Industry', 'Monthly Revenue', 
                               'Adoption_Probability', 'Predicted_Credit_Need_L', 
                               'Persona', 'Risk_Score', 'Priority']
                
                st.dataframe(
                    results_df[display_cols].sort_values('Adoption_Probability', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
                
                # Download results
                results_csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Scored Results",
                    data=results_csv,
                    file_name="scored_customers.csv",
                    mime="text/csv",
                    use_container_width=True
                )

with tab3:
    st.markdown("## 📈 Model Performance Metrics")
    
    # Load results
    classification_results = joblib.load('models/classification_results.pkl')
    regression_results = joblib.load('models/regression_results.pkl')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Classification Model")
        
        xgb_class = classification_results['XGBoost']
        
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Score': [
                xgb_class['accuracy'],
                xgb_class['precision'],
                xgb_class['recall'],
                xgb_class['f1'],
                xgb_class['roc_auc']
            ]
        })
        
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        # Confusion Matrix
        st.markdown("#### Confusion Matrix")
        cm = xgb_class['confusion_matrix']
        
        fig = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Not Likely', 'Likely'],
            y=['Not Likely', 'Likely'],
            text_auto=True,
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Regression Model")
        
        xgb_reg = regression_results['XGBoost']
        
        metrics_df = pd.DataFrame({
            'Metric': ['R² Score', 'RMSE', 'MAE', 'MAPE (%)'],
            'Score': [
                xgb_reg['r2'],
                xgb_reg['rmse'],
                xgb_reg['mae'],
                xgb_reg['mape']
            ]
        })
        
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        # Actual vs Predicted
        st.markdown("#### Actual vs Predicted")
        
        fig = px.scatter(
            x=xgb_reg['y_test'],
            y=xgb_reg['y_pred'],
            labels={'x': 'Actual Credit Need (L)', 'y': 'Predicted Credit Need (L)'},
            opacity=0.6
        )
        fig.add_trace(go.Scatter(
            x=[xgb_reg['y_test'].min(), xgb_reg['y_test'].max()],
            y=[xgb_reg['y_test'].min(), xgb_reg['y_test'].max()],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.info("💡 **Tip:** Use single prediction for quick customer assessment, bulk upload for lead scoring campaigns!")
