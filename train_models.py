import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    r2_score, mean_squared_error, mean_absolute_error, silhouette_score
)
from xgboost import XGBClassifier, XGBRegressor
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import os

def load_and_explore_data(file_path):
    """Load dataset and perform initial exploration"""
    df = pd.read_excel(file_path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    return df

def engineer_features(df):
    """Comprehensive feature engineering"""
    df_processed = df.copy()
    
    # Create composite scores
    df_processed['Digital_Readiness_Score'] = (
        (df_processed['Comfort with App'].map({'Yes': 50, 'No': 0})) +
        (df_processed['Willing to Share Data'].map({'Yes': 30, 'No': 0})) +
        (df_processed['Digital Transactions %'].map({
            '<20%': 5, '20–50%': 10, '50–80%': 15, '80%+': 20
        }))
    )
    
    # Credit health score
    default_weights = {'Never': 40, 'Occasionally': 20, 'Frequently': 0}
    stability_weights = {
        'Highly stable (±10%)': 30, 
        'Moderate variation (±30%)': 20, 
        'Seasonal': 15, 
        'Highly unpredictable': 5
    }
    gst_weights = {'Yes': 30, 'No': 0}
    
    df_processed['Credit_Health_Score'] = (
        df_processed['Default History'].map(default_weights) +
        df_processed['Revenue Stability'].map(stability_weights) +
        df_processed['GST Filing'].map(gst_weights)
    )
    
    # Business maturity index
    years_weights = {'<1 year': 10, '1–3 years': 25, '3–5 years': 40, '5–10 years': 60, '10+ years': 80}
    revenue_weights = {
        '<50,000': 5, '50,000–2,00,000': 15, '2–10 lakh': 30, 
        '10–50 lakh': 50, '50 lakh+': 70
    }
    
    df_processed['Business_Maturity_Index'] = (
        df_processed['Years in Operation'].map(years_weights) * 0.6 +
        df_processed['Monthly Revenue'].map(revenue_weights) * 0.4
    )
    
    # Binary encodings
    df_processed['Uses_Credit_Binary'] = df_processed['Uses Credit Currently'].map({'Yes': 1, 'No': 0})
    df_processed['GST_Filed_Binary'] = df_processed['GST Filing'].map({'Yes': 1, 'No': 0})
    df_processed['App_Comfort_Binary'] = df_processed['Comfort with App'].map({'Yes': 1, 'No': 0})
    df_processed['Data_Share_Binary'] = df_processed['Willing to Share Data'].map({'Yes': 1, 'No': 0})
    df_processed['Has_Inventory_Binary'] = df_processed['Maintains Inventory'].map({'Yes': 1, 'No': 0})
    
    # Ordinal encodings
    df_processed['Years_Ordinal'] = df_processed['Years in Operation'].map({
        '<1 year': 1, '1–3 years': 2, '3–5 years': 3, '5–10 years': 4, '10+ years': 5
    })
    
    df_processed['Revenue_Ordinal'] = df_processed['Monthly Revenue'].map({
        '<50,000': 1, '50,000–2,00,000': 2, '2–10 lakh': 3, '10–50 lakh': 4, '50 lakh+': 5
    })
    
    df_processed['Loan_Size_Ordinal'] = df_processed['Typical Loan Size'].map({
        '<1 lakh': 1, '1–5 lakh': 2, '5–20 lakh': 3, '20–50 lakh': 4, '50 lakh+': 5
    })
    
    # Risk categorization
    df_processed['Risk_Category'] = df_processed['Default History'].map({
        'Never': 'Low Risk',
        'Occasionally': 'Medium Risk',
        'Frequently': 'High Risk'
    })
    
    return df_processed

def prepare_classification_data(df):
    """Prepare data for classification model"""
    df_prep = df.copy()
    
    # Create binary target: Very Likely/Likely = 1, Others = 0
    df_prep['Target_Binary'] = df_prep['Likelihood to Use Platform'].apply(
        lambda x: 1 if x in ['Very Likely', 'Likely'] else 0
    )
    
    # Select features for classification
    feature_cols = [
        'Digital_Readiness_Score', 'Credit_Health_Score', 'Business_Maturity_Index',
        'Uses_Credit_Binary', 'GST_Filed_Binary', 'App_Comfort_Binary', 
        'Data_Share_Binary', 'Has_Inventory_Binary',
        'Years_Ordinal', 'Revenue_Ordinal', 'Loan_Size_Ordinal'
    ]
    
    # Add one-hot encoded features
    categorical_cols = ['Business Type', 'Industry', 'Revenue Stability']
    df_encoded = pd.get_dummies(df_prep[categorical_cols], prefix=categorical_cols, drop_first=True)
    
    X = pd.concat([df_prep[feature_cols], df_encoded], axis=1)
    y = df_prep['Target_Binary']
    
    return X, y, X.columns.tolist()

def train_classification_models(X, y):
    """Train multiple classification models and return best one"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=42, max_depth=6, learning_rate=0.1)
    }
    
    results = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"\n{name} Results:")
        print(f"Accuracy: {results[name]['accuracy']:.4f}")
        print(f"Precision: {results[name]['precision']:.4f}")
        print(f"Recall: {results[name]['recall']:.4f}")
        print(f"F1-Score: {results[name]['f1']:.4f}")
        print(f"ROC-AUC: {results[name]['roc_auc']:.4f}")
    
    # Select best model (XGBoost typically)
    best_model_name = 'XGBoost'
    best_model = results[best_model_name]['model']
    
    # Feature importance
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
    else:
        feature_importance = None
    
    return best_model, results, feature_importance, X_train, X_test, y_train, y_test

def prepare_regression_data(df):
    """Prepare data for regression model"""
    df_prep = df.copy()
    
    # Convert credit need to numeric (midpoints)
    credit_mapping = {
        '<2 lakh': 1.0,
        '2–10 lakh': 6.0,
        '10–50 lakh': 30.0,
        '50 lakh–1 crore': 75.0,
        '1 crore+': 150.0
    }
    
    df_prep['Credit_Need_Numeric'] = df_prep['Expected Credit Need (12 months)'].map(credit_mapping)
    
    # Select features
    feature_cols = [
        'Digital_Readiness_Score', 'Credit_Health_Score', 'Business_Maturity_Index',
        'Uses_Credit_Binary', 'GST_Filed_Binary', 
        'Years_Ordinal', 'Revenue_Ordinal', 'Loan_Size_Ordinal'
    ]
    
    categorical_cols = ['Business Type', 'Industry']
    df_encoded = pd.get_dummies(df_prep[categorical_cols], prefix=categorical_cols, drop_first=True)
    
    X = pd.concat([df_prep[feature_cols], df_encoded], axis=1)
    y = df_prep['Credit_Need_Numeric']
    
    return X, y, X.columns.tolist()

def train_regression_models(X, y):
    """Train multiple regression models"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
        'XGBoost': XGBRegressor(n_estimators=100, random_state=42, max_depth=6, learning_rate=0.1)
    }
    
    results = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        results[name] = {
            'model': model,
            'r2': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
            'y_test': y_test,
            'y_pred': y_pred
        }
        
        print(f"\n{name} Results:")
        print(f"R²: {results[name]['r2']:.4f}")
        print(f"RMSE: {results[name]['rmse']:.4f}")
        print(f"MAE: {results[name]['mae']:.4f}")
        print(f"MAPE: {results[name]['mape']:.2f}%")
    
    best_model_name = 'XGBoost'
    best_model = results[best_model_name]['model']
    
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
    else:
        feature_importance = None
    
    return best_model, results, feature_importance, X_train, X_test, y_train, y_test

def prepare_clustering_data(df):
    """Prepare data for clustering"""
    feature_cols = [
        'Digital_Readiness_Score', 'Credit_Health_Score', 'Business_Maturity_Index',
        'Years_Ordinal', 'Revenue_Ordinal', 'Loan_Size_Ordinal',
        'Uses_Credit_Binary', 'GST_Filed_Binary'
    ]
    
    X = df[feature_cols].copy()
    
    # Standardize for clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, scaler, feature_cols

def train_clustering_model(X_scaled, df, n_clusters=5):
    """Train K-Means clustering"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Calculate silhouette score
    silhouette_avg = silhouette_score(X_scaled, clusters)
    print(f"\nClustering Results:")
    print(f"Number of clusters: {n_clusters}")
    print(f"Silhouette Score: {silhouette_avg:.4f}")
    
    # Add cluster labels to dataframe
    df_clustered = df.copy()
    df_clustered['Cluster'] = clusters
    
    # Create persona profiles
    persona_profiles = {}
    for i in range(n_clusters):
        cluster_data = df_clustered[df_clustered['Cluster'] == i]
        
        persona_profiles[f'Persona_{i}'] = {
            'size': len(cluster_data),
            'percentage': len(cluster_data) / len(df) * 100,
            'avg_revenue': cluster_data['Monthly Revenue'].mode()[0] if len(cluster_data) > 0 else 'N/A',
            'dominant_industry': cluster_data['Industry'].mode()[0] if len(cluster_data) > 0 else 'N/A',
            'dominant_business_type': cluster_data['Business Type'].mode()[0] if len(cluster_data) > 0 else 'N/A',
            'avg_digital_readiness': cluster_data['Digital_Readiness_Score'].mean(),
            'avg_credit_health': cluster_data['Credit_Health_Score'].mean(),
            'top_products': cluster_data['Interested Products'].mode()[0] if len(cluster_data) > 0 else 'N/A',
            'adoption_rate': (cluster_data['Likelihood to Use Platform'].isin(['Very Likely', 'Likely']).sum() / len(cluster_data) * 100) if len(cluster_data) > 0 else 0
        }
    
    return kmeans, clusters, silhouette_avg, persona_profiles, df_clustered

def prepare_arm_data(df):
    """Prepare data for Association Rule Mining"""
    # Create transactions from multi-select fields
    transactions = []
    
    for idx, row in df.iterrows():
        transaction = []
        
        # Add interested products
        if pd.notna(row['Interested Products']):
            products = [p.strip() for p in str(row['Interested Products']).split(',')]
            transaction.extend(products)
        
        # Add business characteristics
        transaction.append(f"Industry_{row['Industry']}")
        transaction.append(f"BizType_{row['Business Type']}")
        transaction.append(f"Revenue_{row['Monthly Revenue']}")
        
        # Add borrowing triggers
        if pd.notna(row['Borrowing Trigger']):
            triggers = [t.strip() for t in str(row['Borrowing Trigger']).split(',')]
            transaction.extend([f"Trigger_{t}" for t in triggers])
        
        # Add preferences
        transaction.append(f"Preference_{row['Loan Preference']}")
        transaction.append(f"Tenure_{row['Preferred Tenure']}")
        
        transactions.append(transaction)
    
    return transactions

def train_arm_model(transactions, min_support=0.05, min_confidence=0.5):
    """Train Association Rule Mining"""
    # Encode transactions
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_array, columns=te.columns_)
    
    # Generate frequent itemsets
    frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    
    if len(frequent_itemsets) == 0:
        print("No frequent itemsets found. Try lowering min_support.")
        return None, None
    
    # Generate association rules
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    if len(rules) == 0:
        print("No rules found. Try lowering min_confidence.")
        return frequent_itemsets, None
    
    # Add lift
    rules = rules.sort_values('lift', ascending=False)
    
    print(f"\nAssociation Rule Mining Results:")
    print(f"Frequent Itemsets: {len(frequent_itemsets)}")
    print(f"Association Rules: {len(rules)}")
    print(f"\nTop 10 Rules by Lift:")
    print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
    
    return frequent_itemsets, rules

def save_all_models(classification_model, regression_model, clustering_model, scaler, 
                   feature_cols_classification, feature_cols_regression, feature_cols_clustering,
                   persona_profiles, arm_rules, classification_results, regression_results):
    """Save all trained models and metadata"""
    os.makedirs('models', exist_ok=True)
    
    # Save models
    joblib.dump(classification_model, 'models/classification_model.pkl')
    joblib.dump(regression_model, 'models/regression_model.pkl')
    joblib.dump(clustering_model, 'models/clustering_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Save metadata
    metadata = {
        'feature_cols_classification': feature_cols_classification,
        'feature_cols_regression': feature_cols_regression,
        'feature_cols_clustering': feature_cols_clustering,
        'persona_profiles': persona_profiles
    }
    joblib.dump(metadata, 'models/metadata.pkl')
    
    # Save results
    joblib.dump(classification_results, 'models/classification_results.pkl')
    joblib.dump(regression_results, 'models/regression_results.pkl')
    
    # Save ARM rules
    if arm_rules is not None:
        arm_rules.to_csv('models/association_rules.csv', index=False)
    
    print("\nAll models saved successfully!")

def main():
    """Main training pipeline"""
    print("="*80)
    print("READYFUNDS - COMPREHENSIVE MODEL TRAINING PIPELINE")
    print("="*80)
    
    # Load data
    print("\n1. Loading Data...")
    df = load_and_explore_data('msme_refined_dataset.xlsx')
    
    # Feature engineering
    print("\n2. Feature Engineering...")
    df_processed = engineer_features(df)
    
    # CLASSIFICATION
    print("\n" + "="*80)
    print("3. TRAINING CLASSIFICATION MODELS")
    print("="*80)
    X_class, y_class, feature_cols_class = prepare_classification_data(df_processed)
    classification_model, classification_results, class_feature_importance, X_train_c, X_test_c, y_train_c, y_test_c = train_classification_models(X_class, y_class)
    
    # REGRESSION
    print("\n" + "="*80)
    print("4. TRAINING REGRESSION MODELS")
    print("="*80)
    X_reg, y_reg, feature_cols_reg = prepare_regression_data(df_processed)
    regression_model, regression_results, reg_feature_importance, X_train_r, X_test_r, y_train_r, y_test_r = train_regression_models(X_reg, y_reg)
    
    # CLUSTERING
    print("\n" + "="*80)
    print("5. TRAINING CLUSTERING MODEL")
    print("="*80)
    X_cluster, scaler, feature_cols_cluster = prepare_clustering_data(df_processed)
    clustering_model, clusters, silhouette, persona_profiles, df_clustered = train_clustering_model(X_cluster, df_processed)
    
    # ASSOCIATION RULE MINING
    print("\n" + "="*80)
    print("6. ASSOCIATION RULE MINING")
    print("="*80)
    transactions = prepare_arm_data(df)
    frequent_itemsets, arm_rules = train_arm_model(transactions)
    
    # Save everything
    print("\n" + "="*80)
    print("7. SAVING MODELS")
    print("="*80)
    save_all_models(
        classification_model, regression_model, clustering_model, scaler,
        feature_cols_class, feature_cols_reg, feature_cols_cluster,
        persona_profiles, arm_rules, classification_results, regression_results
    )
    
    # Save processed data for app
    df_processed.to_csv('processed_data.csv', index=False)
    df_clustered.to_csv('clustered_data.csv', index=False)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print("\nNext steps:")
    print("1. Upload all files to GitHub")
    print("2. Deploy on Streamlit Cloud")
    print("3. Start making data-driven decisions!")

if __name__ == "__main__":
    main()
