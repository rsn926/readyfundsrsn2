# 💰 ReadyFunds Analytics Dashboard

**Data-Driven Credit Solutions for MSMEs**

A comprehensive analytics dashboard powered by Machine Learning to help ReadyFunds make intelligent, data-driven decisions for MSME lending.

## 🚀 Features

### 1. **Executive Dashboard**
- High-level business metrics and KPIs
- Market size analysis and opportunity assessment
- Revenue projections (Conservative, Base, Aggressive scenarios)
- Model performance overview
- Strategic recommendations

### 2. **Customer Intelligence**
- Customer segmentation using K-Means clustering
- Detailed persona profiles with characteristics
- Association Rule Mining for product affinity
- Cross-sell opportunity identification
- Industry and segment analysis

### 3. **Predictive Engine** ⭐ (Core Feature)
- **Single Customer Prediction**: Score individual leads
- **Bulk Upload & Scoring**: Process CSV files with multiple customers
- Get predictions for:
  - Adoption Probability (Classification)
  - Credit Need Forecast (Regression)
  - Persona Assignment (Clustering)
  - Risk Score & Pricing Recommendations
- Download scored results for sales team

### 4. **Risk Analytics**
- Portfolio risk distribution
- Default history analysis
- Risk-based pricing matrix
- Concentration risk monitoring
- Early warning system
- Portfolio health score

## 🤖 ML Models Implemented

| Model | Algorithm | Purpose | Metrics |
|-------|-----------|---------|---------|
| **Classification** | XGBoost, Random Forest, Logistic Regression | Predict if MSME will adopt platform | Accuracy, Precision, Recall, F1, ROC-AUC |
| **Regression** | XGBoost, Random Forest, Linear Regression | Forecast credit need (12 months) | R², RMSE, MAE, MAPE |
| **Clustering** | K-Means | Create customer personas | Silhouette Score |
| **Association Rule Mining** | Apriori | Find product affinity patterns | Support, Confidence, Lift |

## 📁 Project Structure

```
readyfunds_analytics/
├── app.py                              # Main Streamlit app (Home page)
├── train_models.py                     # ML model training script
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── msme_refined_dataset.xlsx          # Dataset (YOU NEED TO ADD THIS)
├── models/                             # Trained models (generated after training)
│   ├── classification_model.pkl
│   ├── regression_model.pkl
│   ├── clustering_model.pkl
│   ├── scaler.pkl
│   ├── metadata.pkl
│   └── association_rules.csv
├── processed_data.csv                 # Processed dataset (generated)
├── clustered_data.csv                 # Data with cluster labels (generated)
└── pages/                             # Streamlit multi-page app
    ├── 1_📊_Executive_Dashboard.py
    ├── 2_🎯_Customer_Intelligence.py
    ├── 3_🔮_Predictive_Engine.py
    └── 4_🛡️_Risk_Analytics.py
```

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or download this repository**

2. **Add your dataset**
   - Place `msme_refined_dataset.xlsx` in the root directory
   - This file should contain the survey data

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train ML models** (IMPORTANT - Run this first!)
   ```bash
   python train_models.py
   ```
   
   This will:
   - Load and process the dataset
   - Train all 4 ML models
   - Save trained models to `models/` folder
   - Generate processed data files
   - Takes approximately 2-3 minutes

   **Expected Output:**
   ```
   ================================================================================
   READYFUNDS - COMPREHENSIVE MODEL TRAINING PIPELINE
   ================================================================================
   
   1. Loading Data...
   2. Feature Engineering...
   3. TRAINING CLASSIFICATION MODELS
   4. TRAINING REGRESSION MODELS
   5. TRAINING CLUSTERING MODEL
   6. ASSOCIATION RULE MINING
   7. SAVING MODELS
   
   TRAINING COMPLETE!
   ```

5. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

6. **Open your browser**
   - The app will automatically open at `http://localhost:8501`
   - If not, navigate to the URL shown in terminal

## 🌐 Deployment on Streamlit Cloud

### Step-by-Step Guide

1. **Upload to GitHub**
   ```bash
   # Initialize git repository
   git init
   git add .
   git commit -m "Initial commit: ReadyFunds Analytics Dashboard"
   
   # Create repository on GitHub.com and push
   git remote add origin https://github.com/YOUR_USERNAME/readyfunds-analytics.git
   git push -u origin main
   ```

2. **IMPORTANT: Train models locally first**
   - Run `python train_models.py` on your local machine
   - This generates the `models/` folder
   - **Add the entire `models/` folder to git**
   ```bash
   git add models/
   git commit -m "Add trained models"
   git push
   ```

3. **Deploy on Streamlit Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository
   - Main file path: `app.py`
   - Click "Deploy"

4. **Your app will be live!**
   - URL will be: `https://YOUR_USERNAME-readyfunds-analytics-app-xxxxx.streamlit.app`

### Important Notes for Deployment

- ✅ **DO include**: All Python files, `models/` folder, `requirements.txt`, `README.md`
- ✅ **DO include**: `msme_refined_dataset.xlsx` if using for reference
- ✅ **DO include**: `processed_data.csv` and `clustered_data.csv` (generated files)
- ❌ **DON'T train models on Streamlit Cloud** (it will time out)

## 📊 Using the Dashboard

### For Marketing Team
1. Go to **Predictive Engine**
2. Upload CSV with new leads
3. Get scored results with:
   - Priority classification (High/Medium/Low)
   - Adoption probability
   - Recommended products
4. Download results and prioritize outreach

### For Sales Team
1. Use **Single Customer Prediction** for quick assessments
2. Get instant recommendations:
   - Sales strategy
   - Pricing
   - Channel approach
3. Check persona profile for messaging guidance

### For Risk Team
1. Monitor **Risk Analytics** dashboard
2. Track portfolio health score
3. Review early warning indicators
4. Adjust credit limits based on risk scores

### For Leadership
1. Review **Executive Dashboard** for KPIs
2. Check revenue projections
3. Monitor model performance
4. Track customer acquisition funnel

## 📈 Key Business Metrics

Based on 2,000 MSME survey responses:

- **Addressable Market**: 60.5% show strong adoption intent (1,210 MSMEs)
- **Digital Readiness**: 69% comfortable with mobile apps
- **Credit Demand**: ₹280Cr total demand (next 12 months)
- **Avg Ticket Size**: ₹5-8L per customer
- **Low Default Risk**: 62.1% never defaulted

## 🔧 Troubleshooting

### Common Issues

**1. "Models not found" error**
- **Solution**: Run `python train_models.py` first
- Make sure it completes successfully
- Check that `models/` folder is created

**2. "Module not found" error**
- **Solution**: Reinstall dependencies: `pip install -r requirements.txt`
- Make sure you're using Python 3.8+

**3. "File not found: msme_refined_dataset.xlsx"**
- **Solution**: Place your Excel dataset in the root directory
- Check filename matches exactly (case-sensitive)

**4. App runs but shows errors**
- **Solution**: Check that all model files exist in `models/` folder
- Re-run training: `python train_models.py`

**5. Streamlit Cloud deployment fails**
- **Solution**: Ensure `models/` folder is committed to git
- Check that requirements.txt has all dependencies
- Don't try to train models on Streamlit Cloud

## 📞 Support

For issues or questions:
1. Check this README
2. Review error messages carefully
3. Ensure all setup steps completed
4. Check that dataset is in correct format

## 📝 Dataset Requirements

Your `msme_refined_dataset.xlsx` should have these columns:
- Business Type
- Industry
- Years in Operation
- Monthly Revenue
- Revenue Stability
- Major Expenses
- Digital Transactions %
- GST Filing
- Uses Credit Currently
- Past Credit Types
- Default History
- Typical Loan Size
- Borrowing Trigger
- Customer Payment Cycle
- Maintains Inventory
- Inventory Period
- Interested Products
- Loan Preference
- Preferred Tenure
- Repayment Style
- Comfort with App
- Willing to Share Data
- Adoption Barrier
- Likelihood to Use Platform
- Expected Credit Need (12 months)

## 🎯 Next Steps After Setup

1. ✅ Run model training
2. ✅ Explore the dashboard locally
3. ✅ Test with sample predictions
4. ✅ Upload to GitHub
5. ✅ Deploy on Streamlit Cloud
6. 🚀 Start making data-driven decisions!

## 📊 Model Performance Expectations

After training, you should see:
- **Classification Accuracy**: 75-85%
- **Regression R²**: 0.70-0.80
- **Clustering Silhouette**: 0.40-0.60
- **ARM Rules**: 50-200 strong associations

## 🏆 Success Metrics

Use this dashboard to achieve:
- **40% reduction in CAC** (better targeting)
- **2x conversion rate** (persona-based messaging)
- **4x cross-sell rate** (ARM-driven recommendations)
- **15% improvement in portfolio yield** (risk-based pricing)

---

## 💡 Tips for Best Results

1. **Keep dataset fresh**: Re-train models quarterly with new data
2. **Monitor model drift**: Check performance metrics regularly
3. **Update personas**: Review cluster profiles as market evolves
4. **Validate predictions**: Compare predicted vs actual outcomes
5. **Iterate on features**: Add new data sources as available

---

**Built with ❤️ for ReadyFunds**

*Empowering MSMEs through Data-Driven Financial Services*
