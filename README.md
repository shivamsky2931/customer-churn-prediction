# Customer Churn Prediction & Retention System

An end-to-end machine learning project built on `customer-churn-training.csv` to identify at-risk subscribers, quantify churn probability, and map accounts to retention interventions.

## Project Structure
```text
customer-churn-project/
├── data/
│   └── customer-churn-training.csv   # Training dataset (12 records, 7 columns)
├── models/
│   ├── churn_pipeline.joblib         # Pre-trained scikit-learn Pipeline
│   └── metrics.json                  # Leave-One-Out Cross-Validation (LOOCV) metrics
├── src/
│   ├── features.py                   # Domain feature engineering ratios
│   ├── train.py                      # Model training & LOOCV benchmarking script
│   └── predict.py                    # CLI batch inference & risk-tier scoring
├── app.py                            # Interactive Streamlit web dashboard
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train & benchmark models (Logistic Regression, Decision Tree, Random Forest):**
   ```bash
   python src/train.py --data data/customer-churn-training.csv
   ```

3. **Run batch predictions on new customers:**
   ```bash
   python src/predict.py --input data/customer-churn-training.csv --output predictions.csv
   ```

4. **Launch the interactive Streamlit app:**
   ```bash
   streamlit run app.py
   ```
