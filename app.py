from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

app = Flask(__name__)


model = None
scaler = None
encoders = None
expected_columns = None

if os.path.exists("model.pkl"):
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    encoders = pickle.load(open("encoders.pkl", "rb"))
    expected_columns = pickle.load(open("columns.pkl", "rb"))

def clean_columns(cols):
    return [col.strip().lower().replace(" ", "") for col in cols]

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('file')

    if not file or file.filename == "":
        return render_template('index.html', error="⚠️ No file selected!")

    try:
       
        if file.filename.endswith('.csv'):
            data = pd.read_csv(file)
        else:
            data = pd.read_excel(file)

        if data.empty:
            return render_template('index.html', error="⚠️ Empty dataset!")

       
        data.columns = clean_columns(data.columns)

        
        possible_targets = ['churn', 'target', 'label', 'output', 'exited', 'left']
        target_col = None

        for col in data.columns:
            if col in possible_targets:
                target_col = col
                break

        if target_col is None:
            return render_template('index.html', error="⚠️ No target column found!")

        
        if model and expected_columns:
            expected_clean = clean_columns(expected_columns)

            if set(expected_clean).issubset(set(data.columns)):

                mapping = dict(zip(expected_clean, expected_columns))
                data = data[expected_clean]
                data.rename(columns=mapping, inplace=True)

                for col in expected_columns:
                    if col not in data.columns:
                        data[col] = 0

                for col in data.columns:
                    if col in encoders:
                        le = encoders[col]
                        data[col] = data[col].astype(str).map(
                            dict(zip(le.classes_, le.transform(le.classes_)))
                        ).fillna(0)

                X_scaled = scaler.transform(data)
                preds = model.predict(X_scaled)

                report = None
                cm = None
                reasons = ["🔹 Using pre-trained model for prediction"]

            else:
                preds, report, cm, reasons = train_new_model(data, target_col)

        else:
            preds, report, cm, reasons = train_new_model(data, target_col)

       
        total = len(preds)
        churned = int(sum(preds))
        stayed = total - churned

        status = "Customer will Churn ❌" if preds[0] == 1 else "Customer will Stay ✅"

        churn_percent = (churned / total) * 100

        if churn_percent > 50:
            risk = "High Risk 🔴"
        elif churn_percent > 25:
            risk = "Medium Risk 🟡"
        else:
            risk = "Low Risk 🟢"

        return render_template(
            'index.html',
            total=total,
            churned=churned,
            stayed=stayed,
            status=status,
            risk=risk,
            report=report,
            cm=cm,
            reasons=reasons
        )

    except Exception as e:
        return render_template('index.html', error=str(e))



def train_new_model(data, target_col):

    X = data.drop(columns=[target_col])
    y = data[target_col]

    
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y.astype(str))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

   
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds).tolist()

    
    importances = model.feature_importances_
    features = X.columns

    feature_importance = sorted(
        zip(features, importances),
        key=lambda x: x[1],
        reverse=True
    )

   
    reason_map = {
        # Telecom
        "tenure": "Customers with shorter subscription duration are more likely to leave",
        "monthlycharges": "High monthly charges may lead to dissatisfaction",
        "totalcharges": "High overall spending may increase churn risk",
        "contract": "Short-term contracts lead to higher churn",
        "internetservice": "Service type may not meet customer expectations",
        "paymentmethod": "Complex payment methods can reduce retention",

        # Banking
        "balance": "Low account balance indicates low engagement",
        "creditscore": "Lower credit score customers tend to churn more",
        "age": "Certain age groups show higher churn behavior",
        "geography": "Customer location impacts service satisfaction",

        # Gym
        "avg_class_frequency_current_month": "Low recent activity shows reduced engagement",
        "avg_class_frequency_total": "Low overall attendance indicates weak loyalty",
        "lifetime": "Short customer lifetime increases churn probability",

        # General
        "usage": "Low usage indicates disengagement",
        "supportcalls": "Frequent complaints indicate dissatisfaction",
        "customerservicecalls": "Too many support calls increase churn risk"
    }

    reasons = []

    for f, importance in feature_importance[:5]:
        key = f.lower().replace(" ", "")

        if key in reason_map:
            reasons.append(f"🔹 {reason_map[key]}")
        else:
            reasons.append(f"🔹 {f} plays a key role in customer churn behavior")

    return preds, report, cm, reasons


if __name__ == "__main__":
    app.run(debug=True)