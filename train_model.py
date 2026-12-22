import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
import joblib

# Load dataset
data = pd.read_excel("student.csv.xlsx")

# Convert numeric columns properly
cols = ['Study Hours','Sleep Hours','Attendance (%)','Grade1','Grade2']

for col in cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# Fix Extra Curricular column
data['Extracurricular Activities'] = data['Extracurricular Activities'].astype(str).str.strip()
data['Extracurricular Activities'] = data['Extracurricular Activities'].map({
    'Yes':1, 'No':0, 'yes':1, 'no':0
})

# Remove empty values
data = data.dropna()

# 🔍 Check types (VERY IMPORTANT)
print(data.dtypes)

# Features & target
X = data[['Study Hours','Sleep Hours','Attendance (%)','Grade1','Extracurricular Activities']]
y = data['Grade2']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Models
models = {
    "linear": LinearRegression(),
    "decision_tree": DecisionTreeRegressor(),
    "random_forest": RandomForestRegressor(),
    "svm": SVR(),
    "xgboost": XGBRegressor()
}

accuracies = {}

# Train + Save
for name, model in models.items():
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)   # REAL accuracy
    accuracies[name] = round(acc, 2)

    joblib.dump(model, f"{name}.pkl")

# Save accuracies
joblib.dump(accuracies, "accuracies.pkl")

print("Training completed ✅")