from flask import Flask, render_template, request
import numpy as np
import matplotlib.pyplot as plt
import joblib

app = Flask(__name__)

# Load models
models = {
    "Linear Regression": joblib.load("linear.pkl"),
    "Decision Tree": joblib.load("decision_tree.pkl"),
    "Random Forest": joblib.load("random_forest.pkl"),
    "SVM": joblib.load("svm.pkl"),
    "XGBoost": joblib.load("xgboost.pkl")
}

# Load saved accuracies
accuracies_data = joblib.load("accuracies.pkl")

student_data = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/model_select', methods=['POST'])
def model_select():
    global student_data

    student_data = {
        "study": float(request.form['study']),
        "sleep": float(request.form['sleep']),
        "attendance": float(request.form['attendance']),
        "grade1": float(request.form['grade1']),
        "extra": 1 if request.form['extra'] == "yes" else 0
    }

    return render_template('model_select.html', models=models.keys())

@app.route('/result', methods=['POST'])
def result():
    selected = request.form.getlist('models')

    if len(selected) != 2:
        return "⚠️ Please select exactly 2 models"

    # Input for prediction
    X = np.array([[ 
        student_data['study'],
        student_data['sleep'],
        student_data['attendance'],
        student_data['grade1'],
        student_data['extra']
    ]])

    predictions = {}
    accuracies = {}

    # Mapping keys
    mapping = {
        "Linear Regression": "linear",
        "Decision Tree": "decision_tree",
        "Random Forest": "random_forest",
        "SVM": "svm",
        "XGBoost": "xgboost"
    }

    # Prediction + Accuracy
    for m in selected:
        model = models[m]
        pred = model.predict(X)[0]

        predictions[m] = round(pred, 2)

        key = mapping[m]
        accuracies[m] = accuracies_data[key]

    # 🔥 Find best model
    best_model = max(accuracies, key=accuracies.get)

    # 📊 Graph
    names = list(accuracies.keys())
    values = list(accuracies.values())

    plt.figure()
    plt.bar(names, values)
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.title("Model Comparison")
    plt.savefig("static/graph.png")
    plt.close()

    # Send everything to HTML
    return render_template("result.html",
                           predictions=predictions,
                           accuracies=accuracies,
                           best_model=best_model,
                           graph="graph.png")

if __name__ == '__main__':
    app.run(debug=True)