from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("wellbeing_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/Prediction")
def prediction():
    return render_template("indexnew.html")

@app.route("/predict", methods=["POST"])
def predict():

    country = float(request.form["Country"])
    life = float(request.form["Life Expectancy"])
    expected = float(request.form["Expected Years"])
    mean = float(request.form["Mean Years"])
    gni = float(request.form["GNI"])

    data = pd.DataFrame([[country, life, expected, mean, gni]],
                        columns=[
                            "Country",
                            "Life Expectancy at Birth (2021)",
                            "Expected Years of Schooling (2021)",
                            "Mean Years of Schooling (2021)",
                            "Gross National Income Per Capita (2021)"
                        ])

    prediction = model.predict(data)[0]

    return render_template(
        "resultnew.html",
        prediction_text=f"Predicted Well-Being Index : {prediction:.3f}"
    )

if __name__ == "__main__":
    app.run(debug=True)