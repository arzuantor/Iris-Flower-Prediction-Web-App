from flask import Flask, render_template, request
import pickle

app = Flask(__name__, template_folder= "template")
model = pickle.load(open("model/iris.pkl","rb"))


@app.route("/")
def home():
     return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
     sep_len= float(request.form.get("sepal_length"))
     sep_wid= float(request.form.get("sepal_width"))
     pat_len= float(request.form.get("petal_length"))
     pat_wid= float(request.form.get("petal_width"))

     feature= [sep_len, sep_wid,pat_len,pat_wid]
     pred = model.predict([feature])
     out= pred[0]
     return render_template("index.html", prediction_data=f"Predicted flower is:: {out}")

if __name__=="__main__":
     app.run(debug=True)