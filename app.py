from flask import Flask,render_template,request
import pandas as pd
import pickle

app=Flask(__name__)


model=pickle.load(open('titanic_model.pkl','rb'))
le=pickle.load(open('encoder.pkl','rb'))


def predict_new_passenger(Pclass,Sex,Age,SibSp,Parch,Fare,Embarked,Deck):
    Sex_encoded=le.transform([Sex])[0]
    FamilySize=SibSp+Parch +1
    embarked_Q=1 if Embarked =='Q' else 0
    embarked_S=1 if Embarked =='S' else 0
    # Deck encoding
    deck_map = {'B': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4, 'G': 5, 'T': 6, 'U': 7}
    deck_values = [0] * 8
    if Deck in deck_map:
        deck_values[deck_map[Deck]] = 1

    data = {
        'Pclass': [Pclass],
        'Sex': [Sex_encoded],
        'Age': [Age],
        'SibSp': [SibSp],
        'Parch': [Parch],
        'Fare': [Fare],
        'Embarked_Q': [embarked_Q],
        'Embarked_S': [embarked_S],
        'Deck_B': [deck_values[0]],
        'Deck_C': [deck_values[1]],
        'Deck_D': [deck_values[2]],
        'Deck_E': [deck_values[3]],
        'Deck_F': [deck_values[4]],
        'Deck_G': [deck_values[5]],
        'Deck_T': [deck_values[6]],
        'Deck_U': [deck_values[7]],
        'FamilySize': [FamilySize]
    }

    df = pd.DataFrame(data)
    prediction = model.predict(df)[0]
    return "Survived 🟢" if prediction == 1 else "Did Not Survive 🔴"

@app.route('/',methods=['GET','POST'])
def index():
    result=""
    if request.method=='POST':
       result=predict_new_passenger(
           int(request.form['Pclass']),
           request.form['Sex'],
           int(request.form["Age"]),
           int(request.form["SibSp"]),
           int(request.form["Parch"]),
           float(request.form["Fare"]),
           request.form["Embarked"],
           request.form["Deck"]

       )

    return render_template('index.html',result=result)





if __name__=='__main__':
    app.run(debug=True)
