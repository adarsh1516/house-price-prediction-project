from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# load files
model = joblib.load("house_price_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    sample = {
        'OverallQual': int(request.form['OverallQual']),
        'GrLivArea': int(request.form['GrLivArea']),
        'GarageCars': int(request.form['GarageCars']),
        'GarageArea': int(request.form['GarageArea']),
        'TotalBsmtSF': int(request.form['TotalBsmtSF']),
        '1stFlrSF': int(request.form['FirstFlrSF']),
        'FullBath': int(request.form['FullBath']),
        'TotRmsAbvGrd': int(request.form['TotRmsAbvGrd']),
        'YearBuilt': int(request.form['YearBuilt']),
        'YearRemodAdd': int(request.form['YearRemodAdd']),

        'MSZoning': request.form['MSZoning'],
        'Utilities': request.form['Utilities'],
        'BldgType': request.form['BldgType'],
        'Heating': request.form['Heating'],
        'KitchenQual': request.form['KitchenQual'],
        'SaleCondition': request.form['SaleCondition'],
        'LandSlope': request.form['LandSlope']
    }

    input_df = pd.DataFrame([sample])

    # scale
    scale_cols = scaler.feature_names_in_

    input_df[scale_cols] = scaler.transform(input_df[scale_cols])

    # encoding
    input_df = pd.get_dummies(input_df)

    # align columns
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # prediction
    prediction = model.predict(input_df)

    predicted_price = round(prediction[0], 2)

    return render_template(
        'index.html',
        prediction_text=f'Estimated House Price: ${predicted_price:,}'
    )


if __name__ == '__main__':
    app.run(debug=True)