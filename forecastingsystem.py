# train_models.py

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import tensorflow as tf
import joblib
import holidays
import os

os.makedirs("models", exist_ok=True)

df = pd.read_excel("Forecasting Case- Study.xlsx")

df['Date'] = pd.to_datetime(df['Date'])

all_results = []

states = df['State'].unique()

for state in states:

    state_df = df[df['State'] == state].copy()

    state_df = state_df[['Date', 'Total']]

    state_df.columns = ['Date', 'Sales']

    state_df = state_df.sort_values('Date')

    state_df = state_df.set_index('Date')

    state_df = state_df.asfreq('D')

    state_df['Sales'] = state_df['Sales'].fillna(method='ffill')

    state_df['lag_1'] = state_df['Sales'].shift(1)
    state_df['lag_7'] = state_df['Sales'].shift(7)
    state_df['lag_30'] = state_df['Sales'].shift(30)

    state_df['rolling_mean_7'] = state_df['Sales'].rolling(7).mean()
    state_df['rolling_std_7'] = state_df['Sales'].rolling(7).std()

    state_df['day_of_week'] = state_df.index.dayofweek
    state_df['month'] = state_df.index.month

    india_holidays = holidays.India()

    state_df['holiday_flag'] = state_df.index.map(
        lambda x: 1 if x in india_holidays else 0
    )

    state_df.dropna(inplace=True)

    train = state_df[:-56]
    test = state_df[-56:]

    def evaluate(y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        return rmse, mae, r2

    results = []

    # SARIMA

    try:
        sarima_model = SARIMAX(
            train['Sales'],
            order=(1,1,1),
            seasonal_order=(1,1,1,7)
        )

        sarima_result = sarima_model.fit(disp=False)

        sarima_pred = sarima_result.forecast(steps=56)

        rmse, mae, r2 = evaluate(test['Sales'], sarima_pred)

        results.append(['SARIMA', rmse, mae, r2])

    except Exception as e:
        print("SARIMA Error:", e)

    # PROPHET

    try:
        prophet_train = train.reset_index()[['Date', 'Sales']]
        prophet_train.columns = ['ds', 'y']

        prophet_model = Prophet()

        prophet_model.fit(prophet_train)

        future = prophet_model.make_future_dataframe(periods=56)

        forecast = prophet_model.predict(future)

        prophet_pred = forecast.tail(56)['yhat'].values

        rmse, mae, r2 = evaluate(test['Sales'].values, prophet_pred)

        results.append(['Prophet', rmse, mae, r2])

    except Exception as e:
        print("Prophet Error:", e)

    # XGBOOST

    try:

        feature_cols = [
            'lag_1',
            'lag_7',
            'lag_30',
            'rolling_mean_7',
            'rolling_std_7',
            'day_of_week',
            'month',
            'holiday_flag'
        ]

        X_train = train[feature_cols]
        y_train = train['Sales']

        X_test = test[feature_cols]
        y_test = test['Sales']

        xgb_model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        )

        xgb_model.fit(X_train, y_train)

        xgb_pred = xgb_model.predict(X_test)

        rmse, mae, r2 = evaluate(y_test, xgb_pred)

        results.append(['XGBoost', rmse, mae, r2])

    except Exception as e:
        print("XGBoost Error:", e)

    # LSTM

    try:

        scaler = MinMaxScaler()

        scaled = scaler.fit_transform(state_df[['Sales']])

        sequence_length = 30

        X = []
        y = []

        for i in range(sequence_length, len(scaled)):
            X.append(scaled[i-sequence_length:i])
            y.append(scaled[i])

        X = np.array(X)
        y = np.array(y)

        split = len(X) - 56

        X_train_lstm = X[:split]
        y_train_lstm = y[:split]

        X_test_lstm = X[split:]
        y_test_lstm = y[split:]

        model = Sequential()

        model.add(
            LSTM(
                64,
                activation='relu',
                input_shape=(X_train_lstm.shape[1], 1)
            )
        )

        model.add(Dense(1))

        model.compile(
            optimizer='adam',
            loss='mse'
        )

        model.fit(
            X_train_lstm,
            y_train_lstm,
            epochs=10,
            batch_size=32,
            verbose=0
        )

        lstm_pred = model.predict(X_test_lstm)

        lstm_pred = scaler.inverse_transform(lstm_pred)
        y_test_actual = scaler.inverse_transform(y_test_lstm)

        rmse, mae, r2 = evaluate(y_test_actual, lstm_pred)

        results.append(['LSTM', rmse, mae, r2])

    except Exception as e:
        print("LSTM Error:", e)

    results_df = pd.DataFrame(
        results,
        columns=['Model', 'RMSE', 'MAE', 'R2']
    )

    print("\n")
    print(state)
    print(results_df)

    best_model = results_df.loc[
        results_df['RMSE'].idxmin()
    ]

    print("\nBest Model:", best_model['Model'])

    all_results.append({
        'State': state,
        'Best_Model': best_model['Model'],
        'RMSE': best_model['RMSE'],
        'MAE': best_model['MAE'],
        'R2': best_model['R2']
    })

    if best_model['Model'] == 'XGBoost':
        joblib.dump(
            xgb_model,
            f"models/{state}_model.pkl"
        )

final_results = pd.DataFrame(all_results)

print(final_results)

final_results.to_csv(
    "model_results.csv",
    index=False
)




# app.py

from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI()

@app.get("/")
def home():
    return {
        "message": "Sales Forecasting API Running"
    }

@app.get("/predict/{state}")
def predict(state: str):

    model = joblib.load(
        f"models/{state}_model.pkl"
    )

    sample = pd.DataFrame({
        'lag_1': [100],
        'lag_7': [120],
        'lag_30': [150],
        'rolling_mean_7': [110],
        'rolling_std_7': [10],
        'day_of_week': [2],
        'month': [6],
        'holiday_flag': [0]
    })

    pred = model.predict(sample)

    return {
        "state": state,
        "prediction": pred.tolist()
    }