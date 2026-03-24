"""
Модуль машинного навчання для прогнозування цін криптовалют.
Три моделі: LSTM, випадковий ліс (Random Forest), градієнтне підсилення (XGBoost).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')


class MLEngine:
    """Прогнозування цін криптовалют за допомогою ML."""

    def __init__(self, lookback=60, test_size=0.15, val_size=0.15):
        self.lookback = lookback
        self.test_size = test_size
        self.val_size = val_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.models = {}
        self.results = {}

    # ========== ПІДГОТОВКА ДАНИХ ==========

    def prepare_lstm_data(self, prices):
        """Підготовка послідовностей для LSTM."""
        scaled = self.scaler.fit_transform(prices.values.reshape(-1, 1))

        X, y = [], []
        for i in range(self.lookback, len(scaled)):
            X.append(scaled[i - self.lookback:i, 0])
            y.append(scaled[i, 0])

        X, y = np.array(X), np.array(y)
        X = X.reshape((X.shape[0], X.shape[1], 1))

        n = len(X)
        test_idx = int(n * (1 - self.test_size))
        val_idx = int(n * (1 - self.test_size - self.val_size))

        return {
            'X_train': X[:val_idx], 'y_train': y[:val_idx],
            'X_val': X[val_idx:test_idx], 'y_val': y[val_idx:test_idx],
            'X_test': X[test_idx:], 'y_test': y[test_idx:]
        }

    def prepare_tabular_data(self, df_with_indicators):
        """Підготовка табличних даних для випадкового лісу та XGBoost."""
        feature_cols = [c for c in df_with_indicators.columns
                       if c not in ['open', 'high', 'low', 'close', 'volume']]
        X = df_with_indicators[feature_cols].values
        y = df_with_indicators['close'].values

        n = len(X)
        test_idx = int(n * (1 - self.test_size))
        val_idx = int(n * (1 - self.test_size - self.val_size))

        return {
            'X_train': X[:val_idx], 'y_train': y[:val_idx],
            'X_val': X[val_idx:test_idx], 'y_val': y[val_idx:test_idx],
            'X_test': X[test_idx:], 'y_test': y[test_idx:],
            'feature_names': feature_cols
        }

    # ========== НАВЧАННЯ МОДЕЛЕЙ ==========

    def train_lstm(self, prices, epochs=50, batch_size=32):
        """Навчання LSTM (довга короткочасна пам'ять)."""
        print("  Навчання LSTM...")
        data = self.prepare_lstm_data(prices)

        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(self.lookback, 1)),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')

        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        history = model.fit(
            data['X_train'], data['y_train'],
            validation_data=(data['X_val'], data['y_val']),
            epochs=epochs, batch_size=batch_size,
            callbacks=[early_stop], verbose=0
        )

        pred_test = model.predict(data['X_test'], verbose=0)
        pred_test = self.scaler.inverse_transform(pred_test)
        y_test_actual = self.scaler.inverse_transform(data['y_test'].reshape(-1, 1))

        metrics = self._calc_metrics(y_test_actual.flatten(), pred_test.flatten())
        self.models['lstm'] = model
        self.results['lstm'] = {
            'predictions': pred_test.flatten(),
            'actual': y_test_actual.flatten(),
            'metrics': metrics,
            'history': history.history
        }

        print(f"    MSE: {metrics['mse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f} | MAPE: {metrics['mape']:.2f}%")
        return metrics

    def train_random_forest(self, df_with_indicators):
        """Навчання випадкового лісу (Random Forest)."""
        print("  Навчання випадкового лісу...")
        data = self.prepare_tabular_data(df_with_indicators)

        model = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        model.fit(data['X_train'], data['y_train'])

        pred_test = model.predict(data['X_test'])
        metrics = self._calc_metrics(data['y_test'], pred_test)

        self.models['rf'] = model
        self.results['rf'] = {
            'predictions': pred_test,
            'actual': data['y_test'],
            'metrics': metrics,
            'feature_importance': dict(zip(data['feature_names'], model.feature_importances_))
        }

        print(f"    MSE: {metrics['mse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f} | MAPE: {metrics['mape']:.2f}%")
        return metrics

    def train_xgboost(self, df_with_indicators):
        """Навчання XGBoost (градієнтне підсилення)."""
        print("  Навчання XGBoost...")
        data = self.prepare_tabular_data(df_with_indicators)

        model = xgb.XGBRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=6,
            random_state=42, verbosity=0
        )
        model.fit(data['X_train'], data['y_train'])

        pred_test = model.predict(data['X_test'])
        metrics = self._calc_metrics(data['y_test'], pred_test)

        self.models['xgb'] = model
        self.results['xgb'] = {
            'predictions': pred_test,
            'actual': data['y_test'],
            'metrics': metrics
        }

        print(f"    MSE: {metrics['mse']:.2f} | MAE: {metrics['mae']:.2f} | R²: {metrics['r2']:.4f} | MAPE: {metrics['mape']:.2f}%")
        return metrics

    # ========== МЕТРИКИ ==========

    def _calc_metrics(self, actual, predicted):
        """Розрахунок метрик якості прогнозування."""
        return {
            'mse': mean_squared_error(actual, predicted),
            'rmse': np.sqrt(mean_squared_error(actual, predicted)),
            'mae': mean_absolute_error(actual, predicted),
            'r2': r2_score(actual, predicted),
            'mape': np.mean(np.abs((actual - predicted) / (actual + 1e-10))) * 100
        }

    def get_comparison_table(self):
        """Таблиця порівняння всіх моделей."""
        rows = []
        names = {'lstm': 'LSTM', 'rf': 'Випадковий ліс', 'xgb': 'XGBoost'}
        for key, result in self.results.items():
            m = result['metrics']
            rows.append({
                'Модель': names.get(key, key),
                'MSE': round(m['mse'], 2),
                'RMSE': round(m['rmse'], 2),
                'MAE': round(m['mae'], 2),
                'R²': round(m['r2'], 4),
                'MAPE (%)': round(m['mape'], 2)
            })
        return pd.DataFrame(rows)
