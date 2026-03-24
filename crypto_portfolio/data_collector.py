"""
Модуль збору та обробки даних з криптовалютних бірж.
Використовує yfinance для завантаження реальних історичних даних.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

CRYPTO_TICKERS = {
    'BTC': 'BTC-USD',
    'ETH': 'ETH-USD',
    'BNB': 'BNB-USD',
    'SOL': 'SOL-USD',
    'ADA': 'ADA-USD',
}


class DataCollector:
    """Збір та обробка даних з криптовалютних бірж."""

    def __init__(self, symbols=None, period_days=730):
        self.symbols = symbols or ['BTC', 'ETH', 'BNB', 'SOL', 'ADA']
        self.period_days = period_days
        self.data = {}

    def fetch_prices(self):
        """Завантаження реальних історичних даних через yfinance."""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.period_days)

        print("Завантаження даних з Yahoo Finance...")
        for symbol in self.symbols:
            ticker = CRYPTO_TICKERS.get(symbol, f'{symbol}-USD')
            try:
                df = yf.download(ticker, start=start_date, end=end_date, progress=False)
                if df.empty:
                    print(f"  [!] {symbol}: дані не знайдено")
                    continue
                # Приводимо назви стовпців до нижнього регістру
                df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
                self.data[symbol] = df
                print(f"  [OK] {symbol}: {len(df)} записів ({df.index[0].strftime('%Y-%m-%d')} - {df.index[-1].strftime('%Y-%m-%d')})")
            except Exception as e:
                print(f"  [!] {symbol}: помилка - {e}")

        return self.data

    def add_technical_indicators(self, df):
        """Розрахунок технічних індикаторів."""
        d = df.copy()

        # Ковзні середні (SMA)
        d['sma_7'] = d['close'].rolling(window=7).mean()
        d['sma_21'] = d['close'].rolling(window=21).mean()
        d['sma_50'] = d['close'].rolling(window=50).mean()

        # Експоненційні ковзні середні (EMA)
        d['ema_12'] = d['close'].ewm(span=12, adjust=False).mean()
        d['ema_26'] = d['close'].ewm(span=26, adjust=False).mean()

        # MACD
        d['macd'] = d['ema_12'] - d['ema_26']
        d['macd_signal'] = d['macd'].ewm(span=9, adjust=False).mean()
        d['macd_hist'] = d['macd'] - d['macd_signal']

        # RSI (індекс відносної сили)
        delta = d['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        d['rsi'] = 100 - (100 / (1 + rs))

        # Смуги Болінджера
        d['bb_mid'] = d['close'].rolling(window=20).mean()
        bb_std = d['close'].rolling(window=20).std()
        d['bb_upper'] = d['bb_mid'] + 2 * bb_std
        d['bb_lower'] = d['bb_mid'] - 2 * bb_std
        d['bb_width'] = (d['bb_upper'] - d['bb_lower']) / (d['bb_mid'] + 1e-10)

        # Зсунуті у часі ознаки (дохідність за N днів)
        for lag in [1, 3, 7, 14, 30]:
            d[f'return_{lag}d'] = d['close'].pct_change(lag)

        # Волатильність
        d['volatility_7'] = d['close'].pct_change().rolling(window=7).std()
        d['volatility_30'] = d['close'].pct_change().rolling(window=30).std()

        # Обсяг торгів
        d['volume_sma_7'] = d['volume'].rolling(window=7).mean()
        d['volume_ratio'] = d['volume'] / (d['volume_sma_7'] + 1e-10)

        return d.dropna()

    def prepare_all_data(self):
        """Підготовка даних з індикаторами для всіх криптовалют."""
        processed = {}
        for symbol, df in self.data.items():
            processed[symbol] = self.add_technical_indicators(df)
            print(f"  [OK] {symbol}: {len(processed[symbol])} записів з індикаторами")
        return processed

    def get_prices_dataframe(self):
        """DataFrame з цінами закриття всіх криптовалют."""
        prices = pd.DataFrame()
        for symbol, df in self.data.items():
            prices[symbol] = df['close']
        return prices.dropna()

    def get_returns_dataframe(self):
        """DataFrame з дохідностями всіх криптовалют."""
        return self.get_prices_dataframe().pct_change().dropna()

    def save_data(self, folder='data'):
        """Зберегти завантажені дані у CSV."""
        os.makedirs(folder, exist_ok=True)
        for symbol, df in self.data.items():
            path = os.path.join(folder, f'{symbol}_prices.csv')
            df.to_csv(path)
            print(f"  [OK] Збережено: {path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  ЗБІР ДАНИХ КРИПТОВАЛЮТ")
    print("=" * 60)
    collector = DataCollector()
    collector.fetch_prices()
    collector.save_data()
    processed = collector.prepare_all_data()
    prices = collector.get_prices_dataframe()
    returns = collector.get_returns_dataframe()
    print(f"\nРозмір даних цін: {prices.shape}")
    print(f"Розмір даних дохідностей: {returns.shape}")
    print(f"\nСтатистика денних дохідностей (%):")
    print((returns.describe() * 100).round(2))
