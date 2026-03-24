"""
Головний файл проєкту.
Запускає збір даних, навчання моделей, оптимізацію портфеля та зберігає графіки.

Запуск: python main.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data_collector import DataCollector
from ml_engine import MLEngine
from portfolio_optimizer import PortfolioOptimizer

# Папка для графіків
os.makedirs('screenshots', exist_ok=True)
os.makedirs('data', exist_ok=True)

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12


def main():
    print("=" * 60)
    print("  СИСТЕМА УПРАВЛІННЯ КРИПТОВАЛЮТНИМИ ПОРТФЕЛЯМИ")
    print("  з використанням машинного навчання")
    print("=" * 60)

    # ==================== 1. ЗБІР ДАНИХ ====================
    print("\n[1/5] Збір даних...")
    collector = DataCollector(symbols=['BTC', 'ETH', 'BNB', 'SOL', 'ADA'], period_days=730)
    collector.fetch_prices()
    collector.save_data('data')

    prices = collector.get_prices_dataframe()
    returns = collector.get_returns_dataframe()
    processed = collector.prepare_all_data()

    # Графік 1: Ціни криптовалют
    fig, ax = plt.subplots(figsize=(14, 7))
    for symbol in prices.columns:
        norm = prices[symbol] / prices[symbol].iloc[0] * 100
        ax.plot(norm, label=symbol, linewidth=1.5)
    ax.set_title('Нормалізована динаміка цін криптовалют (базис = 100)')
    ax.set_xlabel('Дата')
    ax.set_ylabel('Нормалізована ціна')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('screenshots/01_prices.png', dpi=150)
    plt.close()
    print("  -> screenshots/01_prices.png")

    # ==================== 2. НАВЧАННЯ МОДЕЛЕЙ (BTC) ====================
    print("\n[2/5] Навчання ML-моделей для BTC...")
    btc_data = processed['BTC']
    engine = MLEngine(lookback=60)

    engine.train_lstm(btc_data['close'])
    engine.train_random_forest(btc_data)
    engine.train_xgboost(btc_data)

    # Таблиця порівняння
    comparison = engine.get_comparison_table()
    print("\n  Порівняння моделей:")
    print(comparison.to_string(index=False))
    comparison.to_csv('data/model_comparison.csv', index=False)

    # Графік 2: Прогнози LSTM
    lstm_res = engine.results['lstm']
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(lstm_res['actual'], label='Реальна ціна', linewidth=1.5, color='#2196F3')
    ax.plot(lstm_res['predictions'], label='Прогноз LSTM', linewidth=1.5, color='#FF5722', linestyle='--')
    ax.set_title('LSTM: прогноз ціни BTC (тестова вибірка)')
    ax.set_xlabel('Індекс (дні)')
    ax.set_ylabel('Ціна (USD)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('screenshots/02_lstm_predictions.png', dpi=150)
    plt.close()
    print("  -> screenshots/02_lstm_predictions.png")

    # Графік 3: Прогнози всіх моделей
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    model_names = {'lstm': 'LSTM', 'rf': 'Випадковий ліс', 'xgb': 'XGBoost'}
    colors = {'lstm': '#FF5722', 'rf': '#4CAF50', 'xgb': '#9C27B0'}
    for i, (key, name) in enumerate(model_names.items()):
        res = engine.results[key]
        axes[i].plot(res['actual'], label='Реальна', linewidth=1, color='#2196F3')
        axes[i].plot(res['predictions'], label=f'Прогноз', linewidth=1, color=colors[key], linestyle='--')
        axes[i].set_title(f'{name} (R² = {res["metrics"]["r2"]:.4f})')
        axes[i].legend(fontsize=9)
        axes[i].grid(True, alpha=0.3)
    plt.suptitle('Порівняння прогнозів трьох моделей (BTC)', fontsize=14)
    plt.tight_layout()
    plt.savefig('screenshots/03_all_models_comparison.png', dpi=150)
    plt.close()
    print("  -> screenshots/03_all_models_comparison.png")

    # Графік 4: Метрики порівняння
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics_to_plot = ['RMSE', 'MAE', 'R²']
    for i, metric in enumerate(metrics_to_plot):
        values = comparison[metric].values
        bars = axes[i].bar(comparison['Модель'], values, color=['#FF5722', '#4CAF50', '#9C27B0'])
        axes[i].set_title(metric)
        axes[i].grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f'{val}', ha='center', va='bottom', fontsize=10)
    plt.suptitle('Порівняння метрик якості моделей', fontsize=14)
    plt.tight_layout()
    plt.savefig('screenshots/04_metrics_comparison.png', dpi=150)
    plt.close()
    print("  -> screenshots/04_metrics_comparison.png")

    # Графік 5: Історія навчання LSTM
    if 'history' in lstm_res:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(lstm_res['history']['loss'], label='Навчальна вибірка', linewidth=1.5)
        ax.plot(lstm_res['history']['val_loss'], label='Валідаційна вибірка', linewidth=1.5)
        ax.set_title('Історія навчання LSTM (функція втрат)')
        ax.set_xlabel('Епоха')
        ax.set_ylabel('MSE')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('screenshots/05_lstm_training_history.png', dpi=150)
        plt.close()
        print("  -> screenshots/05_lstm_training_history.png")

    # ==================== 3. ОПТИМІЗАЦІЯ ПОРТФЕЛЯ ====================
    print("\n[3/5] Оптимізація портфеля за Марковіцем...")
    optimizer = PortfolioOptimizer(returns)

    optimal = optimizer.optimize_max_sharpe()
    min_vol = optimizer.optimize_min_volatility()
    equal = optimizer.equal_weight_portfolio()

    print(f"\n  Оптимальний портфель (макс. Шарп):")
    for asset, w in optimal['weights'].items():
        if w > 0.01:
            print(f"    {asset}: {w*100:.1f}%")
    print(f"    Дохідність: {optimal['return']*100:.1f}%")
    print(f"    Ризик: {optimal['volatility']*100:.1f}%")
    print(f"    Шарп: {optimal['sharpe']:.3f}")

    allocation = optimizer.get_allocation_summary()
    print(f"\n  Зведена таблиця:")
    print(allocation.to_string(index=False))
    allocation.to_csv('data/portfolio_allocation.csv', index=False)

    # Графік 6: Ефективна границя
    frontier = optimizer.efficient_frontier(n_points=80)
    random_ports = optimizer.random_portfolios(n=3000)

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(random_ports['volatilities'], random_ports['returns'],
                        c=random_ports['sharpes'], cmap='viridis', alpha=0.3, s=10)
    ax.plot(frontier['volatilities'], frontier['returns'],
            'r-', linewidth=2.5, label='Ефективна границя')
    ax.scatter(optimal['volatility'], optimal['return'],
              marker='*', s=300, c='red', zorder=5, label=f'Макс. Шарп ({optimal["sharpe"]:.2f})')
    ax.scatter(min_vol['volatility'], min_vol['return'],
              marker='D', s=150, c='blue', zorder=5, label=f'Мін. ризик')
    ax.scatter(equal['volatility'], equal['return'],
              marker='s', s=150, c='green', zorder=5, label=f'Рівномірний')
    ax.set_title('Ефективна границя Марковіца')
    ax.set_xlabel('Ризик (волатильність)')
    ax.set_ylabel('Очікувана дохідність')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, label='Коефіцієнт Шарпа')
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    plt.tight_layout()
    plt.savefig('screenshots/06_efficient_frontier.png', dpi=150)
    plt.close()
    print("  -> screenshots/06_efficient_frontier.png")

    # Графік 7: Розподіл активів (пиріжкова діаграма)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    strategies = [
        ('Оптимальний\n(макс. Шарп)', optimal),
        ('Мінімальний ризик', min_vol),
        ('Рівномірний', equal)
    ]
    for i, (title, port) in enumerate(strategies):
        weights = [v for v in port['weights'].values()]
        labels = [f"{k}\n{v*100:.1f}%" for k, v in port['weights'].items() if v > 0.01]
        sizes = [v for v in port['weights'].values() if v > 0.01]
        axes[i].pie(sizes, labels=labels, autopct='', startangle=90)
        axes[i].set_title(f"{title}\nДохід: {port['return']*100:.1f}% | Ризик: {port['volatility']*100:.1f}%")
    plt.suptitle('Розподіл активів у портфелях', fontsize=14)
    plt.tight_layout()
    plt.savefig('screenshots/07_portfolio_allocation.png', dpi=150)
    plt.close()
    print("  -> screenshots/07_portfolio_allocation.png")

    # Графік 8: Кореляційна матриця
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = returns.corr()
    im = ax.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns)
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=12)
    ax.set_title('Кореляційна матриця дохідностей')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig('screenshots/08_correlation_matrix.png', dpi=150)
    plt.close()
    print("  -> screenshots/08_correlation_matrix.png")

    # ==================== 4. НАВЧАННЯ ДЛЯ ІНШИХ КРИПТОВАЛЮТ ====================
    print("\n[4/5] Навчання моделей для ETH...")
    if 'ETH' in processed:
        eth_engine = MLEngine(lookback=60)
        eth_data = processed['ETH']
        eth_engine.train_lstm(eth_data['close'])
        eth_engine.train_random_forest(eth_data)
        eth_engine.train_xgboost(eth_data)

        eth_comparison = eth_engine.get_comparison_table()
        print("\n  Порівняння моделей (ETH):")
        print(eth_comparison.to_string(index=False))

        # Графік 9: Прогноз ETH
        eth_lstm = eth_engine.results['lstm']
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(eth_lstm['actual'], label='Реальна ціна', linewidth=1.5, color='#2196F3')
        ax.plot(eth_lstm['predictions'], label='Прогноз LSTM', linewidth=1.5, color='#FF5722', linestyle='--')
        ax.set_title('LSTM: прогноз ціни ETH (тестова вибірка)')
        ax.set_xlabel('Індекс (дні)')
        ax.set_ylabel('Ціна (USD)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('screenshots/09_eth_lstm_predictions.png', dpi=150)
        plt.close()
        print("  -> screenshots/09_eth_lstm_predictions.png")

    # ==================== 5. ПІДСУМОК ====================
    print("\n[5/5] Збереження результатів...")
    print("\n" + "=" * 60)
    print("  ГОТОВО!")
    print("=" * 60)
    print(f"\n  Графіки збережено у папці: screenshots/")
    print(f"  Дані збережено у папці: data/")
    print(f"\n  Файли:")
    for f in sorted(os.listdir('screenshots')):
        print(f"    screenshots/{f}")
    for f in sorted(os.listdir('data')):
        print(f"    data/{f}")


if __name__ == "__main__":
    main()
