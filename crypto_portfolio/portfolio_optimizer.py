"""
Модуль оптимізації портфеля за теорією Марковіца.
Розраховує оптимальний розподіл активів та будує ефективну границю.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


class PortfolioOptimizer:
    """Оптимізація портфеля за теорією Марковіца."""

    def __init__(self, returns_df, risk_free_rate=0.02):
        self.returns = returns_df
        self.risk_free_rate = risk_free_rate / 252
        self.n_assets = len(returns_df.columns)
        self.asset_names = list(returns_df.columns)
        self.mean_returns = returns_df.mean()
        self.cov_matrix = returns_df.cov()

    def portfolio_performance(self, weights):
        """Дохідність, ризик та коефіцієнт Шарпа портфеля."""
        ret = np.dot(weights, self.mean_returns) * 252
        vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix * 252, weights)))
        sharpe = (ret - self.risk_free_rate * 252) / (vol + 1e-10)
        return ret, vol, sharpe

    def _neg_sharpe(self, weights):
        _, _, sharpe = self.portfolio_performance(weights)
        return -sharpe

    def _portfolio_volatility(self, weights):
        return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix * 252, weights)))

    def optimize_max_sharpe(self):
        """Портфель з максимальним коефіцієнтом Шарпа."""
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        init = np.array([1.0 / self.n_assets] * self.n_assets)

        result = minimize(self._neg_sharpe, init, method='SLSQP',
                         bounds=bounds, constraints=constraints)

        ret, vol, sharpe = self.portfolio_performance(result.x)
        return {
            'weights': dict(zip(self.asset_names, np.round(result.x, 4))),
            'return': ret, 'volatility': vol, 'sharpe': sharpe
        }

    def optimize_min_volatility(self):
        """Портфель з мінімальним ризиком."""
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        init = np.array([1.0 / self.n_assets] * self.n_assets)

        result = minimize(self._portfolio_volatility, init, method='SLSQP',
                         bounds=bounds, constraints=constraints)

        ret, vol, sharpe = self.portfolio_performance(result.x)
        return {
            'weights': dict(zip(self.asset_names, np.round(result.x, 4))),
            'return': ret, 'volatility': vol, 'sharpe': sharpe
        }

    def equal_weight_portfolio(self):
        """Портфель з рівними вагами (базова стратегія)."""
        weights = np.array([1.0 / self.n_assets] * self.n_assets)
        ret, vol, sharpe = self.portfolio_performance(weights)
        return {
            'weights': dict(zip(self.asset_names, np.round(weights, 4))),
            'return': ret, 'volatility': vol, 'sharpe': sharpe
        }

    def efficient_frontier(self, n_points=100):
        """Побудова ефективної границі."""
        min_port = self.optimize_min_volatility()
        max_port = self.optimize_max_sharpe()

        targets = np.linspace(min_port['return'] * 0.8, max_port['return'] * 1.3, n_points)
        frontier_ret, frontier_vol = [], []

        for target in targets:
            constraints = (
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x, t=target: np.dot(x, self.mean_returns) * 252 - t}
            )
            bounds = tuple((0, 1) for _ in range(self.n_assets))
            init = np.array([1.0 / self.n_assets] * self.n_assets)

            try:
                result = minimize(self._portfolio_volatility, init,
                                 method='SLSQP', bounds=bounds, constraints=constraints)
                if result.success:
                    ret, vol, _ = self.portfolio_performance(result.x)
                    frontier_ret.append(ret)
                    frontier_vol.append(vol)
            except:
                continue

        return {'returns': frontier_ret, 'volatilities': frontier_vol}

    def random_portfolios(self, n=5000):
        """Генерація випадкових портфелів для візуалізації."""
        results = {'returns': [], 'volatilities': [], 'sharpes': []}
        for _ in range(n):
            w = np.random.random(self.n_assets)
            w /= np.sum(w)
            ret, vol, sharpe = self.portfolio_performance(w)
            results['returns'].append(ret)
            results['volatilities'].append(vol)
            results['sharpes'].append(sharpe)
        return results

    def get_allocation_summary(self):
        """Зведена таблиця розподілу активів."""
        optimal = self.optimize_max_sharpe()
        equal = self.equal_weight_portfolio()
        min_vol = self.optimize_min_volatility()

        rows = []
        for asset in self.asset_names:
            rows.append({
                'Актив': asset,
                'Оптимальний (%)': round(optimal['weights'][asset] * 100, 1),
                'Рівномірний (%)': round(equal['weights'][asset] * 100, 1),
                'Мін. ризик (%)': round(min_vol['weights'][asset] * 100, 1),
            })

        summary = pd.DataFrame(rows)
        # Додати підсумки
        perf = pd.DataFrame([
            {'Актив': '--- Дохідність ---',
             'Оптимальний (%)': f"{optimal['return']*100:.1f}%",
             'Рівномірний (%)': f"{equal['return']*100:.1f}%",
             'Мін. ризик (%)': f"{min_vol['return']*100:.1f}%"},
            {'Актив': '--- Ризик ---',
             'Оптимальний (%)': f"{optimal['volatility']*100:.1f}%",
             'Рівномірний (%)': f"{equal['volatility']*100:.1f}%",
             'Мін. ризик (%)': f"{min_vol['volatility']*100:.1f}%"},
            {'Актив': '--- Шарп ---',
             'Оптимальний (%)': f"{optimal['sharpe']:.3f}",
             'Рівномірний (%)': f"{equal['sharpe']:.3f}",
             'Мін. ризик (%)': f"{min_vol['sharpe']:.3f}"},
        ])
        return pd.concat([summary, perf], ignore_index=True)
