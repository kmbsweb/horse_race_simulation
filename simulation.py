import pandas as pd
import numpy as np

# 1. データの読み込み
file_path = '/Users/user/dev/projects/2026_Satsuki/Horses.csv'
df = pd.read_csv(file_path) 

def run_monte_carlo(df, iterations=1000000):
    # 平均値（μ）の算出：能力値 × 適性補正
    mu = df['Score'] * df['Alpha']
    sigma = df['Sigma']
    
    # 100万回分の全レース結果を一気にサンプリング
    # shape: (iterations, num_horses)
    samples = np.random.normal(mu.values, sigma.values, size=(iterations, len(df)))
    
    # 各試行での1着（勝率）をカウント
    winners = np.argmax(samples, axis=1)
    win_counts = np.bincount(winners, minlength=len(df))
    
    # 各試行での3着以内（複勝率）をカウント
    top3_mask = np.argpartition(samples, -3, axis=1)[:, -3:]
    top3_counts = np.bincount(top3_mask.ravel(), minlength=len(df))
    
    # 指標の計算
    df['Win_Rate'] = win_counts / iterations
    df['Top3_Rate'] = top3_counts / iterations
    
    # 期待値 (EV) = 計算上の勝率 * 現在のオッズ
    df['EV_Win'] = df['Win_Rate'] * df['Odds']
    
    return df

# シミュレーション実行
results = run_monte_carlo(df)

# 結果の表示（期待値が高い順）
print("--- 期待値（EV）ランキング ---")
print(results[['Name', 'Odds', 'Win_Rate', 'Top3_Rate', 'EV_Win']].sort_values(by='EV_Win', ascending=False))