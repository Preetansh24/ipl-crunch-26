import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12

df = pd.read_csv('ipl_data.csv', low_memory=False)
df['season'] = df['season'].astype(str).str.split('/').str[0].astype(int)
df = df[df['over'] < 20].copy()

match_cols = ['match_id', 'winner']
match_df = df[match_cols].drop_duplicates(subset=['match_id'], keep='first').copy()
match_df = match_df.dropna(subset=['winner']).copy()

# Filter death overs (over 15, 16, 17, 18, 19 -> 16th to 20th over)
death_df = df[df['over'] >= 15].copy()

# Add target variables per ball
death_df['bowling_team'] = np.where(death_df['batting_team'] == death_df['team1'], death_df['team2'], death_df['team1'])
death_df['extras_wides'] = death_df['extras_wides'].fillna(0)
death_df['extras_noballs'] = death_df['extras_noballs'].fillna(0)
death_df['death_extras_ball'] = death_df['extras_wides'] + death_df['extras_noballs']

# For economy: balls bowled (legal balls = no wides, no no-balls)
# wait, economy denominator is legal balls.
death_df['is_legal_ball'] = ((death_df['extras_wides'] == 0) & (death_df['extras_noballs'] == 0)).astype(int)
death_df['runs_conceded'] = death_df['runs_total'] - death_df['extras_byes'].fillna(0) - death_df['extras_legbyes'].fillna(0)

# Group by match_id and innings
grouped = death_df.groupby(['match_id', 'innings', 'bowling_team']).agg(
    death_extras=('death_extras_ball', 'sum'),
    runs_conceded=('runs_conceded', 'sum'),
    legal_balls=('is_legal_ball', 'sum')
).reset_index()

# Join with winner
grouped = grouped.merge(match_df, on='match_id', how='inner')
grouped['bowling_team_won'] = (grouped['bowling_team'] == grouped['winner']).astype(int)

# Filter out innings with zero legal balls to avoid division by zero
grouped = grouped[grouped['legal_balls'] > 0]

# Calculate death economy
grouped['death_economy'] = grouped['runs_conceded'] / (grouped['legal_balls'] / 6)

print("STEP 1: Averages")
won_group = grouped[grouped['bowling_team_won'] == 1]
lost_group = grouped[grouped['bowling_team_won'] == 0]

print(f"Avg death extras (WON): {won_group['death_extras'].mean():.2f}")
print(f"Avg death extras (LOST): {lost_group['death_extras'].mean():.2f}")
print(f"Delta extras: {won_group['death_extras'].mean() - lost_group['death_extras'].mean():.2f}")

print(f"Avg death economy (WON): {won_group['death_economy'].mean():.2f}")
print(f"Avg death economy (LOST): {lost_group['death_economy'].mean():.2f}")
print(f"Delta economy: {won_group['death_economy'].mean() - lost_group['death_economy'].mean():.2f}")

print("\\nSTEP 2: Correlation Analysis")
r_ext, p_ext = stats.pointbiserialr(grouped['death_extras'], grouped['bowling_team_won'])
r_eco, p_eco = stats.pointbiserialr(grouped['death_economy'], grouped['bowling_team_won'])

print(f"Death Extras r={r_ext:.4f} p={p_ext:.2e}")
print(f"Death Economy r={r_eco:.4f} p={p_eco:.2e}")

print("\\nSTEP 3: Threshold Discovery")
def get_bucket(x):
    if x <= 2: return '0-2'
    elif x <= 5: return '3-5'
    elif x <= 8: return '6-8'
    else: return '9+'

grouped['extras_bucket'] = grouped['death_extras'].apply(get_bucket)
bucket_stats = grouped.groupby('extras_bucket').agg(
    matches=('match_id', 'count'),
    wins=('bowling_team_won', 'sum')
).reset_index()
bucket_stats['win_rate'] = (bucket_stats['wins'] / bucket_stats['matches']) * 100
print(bucket_stats)

print("\\nSTEP 4: Team-Level")
team_stats = grouped.groupby('bowling_team').agg(
    matches=('match_id', 'count'),
    avg_death_extras=('death_extras', 'mean'),
    avg_death_economy=('death_economy', 'mean'),
    wins=('bowling_team_won', 'sum')
).reset_index()
team_stats['win_rate'] = (team_stats['wins'] / team_stats['matches']) * 100
team_stats = team_stats[team_stats['matches'] >= 30] # filter out teams with very few matches
team_stats = team_stats.sort_values('avg_death_extras', ascending=False)
print(team_stats[['bowling_team', 'avg_death_extras', 'avg_death_economy', 'win_rate']])
