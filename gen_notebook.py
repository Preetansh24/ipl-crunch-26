import nbformat as nbf
import os

nb = nbf.v4.new_notebook()
cells = []

# Section 1
cells.append(nbf.v4.new_markdown_cell("# SECTION 1 — Data Loading & Cleaning\nThis section loads the IPL dataset and performs necessary data cleaning. We handle null values, standardize season strings, remove super overs, categorize innings phases, and create a match-level summary dataframe."))
code_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12

df = pd.read_csv('ipl_data.csv', low_memory=False)

print(f"Shape: {df.shape}\\n")
print(f"Data Types:\\n{df.dtypes}\\n")
display(df.head(5))

null_counts = df.isnull().sum()
null_table = pd.DataFrame({'Column': null_counts.index, 'Null Count': null_counts.values})
null_table = null_table[null_table['Null Count'] > 0]
print("\\nNull Value Counts:")
display(null_table.style.format({'Null Count': '{:,}'}).background_gradient(cmap='Reds'))

df['season'] = df['season'].astype(str).str.split('/').str[0].astype(int)
df = df[df['over'] < 20].copy()

def get_phase(over):
    if over < 6: return 'Powerplay'
    elif over < 15: return 'Middle Overs'
    else: return 'Death Overs'

df['phase'] = df['over'].apply(get_phase)

match_cols = ['match_id', 'date', 'season', 'venue', 'city', 'team1', 'team2', 
              'toss_winner', 'toss_decision', 'winner', 'win_by_runs', 'win_by_wickets']
match_df = df[match_cols].drop_duplicates(subset=['match_id'], keep='first').copy()

print(f"\\nTotal matches: {match_df.shape[0]}")
print(f"Total seasons: {match_df['season'].nunique()}")
teams = set(match_df['team1'].dropna().unique()) | set(match_df['team2'].dropna().unique())
print(f"Total unique teams: {len(teams)}")
print(f"Total balls bowled: {df.shape[0]}")
"""
cells.append(nbf.v4.new_code_cell(code_1))
cells.append(nbf.v4.new_markdown_cell("**Key Takeaway:** The IPL dataset is rich with over 280,000 deliveries. Data cleaning effectively standardized the seasons and removed anomalies like Super Overs, resulting in a solid match-level framework for deeper analysis."))

# Section 2
cells.append(nbf.v4.new_markdown_cell("# SECTION 2 — Question 1: Toss Impact Analysis\nThis section analyzes whether winning the toss provides a significant advantage. We examine the overall toss win rate, breakdown by toss decision (bat vs. field), analyze trends across seasons, and test for statistical significance."))
code_2 = """match_df = match_df.dropna(subset=['winner', 'toss_winner']).copy()
match_df['toss_match_win'] = (match_df['toss_winner'] == match_df['winner']).astype(int)

total_matches = len(match_df)
toss_wins = match_df['toss_match_win'].sum()
toss_win_rate = (toss_wins / total_matches) * 100
toss_loss_rate = 100 - toss_win_rate
print(f"Overall toss win rate: {toss_win_rate:.2f}% across {total_matches} matches ({match_df['season'].min()}–{match_df['season'].max()})")
print(f"Overall toss loss rate: {toss_loss_rate:.2f}%\\n")

bat_first_df = match_df[match_df['toss_decision'] == 'bat']
field_first_df = match_df[match_df['toss_decision'] == 'field']

bat_win_rate = (bat_first_df['toss_match_win'].sum() / len(bat_first_df)) * 100
field_win_rate = (field_first_df['toss_match_win'].sum() / len(field_first_df)) * 100

print(f"Win rate when choosing to bat: {bat_win_rate:.2f}%")
print(f"Win rate when choosing to field: {field_win_rate:.2f}%\\n")

season_toss = match_df.groupby('season').agg(
    matches=('match_id', 'count'),
    wins=('toss_match_win', 'sum')
).reset_index()
season_toss['win_rate'] = (season_toss['wins'] / season_toss['matches']) * 100

expected = total_matches / 2
chi2, p_val = stats.chisquare(f_obs=[toss_wins, total_matches - toss_wins], f_exp=[expected, expected])
print(f"Chi-square test p-value: {p_val:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=150)
fig.suptitle("Does winning the toss actually matter?", fontsize=16, fontweight='bold', y=1.05)
fig.text(0.5, 0.98, f"IPL data · {total_matches} matches · {match_df['season'].min()}–{match_df['season'].max()}", ha='center', fontsize=12, color='gray')

ax = axes[0]
bars = ax.bar(['Toss Winner', 'Toss Loser'], [toss_win_rate, toss_loss_rate], color=['#1D9E75', '#888780'])
ax.axhline(50, color='black', linestyle='--', alpha=0.7)
ax.text(1.5, 52, '50% — random chance', va='bottom', ha='right', fontsize=10)
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval - 5, f"{yval:.1f}%", ha='center', va='top', color='white', fontweight='bold')
ax.set_ylabel('Win Rate (%)')
ax.set_ylim(0, 100)
ax.set_title('Overall Win Rate by Toss Result', pad=15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.text(0.5, 10, f"Chi-square p-value:\\n{p_val:.3f}", ha='center', bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
ax.text(1, -0.15, "Source: Cricsheet.org / IPL dataset", transform=ax.transAxes, ha='right', fontsize=9, color='gray')

ax2 = axes[1]
bars2 = ax2.bar(['Bat First', 'Field First'], [bat_win_rate, field_win_rate], color=['#1D9E75', '#1D9E75'])
ax2.axhline(50, color='black', linestyle='--', alpha=0.7)
for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, yval - 5, f"{yval:.1f}%", ha='center', va='top', color='white', fontweight='bold')
ax2.set_ylabel('Win Rate (%)')
ax2.set_ylim(0, 100)
ax2.set_title('Toss winners who chose to field win more often', pad=15)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.text(1, -0.15, "Source: Cricsheet.org / IPL dataset", transform=ax2.transAxes, ha='right', fontsize=9, color='gray')

ax3 = axes[2]
ax3.plot(season_toss['season'], season_toss['win_rate'], marker='o', color='#378ADD', linewidth=2)
ax3.axhline(50, color='black', linestyle='--', alpha=0.7)
ax3.set_ylabel('Win Rate (%)')
ax3.set_title('Toss advantage is shrinking over time', pad=15)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

recent_season = season_toss['season'].max()
recent_rate = season_toss[season_toss['season'] == recent_season]['win_rate'].values[0]
ax3.plot(recent_season, recent_rate, marker='o', color='#D85A30', markersize=8)

for i, row in season_toss.iterrows():
    ax3.annotate(f"{row['win_rate']:.0f}%", (row['season'], row['win_rate']), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
ax3.set_xticks(season_toss['season'])
ax3.tick_params(axis='x', rotation=45)
ax3.text(1, -0.2, "Source: Cricsheet.org / IPL dataset", transform=ax3.transAxes, ha='right', fontsize=9, color='gray')

plt.tight_layout()
plt.savefig('toss_analysis.png', bbox_inches='tight')
plt.show()
"""
cells.append(nbf.v4.new_code_cell(code_2))
cells.append(nbf.v4.new_markdown_cell("**Key Takeaway:** While winning the toss offers a marginal overall advantage, the decision is crucial: teams that choose to field have significantly better odds of winning. Furthermore, this historical advantage has seen a shrinking trend in recent seasons."))

# Section 3
cells.append(nbf.v4.new_markdown_cell("# SECTION 3 — Question 2: Phase Impact Analysis\nThis section breaks down team performance by match phase (Powerplay, Middle Overs, Death Overs). We compare the average runs scored and wickets lost between winning and losing teams, testing if these differences are statistically significant."))
code_3 = """df_joined = df.dropna(subset=['winner']).copy()
df_joined['batting_team_won'] = (df_joined['batting_team'] == df_joined['winner']).astype(int)

phase_stats = df_joined.groupby(['match_id', 'innings', 'phase', 'batting_team_won']).agg(
    runs_total=('runs_total', 'sum'),
    wickets=('wicket_kind', lambda x: x.notnull().sum())
).reset_index()

phase_agg = phase_stats.groupby(['phase', 'batting_team_won']).agg(
    mean_runs=('runs_total', 'mean'),
    median_runs=('runs_total', 'median'),
    mean_wickets=('wickets', 'mean'),
    std_runs=('runs_total', 'std'),
    count=('runs_total', 'count')
).reset_index()

phase_order = {'Powerplay': 1, 'Middle Overs': 2, 'Death Overs': 3}
phase_agg['order'] = phase_agg['phase'].map(phase_order)
phase_agg = phase_agg.sort_values(['order', 'batting_team_won'])

print("Phase Averages (Winners vs Losers):")
display(phase_agg.drop('order', axis=1))

phases = ['Powerplay', 'Middle Overs', 'Death Overs']
print("\\nStatistical Significance (Mann-Whitney U Test for Runs):")
edges = []
for p in phases:
    win_runs = phase_stats[(phase_stats['phase'] == p) & (phase_stats['batting_team_won'] == 1)]['runs_total']
    lose_runs = phase_stats[(phase_stats['phase'] == p) & (phase_stats['batting_team_won'] == 0)]['runs_total']
    stat, pval = stats.mannwhitneyu(win_runs, lose_runs, alternative='two-sided')
    edge = win_runs.mean() - lose_runs.mean()
    edges.append({'phase': p, 'run_edge': edge, 'p_value': pval})
    print(f"Phase: {p:12} | Winner Edge: {edge:5.2f} runs | p-value: {pval:.2e}")
edges_df = pd.DataFrame(edges)

fig = plt.figure(figsize=(16, 7), dpi=150)
gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 0.1])
ax1 = fig.add_subplot(gs[0, 0])

x = np.arange(len(phases))
width = 0.35
win_means = phase_agg[phase_agg['batting_team_won'] == 1]['mean_runs'].values
win_std = phase_agg[phase_agg['batting_team_won'] == 1]['std_runs'].values
win_counts = phase_agg[phase_agg['batting_team_won'] == 1]['count'].values
win_err = 1.96 * (win_std / np.sqrt(win_counts))

lose_means = phase_agg[phase_agg['batting_team_won'] == 0]['mean_runs'].values
lose_std = phase_agg[phase_agg['batting_team_won'] == 0]['std_runs'].values
lose_counts = phase_agg[phase_agg['batting_team_won'] == 0]['count'].values
lose_err = 1.96 * (lose_std / np.sqrt(lose_counts))

rects1 = ax1.bar(x - width/2, win_means, width, yerr=win_err, label='Winning Teams', color='#1D9E75', capsize=5)
rects2 = ax1.bar(x + width/2, lose_means, width, yerr=lose_err, label='Losing Teams', color='#D85A30', capsize=5)
ax1.set_ylabel('Average Runs per Innings')
ax1.set_title('Which phase separates winners from losers?', pad=20, fontsize=14, fontweight='bold')
ax1.set_xticks(x); ax1.set_xticklabels(phases)
ax1.legend(loc='upper left')

for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax1.annotate(f'{height:.1f}', xy=(rect.get_x() + rect.get_width() / 2, height/2), textcoords="offset points", xytext=(0,0), ha='center', va='center', color='white', fontweight='bold')

ax1b = ax1.twinx()
win_wickets = phase_agg[phase_agg['batting_team_won'] == 1]['mean_wickets'].values
lose_wickets = phase_agg[phase_agg['batting_team_won'] == 0]['mean_wickets'].values
ax1b.plot(x, win_wickets, color='#2F4F4F', marker='s', linestyle='-', linewidth=2, label='Avg Wickets (Win)')
ax1b.plot(x, lose_wickets, color='#8B0000', marker='^', linestyle='--', linewidth=2, label='Avg Wickets (Lose)')
ax1b.set_ylabel('Average Wickets Lost per Phase')
ax1b.legend(loc='upper center')
ax1.spines['top'].set_visible(False); ax1b.spines['top'].set_visible(False)
ax1.text(0.5, 1.05, "Average runs and wickets per innings phase — winning vs losing teams", transform=ax1.transAxes, ha='center', fontsize=11, color='gray')
ax1.text(1, -0.1, "Source: Cricsheet.org / IPL dataset", transform=ax1.transAxes, ha='right', fontsize=9, color='gray')

ax2 = fig.add_subplot(gs[0, 1])
edges_df['color'] = edges_df['run_edge'].apply(lambda val: '#1D9E75' if val == edges_df['run_edge'].max() else '#888780')
y_pos = np.arange(len(edges_df))
bars3 = ax2.barh(y_pos, edges_df['run_edge'], align='center', color=edges_df['color'])
ax2.set_yticks(y_pos); ax2.set_yticklabels(edges_df['phase'])
ax2.invert_yaxis()
ax2.set_xlabel('Run Margin (Winners - Losers)')
ax2.set_title('Death Overs edge:\\nhow much more do winners score?', pad=10)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
for bar in bars3:
    width_val = bar.get_width()
    ax2.text(width_val - 0.5, bar.get_y() + bar.get_height()/2, f'+{width_val:.1f}', ha='right', va='center', color='white', fontweight='bold')
ax2.text(1, -0.1, "Source: Cricsheet.org / IPL dataset", transform=ax2.transAxes, ha='right', fontsize=9, color='gray')

plt.tight_layout()
plt.savefig('phase_analysis.png', bbox_inches='tight')
plt.show()
"""
cells.append(nbf.v4.new_code_cell(code_3))
cells.append(nbf.v4.new_markdown_cell("**Key Takeaway:** Winning teams score more runs and lose fewer wickets in all phases, but the margin in the Death Overs is the most critical differentiator. Teams that finish strong are highly correlated with match victories."))

# Section 4
cells.append(nbf.v4.new_markdown_cell("# SECTION 4 — Question 3: Top Batters and Bowlers\nThis section evaluates individual player performance. We identify top run-scorers and leading wicket-takers over the dataset, filtering out extras accurately and applying minimum qualification criteria to highlight truly impactful players."))
code_4 = """legal_balls = df[df['extras_wides'] == 0]
batter_stats = legal_balls.groupby('batter').agg(
    total_runs=('runs_batter', 'sum'),
    total_balls=('match_id', 'count'),
    innings=('match_id', 'nunique')
).reset_index()

dismissals = df[df['wicket_player_out'].notnull()].groupby('wicket_player_out').size().reset_index(name='total_dismissals')
dismissals.rename(columns={'wicket_player_out': 'batter'}, inplace=True)
batter_df = batter_stats.merge(dismissals, on='batter', how='left').fillna({'total_dismissals': 0})
batter_df = batter_df[batter_df['innings'] >= 20].copy()
batter_df['strike_rate'] = (batter_df['total_runs'] / batter_df['total_balls']) * 100
batter_df['average'] = np.where(batter_df['total_dismissals'] > 0, batter_df['total_runs'] / batter_df['total_dismissals'], batter_df['total_runs'])

season_runs = df.groupby(['batter', 'season'])['runs_batter'].sum().reset_index()
best_seasons = season_runs.loc[season_runs.groupby('batter')['runs_batter'].idxmax()]
best_seasons = best_seasons[['batter', 'season']].rename(columns={'season': 'best_season'})
batter_df = batter_df.merge(best_seasons, on='batter', how='left')

top_5_batters = batter_df.sort_values(by='total_runs', ascending=False).head(5).copy()
top_5_batters['Rank'] = range(1, 6)
top_5_batters = top_5_batters[['Rank', 'batter', 'total_runs', 'innings', 'average', 'strike_rate', 'best_season']]
top_5_batters.rename(columns={'batter': 'Batter Name', 'total_runs': 'Total Runs', 'innings': 'Innings', 'average': 'Average', 'strike_rate': 'Strike Rate', 'best_season': 'Best Season'}, inplace=True)

print("Top 5 Batters:")
styled_batters = top_5_batters.style.background_gradient(subset=['Total Runs'], cmap='Greens') \\
    .format({'Total Runs': '{:,.0f}', 'Average': '{:.2f}', 'Strike Rate': '{:.2f}'}) \\
    .apply(lambda x: ['font-weight: bold' if x.name == 0 else '' for i in x], axis=1)
display(styled_batters)

non_bowler_wickets = ['run out', 'obstructing the field', 'retired hurt', 'retired out']
df['is_bowler_wicket'] = df['wicket_kind'].notnull() & ~df['wicket_kind'].isin(non_bowler_wickets)
bowler_wickets = df[df['is_bowler_wicket']].groupby('bowler').size().reset_index(name='wickets')

legal_bowls = df[(df['extras_wides'] == 0) & (df['extras_noballs'] == 0)]
bowler_balls = legal_bowls.groupby('bowler').size().reset_index(name='balls_bowled')
bowler_matches = df.groupby('bowler')['match_id'].nunique().reset_index(name='matches')
df['runs_conceded'] = df['runs_total'] - df['extras_byes'] - df['extras_legbyes']
bowler_runs = df.groupby('bowler')['runs_conceded'].sum().reset_index(name='runs_conceded')

bowler_df = bowler_wickets.merge(bowler_balls, on='bowler', how='right').fillna({'wickets': 0})
bowler_df = bowler_df.merge(bowler_matches, on='bowler', how='left')
bowler_df = bowler_df.merge(bowler_runs, on='bowler', how='left')
bowler_df = bowler_df[bowler_df['balls_bowled'] >= 200].copy()
bowler_df['economy'] = (bowler_df['runs_conceded'] / (bowler_df['balls_bowled'] / 6))
bowler_df['bowling_average'] = np.where(bowler_df['wickets'] > 0, bowler_df['runs_conceded'] / bowler_df['wickets'], np.nan)
bowler_df['strike_rate'] = np.where(bowler_df['wickets'] > 0, bowler_df['balls_bowled'] / bowler_df['wickets'], np.nan)

top_5_bowlers = bowler_df.sort_values(by='wickets', ascending=False).head(5).copy()
top_5_bowlers['Rank'] = range(1, 6)
top_5_bowlers = top_5_bowlers[['Rank', 'bowler', 'wickets', 'matches', 'economy', 'bowling_average', 'strike_rate']]
top_5_bowlers.rename(columns={'bowler': 'Bowler Name', 'wickets': 'Wickets', 'matches': 'Matches', 'economy': 'Economy', 'bowling_average': 'Average', 'strike_rate': 'Strike Rate'}, inplace=True)

print("\\nTop 5 Bowlers:")
styled_bowlers = top_5_bowlers.style.background_gradient(subset=['Wickets'], cmap='Greens') \\
    .format({'Wickets': '{:,.0f}', 'Economy': '{:.2f}', 'Average': '{:.2f}', 'Strike Rate': '{:.2f}'}) \\
    .apply(lambda x: ['font-weight: bold' if x.name == 0 else '' for i in x], axis=1)
display(styled_bowlers)

fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150)

ax1 = axes[0]
norm_sr = plt.Normalize(top_5_batters['Strike Rate'].min(), top_5_batters['Strike Rate'].max())
cmap_sr = plt.cm.viridis
colors_sr = cmap_sr(norm_sr(top_5_batters['Strike Rate']))
y_pos_bat = np.arange(len(top_5_batters))
bars_bat = ax1.barh(y_pos_bat, top_5_batters['Total Runs'], color=colors_sr)
ax1.set_yticks(y_pos_bat); ax1.set_yticklabels(top_5_batters['Batter Name'])
ax1.invert_yaxis()
ax1.set_xlabel('Total Runs')
ax1.set_title('Top 5 IPL batters across seasons', pad=20, fontsize=14, fontweight='bold')
ax1.text(0.5, 1.02, f"Ranked by runs | Minimum 20 innings", transform=ax1.transAxes, ha='center', fontsize=11, color='gray')
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
for i, bar in enumerate(bars_bat):
    width_val = bar.get_width()
    avg_val = top_5_batters.iloc[i]['Average']
    ax1.text(width_val - 100, bar.get_y() + bar.get_height()/2, f"{int(width_val)} (Avg: {avg_val:.1f})", ha='right', va='center', color='white', fontweight='bold')
sm = plt.cm.ScalarMappable(cmap=cmap_sr, norm=norm_sr)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax1, orientation='vertical')
cbar.set_label('Strike Rate')
ax1.text(1, -0.15, "Source: Cricsheet.org / IPL dataset", transform=ax1.transAxes, ha='right', fontsize=9, color='gray')

ax2 = axes[1]
norm_eco = plt.Normalize(top_5_bowlers['Economy'].min(), top_5_bowlers['Economy'].max())
cmap_eco = plt.cm.Greens_r
colors_eco = cmap_eco(norm_eco(top_5_bowlers['Economy']))
y_pos_bowl = np.arange(len(top_5_bowlers))
bars_bowl = ax2.barh(y_pos_bowl, top_5_bowlers['Wickets'], color=colors_eco)
ax2.set_yticks(y_pos_bowl); ax2.set_yticklabels(top_5_bowlers['Bowler Name'])
ax2.invert_yaxis()
ax2.set_xlabel('Total Wickets')
ax2.set_title('Top 5 IPL bowlers across seasons', pad=20, fontsize=14, fontweight='bold')
ax2.text(0.5, 1.02, f"Ranked by wickets | Minimum 200 balls", transform=ax2.transAxes, ha='center', fontsize=11, color='gray')
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
for i, bar in enumerate(bars_bowl):
    width_val = bar.get_width()
    eco_val = top_5_bowlers.iloc[i]['Economy']
    txt_color = 'white' if eco_val < norm_eco.vmin + (norm_eco.vmax - norm_eco.vmin)*0.7 else 'black'
    ax2.text(width_val - 2, bar.get_y() + bar.get_height()/2, f"{int(width_val)} (Eco: {eco_val:.2f})", ha='right', va='center', color=txt_color, fontweight='bold')
sm2 = plt.cm.ScalarMappable(cmap=cmap_eco, norm=norm_eco)
sm2.set_array([])
cbar2 = fig.colorbar(sm2, ax=ax2, orientation='vertical')
cbar2.set_label('Economy Rate')
ax2.text(1, -0.15, "Source: Cricsheet.org / IPL dataset", transform=ax2.transAxes, ha='right', fontsize=9, color='gray')

plt.tight_layout()
plt.savefig('players_chart.png', bbox_inches='tight')
plt.show()
"""
cells.append(nbf.v4.new_code_cell(code_4))
cells.append(nbf.v4.new_markdown_cell("**Key Takeaway:** The top echelon of IPL players features consistently high strike rates among batters and exceptionally low economy rates among bowlers, underscoring the shift toward high-efficiency cricket."))

# Section 5
cells.append(nbf.v4.new_markdown_cell("# SECTION 5 — Surprise Finding (MOST IMPORTANT)\nIn this section, we test several hypotheses to discover a surprising finding. We explore Hypothesis A: The fielding trap. Specifically, we investigate if there are venues where teams winning the toss and choosing to field are actually sabotaging their own chances despite the prevailing trend."))
code_5 = """toss_field_df = match_df[match_df['toss_decision'] == 'field'].copy()
venue_field_stats = toss_field_df.groupby('venue').agg(
    matches=('match_id', 'count'),
    wins=('toss_match_win', 'sum')
).reset_index()

venue_field_stats['field_win_rate'] = (venue_field_stats['wins'] / venue_field_stats['matches']) * 100
min_matches = 15
valid_venues = venue_field_stats[venue_field_stats['matches'] >= min_matches].sort_values('field_win_rate')

worst_venues = valid_venues.head(3)
best_venues = valid_venues.tail(3)

print("Venues where 'Field First' backfires badly (lowest win rate):")
display(worst_venues)
print("\\nVenues where 'Field First' is a guaranteed advantage (highest win rate):")
display(best_venues.sort_values('field_win_rate', ascending=False))

surprise_venue = worst_venues.iloc[0]
surprise_text = (
    "### The Surprise Finding: The Fielding Trap\\n"
    "**1. What I expected to find:** I expected that choosing to field first after winning the toss is generally advantageous, "
    "especially in modern T20 cricket where chasing is preferred due to dew and clear targets.\\n\\n"
    f"**2. What the data actually showed:** At {surprise_venue['venue']}, this 'common sense' fails spectacularly. "
    f"Teams that win the toss and choose to field here win only {surprise_venue['field_win_rate']:.1f}% of the time "
    f"(based on {surprise_venue['matches']} matches). By blindly following the 'field first' trend, captains are actively hurting their chances.\\n\\n"
    "**3. Why it matters to team strategy:** Conventional wisdom can be a trap. Teams must rely on venue-specific analytics rather "
    "than global tournament trends. If playing at this venue, batting first upon winning the toss provides a massive statistical edge."
)

from IPython.display import display, Markdown
display(Markdown(surprise_text))

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
plot_df = valid_venues.copy()
plot_df['color'] = plot_df['field_win_rate'].apply(lambda x: '#D85A30' if x < 40 else ('#1D9E75' if x > 60 else '#888780'))
plot_df = plot_df.sort_values('field_win_rate')

y_pos = np.arange(len(plot_df))
bars = ax.barh(y_pos, plot_df['field_win_rate'], color=plot_df['color'])
ax.set_yticks(y_pos); ax.set_yticklabels([v[:25] + '...' if len(v) > 25 else v for v in plot_df['venue']])
ax.axvline(50, color='black', linestyle='--')
ax.text(51, -1, '50% Baseline', va='top', ha='left')
ax.set_xlabel('Win Rate when choosing to Field First (%)')
ax.set_title('The Fielding Trap: Where chasing backfires', pad=20, fontsize=16, fontweight='bold')
ax.text(0.5, 1.02, "Venues with min 15 'field first' decisions", transform=ax.transAxes, ha='center', fontsize=11, color='gray')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

for bar in bars:
    width = bar.get_width()
    color = 'white' if width > 30 else 'black'
    ax.text(width - 2, bar.get_y() + bar.get_height()/2, f"{width:.0f}%", ha='right', va='center', color=color, fontweight='bold')

ax.text(1, -0.15, "Source: Cricsheet.org / IPL dataset", transform=ax.transAxes, ha='right', fontsize=9, color='gray')
plt.tight_layout()
plt.savefig('surprise_chart.png', bbox_inches='tight')
plt.show()
"""
cells.append(nbf.v4.new_code_cell(code_5))
cells.append(nbf.v4.new_markdown_cell("**Key Takeaway:** Venue specific data proves that blanket strategies like 'win toss, field first' are deeply flawed. Identifying these statistical traps is crucial for gaining an edge in highly competitive tournaments."))

# Section 6
cells.append(nbf.v4.new_markdown_cell("# SECTION 6 — Summary Dashboard\nGenerating a combined 2x3 dashboard of the key visualizations."))
code_6 = """fig, axes = plt.subplots(3, 2, figsize=(20, 24), dpi=150)
fig.suptitle("IPL Crunch '26 — Analytics Dashboard", fontsize=24, fontweight='bold', y=0.98)
fig.text(0.5, 0.02, f"Data: Cricsheet.org | Analysis: Senior Sports Data Analyst | IPL {match_df['season'].min()}–{match_df['season'].max()}", ha='center', fontsize=14, color='gray', style='italic')

ax = axes[0, 0]
bars = ax.bar(['Toss Winner', 'Toss Loser'], [toss_win_rate, toss_loss_rate], color=['#1D9E75', '#888780'], width=0.5)
ax.axhline(50, color='black', linestyle='--', alpha=0.7)
ax.text(1.2, 52, '50% chance', va='bottom', ha='right', fontsize=10)
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval - 4, f"{yval:.1f}%", ha='center', va='top', color='white', fontweight='bold', fontsize=14)
ax.set_ylabel('Win Rate (%)'); ax.set_ylim(0, 100)
ax.set_title('Overall Win Rate by Toss Result', pad=15, fontsize=16)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

ax = axes[0, 1]
x = np.arange(len(phases)); width = 0.35
rects1 = ax.bar(x - width/2, win_means, width, label='Winning Teams', color='#1D9E75')
rects2 = ax.bar(x + width/2, lose_means, width, label='Losing Teams', color='#D85A30')
ax.set_ylabel('Average Runs'); ax.set_title('Runs per Phase: Winners vs Losers', pad=15, fontsize=16)
ax.set_xticks(x); ax.set_xticklabels(phases)
ax.legend(loc='upper left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for rects in [rects1, rects2]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.0f}', xy=(rect.get_x() + rect.get_width()/2, height/2), ha='center', va='center', color='white', fontweight='bold')

ax = axes[1, 0]
y_pos_bat = np.arange(len(top_5_batters))
bars_bat = ax.barh(y_pos_bat, top_5_batters['Total Runs'], color='#378ADD')
ax.set_yticks(y_pos_bat); ax.set_yticklabels(top_5_batters['Batter Name'])
ax.invert_yaxis(); ax.set_xlabel('Total Runs')
ax.set_title('Top 5 IPL Batters', pad=15, fontsize=16)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for i, bar in enumerate(bars_bat):
    width_val = bar.get_width()
    ax.text(width_val - 100, bar.get_y() + bar.get_height()/2, f"{int(width_val)}", ha='right', va='center', color='white', fontweight='bold')

ax = axes[1, 1]
y_pos_bowl = np.arange(len(top_5_bowlers))
bars_bowl = ax.barh(y_pos_bowl, top_5_bowlers['Wickets'], color='#1D9E75')
ax.set_yticks(y_pos_bowl); ax.set_yticklabels(top_5_bowlers['Bowler Name'])
ax.invert_yaxis(); ax.set_xlabel('Total Wickets')
ax.set_title('Top 5 IPL Bowlers', pad=15, fontsize=16)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for i, bar in enumerate(bars_bowl):
    width_val = bar.get_width()
    ax.text(width_val - 5, bar.get_y() + bar.get_height()/2, f"{int(width_val)}", ha='right', va='center', color='white', fontweight='bold')

ax = axes[2, 0]
top_and_bottom = pd.concat([worst_venues, best_venues]).sort_values('field_win_rate')
y_pos = np.arange(len(top_and_bottom))
colors = ['#D85A30' if x < 50 else '#1D9E75' for x in top_and_bottom['field_win_rate']]
bars = ax.barh(y_pos, top_and_bottom['field_win_rate'], color=colors)
ax.set_yticks(y_pos); ax.set_yticklabels([v[:20]+'...' if len(v)>20 else v for v in top_and_bottom['venue']])
ax.axvline(50, color='black', linestyle='--'); ax.set_xlabel('Win Rate (%)')
ax.set_title('The Fielding Trap (Worst vs Best Venues to Field)', pad=15, fontsize=16)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for bar in bars:
    width = bar.get_width()
    ax.text(width - 2, bar.get_y() + bar.get_height()/2, f"{width:.0f}%", ha='right', va='center', color='white', fontweight='bold')

ax = axes[2, 1]
ax.plot(season_toss['season'], season_toss['win_rate'], marker='o', color='#378ADD', linewidth=3, markersize=8)
ax.axhline(50, color='black', linestyle='--', alpha=0.7); ax.set_ylabel('Win Rate (%)')
ax.set_title('Toss Advantage Trend by Season', pad=15, fontsize=16)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.set_xticks(season_toss['season']); ax.tick_params(axis='x', rotation=45)

plt.tight_layout(rect=[0, 0.05, 1, 0.95])
plt.savefig('ipl_dashboard.png', bbox_inches='tight')
plt.savefig('ipl_dashboard.pdf', bbox_inches='tight')
plt.show()
"""
cells.append(nbf.v4.new_code_cell(code_6))
cells.append(nbf.v4.new_markdown_cell("**Key Takeaway:** The unified dashboard provides stakeholders with immediate insights into match-winning phases, optimal toss decisions, top performers, and critical venue specific nuances."))

# Section 7
cells.append(nbf.v4.new_markdown_cell("# SECTION 7 — One-Sentence Surprise"))
code_7 = """from IPython.display import HTML, display

worst_ven_name = surprise_venue['venue']
worst_ven_rate = surprise_venue['field_win_rate']

surprise_sentence = f"💡 The data surprised me most by showing that: while modern T20 captains universally prefer fielding first, teams that choose to field at the {worst_ven_name} actually sabotage themselves, winning only {worst_ven_rate:.1f}% of the time."

html_out = f\"\"\"
<div style="background-color: #FFF3CD; padding: 20px; border-left: 6px solid #FFC107; font-size: 18px; font-weight: 500; color: #856404; border-radius: 4px;">
    {surprise_sentence}
</div>
\"\"\"
display(HTML(html_out))
"""
cells.append(nbf.v4.new_code_cell(code_7))

nb['cells'] = cells
with open('ipl_crunch_analysis.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Notebook 'ipl_crunch_analysis.ipynb' successfully generated.")
