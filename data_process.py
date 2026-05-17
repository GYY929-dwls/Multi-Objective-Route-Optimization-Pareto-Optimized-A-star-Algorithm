import pandas as pd

grid_df = pd.read_csv('data/grid_radiation.csv', header=None)
eval_df = pd.read_csv('data/evaluate_radiation.csv')

new_df = pd.DataFrame()
new_df['s_id'] = eval_df['s_id']
new_df['e_id'] = eval_df['e_id']

for hour in range(6, 20):  # 6:00-19:00
    new_df[f'radiation_{hour}'] = grid_df.iloc[new_df['s_id']].values[:, hour-5] 

new_df.to_csv('data/grid_radiation_formatted.csv', index=False)
