import pandas as pd
from tsfresh import extract_features
from tsfresh.utilities.dataframe_functions import make_forecasting_frame
import os
import sys
from src.utils.paths import get_project_path



for material in ['au', 'gc', 'ni', 'cu']:

    data = pd.read_csv(os.path.join(get_project_path(), 'data', 'interm', 'all_data', f'all_data_{material}.csv'))
    list_id = data['id'].tolist()
    data_clean = data.drop(columns=['id', 'filename'])
    print(data_clean)

    df_long = pd.DataFrame()

    for i in range(data_clean.shape[0]):
        temp_df = pd.DataFrame({
            'value': data_clean.iloc[i, :].values,
            'time': range(data_clean.shape[1]),
            'id': i  # Each row represents a different time series with a unique ID
        })
        df_long = pd.concat([df_long, temp_df])

    extracted_features = extract_features(df_long, column_id='id', column_sort='time')
    extracted_features['id'] = list_id
    extracted_features.to_csv(f'tsfresh_{material}.csv', index=False)
