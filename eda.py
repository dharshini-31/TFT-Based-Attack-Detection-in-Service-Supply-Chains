import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df = pd.read_csv('supply_chain_cloud_attacks_dataset.csv')
    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nTarget Distribution:\n", df['is_supply_chain_attack'].value_counts(normalize=True))
    
    # Simple correlation (numeric only)
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    print("\nNumeric Columns Summary:\n", numeric_df.describe())
    
    # Check simple timestamp range
    if 'event_time' in df.columns:
        df['event_time'] = pd.to_datetime(df['event_time'])
        print("\nTime Range:", df['event_time'].min(), "to", df['event_time'].max())

except FileNotFoundError:
    print("Dataset not found.")
except Exception as e:
    print(f"Error during EDA: {e}")
