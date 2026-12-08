
import pandas as pd

df = pd.read_csv(
    "data/raw/TrainAndValid.csv",
    low_memory=False
)

print("Dataset Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())



