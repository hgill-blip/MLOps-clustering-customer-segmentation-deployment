"""
preprocess.py — Load raw data, clean it, encode categoricals, and save processed data.
"""

import pandas as pd 
import numpy as np
import argparse

from utils.config import load_config



def load_and_clean(path):
    '''
    Loads raw data from path and cleans it 
    '''
    # Load the raw data 
    df = pd.read_excel(path)

    # Drop duplicate rows 
    df.drop_duplicates(inplace=True, ignore_index=True)

    #Coerce converts invalid dates to NaT (Not a Time)
    df['service_date'] = pd.to_datetime(df['service_date'], errors='coerce')

    # Filter for data range; note: this is particular to this data set and may need to be adjusted for other data sets
    df = df[(df['service_date'] >= '2020-01-01') & (df['service_date'] <= '2024-12-31')]

    # Drop rows where null values exist; note: this is also dependent on this data set as true nulls exist only in these 2 cols 
    df = df.dropna(subset=['loyalty_card','cost'])

    # Convert the cost col into ints not strings (e.g. '100-150' to 125- midpoint of the range) 
    df['cost'] = df['cost'].str.split('-').apply(lambda x: int(x[0]) + 50)

    # Create a dictionary to fix the naming of vehicle makes 
    fixes = {
        'RAMT': 'DODG',
        'MLT': 'MB',
        'ROVE': 'LAND',
        'LROVER': 'LAND',
        'MERCE': 'MB',
        'LANDRO': 'LAND',
        'SUBARU': 'SUBA',
        'MERC': 'MB',
        'VOLVO': 'VOLV',
        'LANDR': 'LAND',
        'DODGE': 'DODG',
        'HONDA': 'HOND',
        'GENE': 'GEN',
        'GENES': 'GEN'
    }

    # Make all corrections to the Make column
    df['make'] = df['make'].replace(fixes)

    return df

def parse_args():

    '''
    Parses command line arguments for the preprocessing script -> meaning that when we run the script, 
    we can specify the config file, input data path, and output data path as arguments in the command line. 
    This allows for flexibility and ease of use when running the preprocessing script with different configurations
    or data paths without having to modify the code itself.
    '''

    # Set up command line arguments for the preprocessing script
    parser = argparse.ArgumentParser(description="Preprocess raw data.")

    # Add arguments for config file, input data path, and output data path
    parser.add_argument("--config", default="config/default.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--input", default=None, help="Override raw data path")
    parser.add_argument("--output", default=None, help="Override output path")

    # Return object 
    return parser.parse_args()


def main():

    # Reads what the user typed in the terminal and returns an object
    args = parse_args()
    cfg = load_config(args.config)

    # Set data paths (input & output), allowing for command line overrides (ie. user defines data to use)
    raw_path = args.input or cfg["paths"]["raw_data"]
    out_path = args.output or cfg["paths"]["processed_data"]

    print(f"Loading raw data from {raw_path} ...")
    df = load_and_clean(raw_path)

    print(f"Saving processed data to {out_path} ...")
    df.to_csv(out_path, index=False)

    print(f"Done. {len(df)} rows written.")


if __name__ == "__main__":
    main()