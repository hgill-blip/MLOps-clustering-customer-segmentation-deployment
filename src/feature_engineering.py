import pandas as pd
import argparse
from utils.config import load_config

def build_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    '''
    Build new features from the cleaned dataset.  
    '''

    # Feature: VIN with owner change count (e.g., "vin-1", "vin-2", etc.)
    #Sort the dataset chronologically AND by vin
    df = df.sort_values(['vin', 'service_date'], ascending=True)
    # Step 1: Flag where sale_date changes per VIN
    #Making a new column: Owner change
    #Need to change VIN to a string for this to happen
    df['owner_change'] = df.groupby('vin')['sale_date'].transform(
        lambda x: x.ne(x.shift()).cumsum()
    )
    # Step 2: Build the new VIN string (it was an int, now we're making it a string)
    df['vin'] = df['vin'].astype(str) + '-' + df['owner_change'].astype(str)
    #Drop the owner_change column
    df.drop(columns=['owner_change'], inplace=True)



    # Feature: Appointment count (number of times the VIN has had an appointment)
    df['appointment_count'] = df.groupby('vin')['vin'].transform('count')
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    df = df.dropna(subset=["service_date", "year"]).copy()


    # Feature: customer_pay frequency and warranty_pay frequency
    # Transform 'broadcasts' the value across all applicable rows in that group.
    df['cust_pay_freq'] = df.groupby('vin')['customer_pay'].transform('sum') / df['appointment_count']
    df['warr_pay_freq'] = df.groupby('vin')['warranty_pay'].transform('sum') / df['appointment_count']



    # Feature: car age 
    #car_age = service date - car year, floored at 0
    # Step 1: Sort by VIN ascending, service_date descending
    df.sort_values(['vin', 'service_date'], ascending=[True, False], inplace=True)
    # Step 2: Subtract the latest service date from the car's year column value, flooring at 0
    df['car_age'] = df.groupby('vin')['service_date'].transform(
        #x.iloc[0]: first index (latest year), then locate the year value in that same index
        lambda x: (x.iloc[0].year - df.loc[x.index, 'year']).clip(lower=0)
        )
    


    # Feature: make match (True/False if the car's make matches the dealership)
    dealer_make_map = {
        'Jaguar Land Rover Edmonton':['LAND','JAGU'],
        'Go Honda':['HOND'],
        'Toyota on the Trail':['TOYO'],
        'Go Nissan South':['NISS'],
        'Kentwood Ford':['FORD'],
        'Norden Volkswagen':['VW'],
        'Porsche Centre Edmonton':['PORS']
    }

    make_match_per_vin = (
        df.groupby('vin')[['make', 'dealer_name']]  # explicitly select columns
            .apply(lambda g: g['make'].iloc[0] in dealer_make_map[g['dealer_name'].iloc[0]])
    )
    df['make_match'] = df['vin'].map(make_match_per_vin)



    # Features: sums, means, aggregations for payment methods 
    # Conditional sums per row
    df['cust_pay_cost'] = df['cost'] * ((df['customer_pay'] == 1) & (df['warranty_pay'] == 0))
    df['warr_pay_cost'] = df['cost'] * ((df['customer_pay'] == 0) & (df['warranty_pay'] == 1))
    df['both_pay_cost'] = df['cost'] * ((df['customer_pay'] == 1) & (df['warranty_pay'] == 1))

    # Now group by VIN and sum
    df['cust_pay_sum'] = df.groupby('vin')['cust_pay_cost'].transform('sum')
    df['warr_pay_sum'] = df.groupby('vin')['warr_pay_cost'].transform('sum')
    df['both_pay_sum'] = df.groupby('vin')['both_pay_cost'].transform('sum')
    df['cost_sum'] = df.groupby('vin')['cost'].transform('sum')

    # Compute the mean per appointment
    df['cust_pay_mean'] = df['cust_pay_sum'] / df['appointment_count']
    df['warr_pay_mean'] = df['warr_pay_sum'] / df['appointment_count']
    df['both_pay_mean'] = df['both_pay_sum'] / df['appointment_count']
    df['cost_mean'] = df['cost_sum'] / df['appointment_count']

    #drop the cost columns - they were aggregators
    df = df.drop(columns=['cust_pay_cost', 'warr_pay_cost', 'both_pay_cost'])



    # Feature: median distance per VIN
    df['median_distance'] = df.groupby('vin')['distance'].transform('median')



    # Feature: mean distance per VIN
    df['mean_distance'] = df.groupby('vin')['distance'].transform('mean')



    # Feature: relative frequency of appointments booked
    df['app_freq'] = df.groupby('vin')['appointment'].transform('sum') / df['appointment_count']



    # Feature: anytime loyal - does the VIN have at least 1 entry of Yes in the loyalty_card column?
    df['anytime_loyal'] = (
        df['loyalty_card'].eq('Yes')
        .groupby(df['vin'])
        .transform('max')
    )



    # Drop features that are either row-dependent or irrelevant to the model's predictive power 
    # mileage -> drop because we can't assess previous mileage prior to purchase and seems to be a weak segment indicator
    # year -> drop because it's worked into car_age
    # model -> drop because it's too error-prone and unorganized, could be important if properly formatted with a VIN decoder/converter
    #Keep dealer_name for splitting each dealership into a cluster and vin for sanity check
    df = df.drop(columns=['service_date', 'sale_date', 'customer_pay', 'warranty_pay', 'loyalty_card', 'cost', 'appointment', 'distance', 'model', 'year', 'mileage'])

    #Keep the top row of every VIN (which is the most recent appointment) and scrap the rest.
    df = df.groupby('vin').head(1).reset_index(drop=True)

    return df



def parse_args():
    # Create object to parse CLI args for this script 
    parser = argparse.ArgumentParser(description="Build features for clustering.")
    # Add args for config file, input data path, and output data path
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config")
    parser.add_argument("--input", default=None, help="Override processed data path")
    parser.add_argument("--output", default=None, help="Override features output path")

    return parser.parse_args()    


def main():
    # Reads what is written in CLI and returns an object with the args as attributes (e.g., args.config, args.input, etc.)
    args = parse_args()
    cfg = load_config(args.config)

    in_path = args.input or cfg["paths"]["processed_data"]
    out_path = args.output or cfg["paths"]["features_data"]
    feature_cols = cfg["features"]["clustering"]

    print(f"Loading processed data from {in_path} ...")
    df = pd.read_csv(in_path)

    print("Building features ...")
    features_df = build_features(df, feature_cols)

    print(f"Saving features to {out_path} ...")
    features_df.to_csv(out_path, index=False)

    print(f"Done. {len(features_df)} rows written.")


if __name__ == "__main__":
    main()