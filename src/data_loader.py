
import argparse
import pandas as pd
import os

def load_csv(path):
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    return df

def resample_and_fill(df, freq='D'):
    df = df.resample(freq).mean()
    df = df.interpolate()
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    df = load_csv(args.input)
    df = resample_and_fill(df)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out)
    print(f'Wrote processed data to {args.out}')
