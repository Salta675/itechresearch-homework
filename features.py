import numpy as np
import pandas as pd


def prepare_features(df):
    # Бастапқы кестенің көшірмесін жасау
    df = df.copy()

    # 1. wage бағанына логарифм қолдану
    df['log_wage'] = np.log1p(df['wage'])

    # 2. gender және union бағандарын 0 мен 1-ге айналдыру
    df['gender'] = df['gender'].map({'male': 0, 'female': 1})
    df['union'] = df['union'].map({'no': 0, 'yes': 1})

    # 3. education және age бағандарын стандарттау
    df['education_z'] = (
        (df['education'] - df['education'].mean())
        / df['education'].std()
    )

    df['age_z'] = (
        (df['age'] - df['age'].mean())
        / df['age'].std()
    )

    # 4. occupation бағанын One-Hot кодтау
    df = pd.get_dummies(
        df,
        columns=['occupation'],
        drop_first=True,
        dtype=int
    )

    # 5. Бастапқы бағандарды алып тастау
    df = df.drop(
        columns=['wage', 'education', 'age']
    )

    return df