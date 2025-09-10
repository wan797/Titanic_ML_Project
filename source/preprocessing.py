import pandas as pd

def fill_missing_values(df):
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Cabin'] = df['Cabin'].fillna('Unknown').str[0]
    df['Embarked'] = df['Embarked'].fillna('U')
    return df

def drop_unused_columns(df):
    return df.drop(['PassengerId', 'Name', 'Ticket'], axis=1)