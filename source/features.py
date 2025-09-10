import pandas as pd

def create_features(df):
    df['FamilySize'] = df['SibSp'] + df['Parch']
    df['FarePerPerson'] = df['Fare'] / (df['FamilySize'] + 1)
    df['IsAlone'] = (df['FamilySize'] == 0).astype(int)
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.')
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0,16,60,90], labels=['child','adult','old'])
    df['TicketPrefix'] = df['Ticket'].str.extract('([A-Za-z./]+)').fillna('Nothing')
    return df