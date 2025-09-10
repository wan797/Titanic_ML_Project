import sys
import os
import pandas as pd
from sklearn.model_selection import train_test_split

from source.preprocessing import fill_missing_values, drop_unused_columns
from source.features import create_features
from source.model import build_pipeline, train_model, evaluate_model
from source.visualization import plot_confusion_matrix, plot_feature_importance

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.append(BASE_DIR)
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Titanic-Dataset.csv')
df = pd.read_csv(DATA_PATH)


df = fill_missing_values(df)
df = create_features(df)
X = drop_unused_columns(df)
y = df['Survived']


numeric_features = ['Pclass','Age','SibSp','Parch','Fare','FamilySize','FarePerPerson']
categorical_features = ['Sex','Cabin','Embarked','Title','AgeGroup','TicketPrefix']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


pipeline = build_pipeline(numeric_features, categorical_features)


param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [3, 5],
    'classifier__learning_rate': [0.05, 0.1],
    'classifier__subsample': [0.8, 1.0]
}


best_model, best_params, best_score = train_model(pipeline, X_train, y_train, param_grid)


evaluate_model(best_model, X_test, y_test)


y_pred = best_model.predict(X_test)
plot_confusion_matrix(y_test, y_pred)
plot_feature_importance(best_model, feature_names=X_test.columns)
