import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

def train_and_save_model():
    print("Loading data...")
    try:
        df = pd.read_csv('student_behavior_data.csv')
    except FileNotFoundError:
        print("Error: student_behavior_data.csv not found. Please run data_generation.py first.")
        return

    # Separate features and target
    X = df.drop('internal_assessment_score', axis=1)
    y = df['internal_assessment_score']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training and tuning Gradient Boosting model...")
    # Define the model and parameters for GridSearch
    gb = GradientBoostingRegressor(random_state=42)
    param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 4, 5],
        'subsample': [0.8, 1.0]
    }

    # Perform Grid Search
    grid_search = GridSearchCV(estimator=gb, param_grid=param_grid, 
                               cv=3, n_jobs=-1, scoring='neg_mean_squared_error', verbose=1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"Best parameters found: {grid_search.best_params_}")

    # Evaluate the best model
    y_pred = best_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Evaluation (Best Gradient Boosting):")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R-squared (R2): {r2:.2f}")

    # Save the model
    print("\nSaving the tuned model to model.pkl...")
    joblib.dump(best_model, 'model.pkl')
    print("Model saved successfully. The predictor is now smarter!")

if __name__ == '__main__':
    train_and_save_model()
