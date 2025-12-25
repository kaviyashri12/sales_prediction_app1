import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
data = pd.read_csv('sales_data.csv')

# Features
X = data[['Previous_Sales','Marketing_Spend','Product_Price',
          'Discount','Store_Type','Season','Competitor_Distance']]

# Target label
y = data['Sales']

# Encode categorical columns
store_encoder = LabelEncoder()
season_encoder = LabelEncoder()

X['Store_Type'] = store_encoder.fit_transform(X['Store_Type'])
X['Season'] = season_encoder.fit_transform(X['Season'])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Save model + encoders
pickle.dump(model, open('sales_prediction_model.pkl', 'wb'))
pickle.dump(store_encoder, open('store_encoder.pkl', 'wb'))
pickle.dump(season_encoder, open('season_encoder.pkl', 'wb'))

print("Model trained and saved successfully")
