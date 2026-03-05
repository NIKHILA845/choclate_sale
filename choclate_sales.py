import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("chocolate_sales_synthetic.csv")

# Features and target
X = data[['Units_Sold', 'Unit_Price', 'Discount_Percent', 'Marketing_Spend', 'Store_Visitors']]
y = data['Total_Sales']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("chocolate_model.pkl", "wb"))

print("Model trained and saved successfully!")