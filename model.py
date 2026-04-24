import pandas as pd 
from matplotlib import pyplot as plt 
import pickle

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

# Load the California housing dataset
housing  = fetch_california_housing(as_frame=True)
df=housing.frame
print(df.head())

# Split the data into features and target variable
X = df.drop('MedHouseVal',axis=1)
y = df['MedHouseVal']

# Split the data into training and testing sets
X_train,X_test,y_train,y_test=train_test_split(X, y, test_size=0.2, random_state=42)

# Scale data
# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)  
# //random forest doesn't require scaling, but we can save the scaler for future use if needed



#training the model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train,y_train)

# Save model + scaler
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# with open("scaler.pkl", "wb") as f:
#     pickle.dump(scaler, f)

print("Model saved!")

#predicting the values
prediction=model.predict(X_test)

#printing the predictions
print("Predictions:", prediction)

# Evaluating the model
r2 = r2_score(y_test, prediction)
print("R^2 Score:", r2)

#plotting the predictions vs actual values
plt.scatter(y_test, prediction) 
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("House Price Prediction")
plt.show()


with open("test_data.pkl", "wb") as f:
    pickle.dump((y_test, prediction), f)

print("Test data saved!")