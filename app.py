import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load model & scaler
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# with open("scaler.pkl", "rb") as f:
#     scaler = pickle.load(f)

with open("test_data.pkl", "rb") as f:
    y_test, predictions = pickle.load(f)

st.title("🏠 House Price Predictor")

st.write("Enter house details to predict price")

# User inputs
MedInc = st.number_input("Median Income", 0.0, 15.0)
HouseAge = st.number_input("House Age", 0.0, 100.0)
AveRooms = st.number_input("Average Rooms", 0.0, 20.0)
AveBedrms = st.number_input("Average Bedrooms", 0.0, 10.0)
Population = st.number_input("Population", 0.0, 50000.0)
AveOccup = st.number_input("Average Occupancy", 0.0, 20.0)
Latitude = st.number_input("Latitude", 30.0, 45.0)
Longitude = st.number_input("Longitude", -125.0, -110.0)

# Predict
if st.button("Predict Price"):
    input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                            Population, AveOccup, Latitude, Longitude]])

    # scaled_data = scaler.transform(input_data)
    # prediction = model.predict(scaled_data)

    prediction = model.predict(input_data)
    st.success(f"🏠 Predicted House Price: ${prediction[0]*100000:.2f}")
    st.balloons()


st.subheader("📊 Model Performance (Actual vs Predicted)")

fig, ax = plt.subplots()

ax.scatter(y_test, predictions)

ax.plot([min(y_test), max(y_test)],
        [min(y_test), max(y_test)],
        color='red')

#labels 
ax.set_xlabel("Actual Prices")
ax.set_ylabel("Predicted Prices")
ax.set_title("Actual vs Predicted")

#plot on stream lit 
st.pyplot(fig)

