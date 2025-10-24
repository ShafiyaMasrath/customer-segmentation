
import joblib
import numpy as np
kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')
new_customer = np.array([[75, 40]])
scaled_customer = scaler.transform(new_customer)
cluster = kmeans.predict(scaled_customer)
print(f"🧍‍♂️ The customer belongs to segment: {cluster[0]}")
