# Customer Segmentation using K-Means Clustering

This project performs **customer segmentation** using K-Means clustering. It analyzes customer data based on **Annual Income** and **Spending Score**, grouping customers into distinct segments. The results can help businesses design targeted marketing strategies and personalized offers.

## Features

* **Elbow Method Visualization:** Determines the optimal number of clusters (K) for K-Means.
* **Customer Segmentation:** Groups customers into clusters based on spending behavior and income.
* **Cluster Visualization:** Displays scatter plots with cluster assignments and centroids.
* **Model Saving:** Saves the trained K-Means model and scaler for future predictions.
* **New Customer Prediction:** Predicts which cluster a new customer belongs to.

## Screenshots

**Elbow Method Plot:**

![Elbow Method](Screenshots/Elbow_method.png)

**Customer Clusters:**

![Customer Clusters](Screenshots/customer_clusters.png)

## Getting Started

### Prerequisites

* Python 3.x
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Joblib

### Installation

1. Clone the repository:

```bash
git clone https://github.com/ShafiyaMasrath/customer-segmentation.git
2. Install the required dependencies:
pip install -r requirements
Running the Application
1. Run the training and visualization script:
python train.py
This will:
1.Display the Elbow Method plot to choose K.
2.Train the K-Means model with the chosen number of clusters.
3.Save the model and scaler for future use.
4.Display customer segment scatter plot with centroids.
5.Predict the cluster for a new customer
Dataset:
mall_customers.csv contains the following columns:
1.CustomerID
2.Gender
3.Age
4.Annual Income (k$)
5.Spending Score (1-100)
Outcome:
1.Customers are segmented into clusters (default 5).
2.Visualizations help understand spending patterns and target customers effectively.
3.The model predicts new customer segments for actionable business insights.
