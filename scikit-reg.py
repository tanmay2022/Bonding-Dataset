### Step 1: Load the Dataset

#First, load the dataset into a pandas DataFrame.

import pandas as pd

data = pd.read_csv('bonding_stats_2.csv')

### Step 2: Data Exploration

#Understand the dataset by examining the first few rows and summary statistics.

print(data.head())
print(data.describe())

### Step 3: Data Preprocessing

from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

# Encode categorical variable
#encoder = OneHotEncoder(sparse=False)
#material_encoded = encoder.fit_transform(data[['Material']])

# Concatenate encoded features with other numerical features
X = data[['Velocity', 'Particle Temperature', 'Substrate Temperature']]

# Target variable
y = data['Bonded Area (mm^2)']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

### Step 4: Model Selection and Training

#Choose a regression model, such as Linear Regression, and train it on the training data.

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Initialize the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

### Step 5: Model Evaluation

#Evaluate the model using metrics like Mean Squared Error (MSE) and R-squared.

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'Mean Squared Error: {mse}')
print(f'R-squared: {r2}')

### Step 6: Model Interpretation

#Analyze the coefficients to understand the impact of each feature on the target variable.

# Get the feature names
feature_names = X.columns

# Print the coefficients
for coef, name in zip(model.coef_, feature_names):
    print(f'{name}: {coef}')

### Step 7: Visualization

#Visualize the relationship between the features and the target variable.

import matplotlib.pyplot as plt

# Plot actual vs predicted values
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Bonded Area (mm^2)')
plt.ylabel('Predicted Bonded Area (mm^2)')
plt.title('Actual vs Predicted Bonded Area')
plt.show()

