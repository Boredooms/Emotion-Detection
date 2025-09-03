#filename:train_model.py




import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle
import os

# Get the absolute path of the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Construct the absolute path to the data file
data_file = os.path.join(script_dir, 'data.txt')

# Load the data
print("Loading data...")
data = np.loadtxt(data_file)
print("Data loaded successfully.")

# Separate features and labels
X = data[:, 1:]  # All columns except the first are features
y = data[:, 0]   # The first column is the label

# Split the data into training and testing sets
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Data split successfully.")

# Initialize and train the model
print("Training model...")
# model = SVC(class_weight='balanced')
model = SVC(kernel='linear', C=1, class_weight='balanced', verbose=True)
model.fit(X_train, y_train)
print("Model trained successfully.")

# Make predictions on the test set
print("Making predictions...")
y_pred = model.predict(X_test)
print("Predictions made successfully.")

# Calculate the accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')

# Save the trained model
model_path = os.path.join(script_dir, 'model')
with open(model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"Model saved to {model_path}")