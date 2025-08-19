import numpy as np
import pickle
import os

# Load scaler once when module is imported
scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.pkl')
with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)

def preprocess_input(input_data: dict) -> np.ndarray:
    """
    Accepts a dict of user inputs (keys = feature names),
    returns a scaled numpy array ready for prediction.

    Example input_data keys: 'age', 'sex', 'trestbps', 'chol'
    Values must be numeric or castable to float/int.
    """

    # Extract features in the same order as training
    features = ['age', 'sex', 'trestbps', 'chol']

    # Convert input values to float and create feature array
    input_list = []
    for feature in features:
        val = input_data.get(feature)
        if val is None:
            raise ValueError(f"Missing feature: {feature}")
        input_list.append(float(val))

    arr = np.array([input_list])  # 2D array for scaler

    # Scale input features using the saved scaler
    scaled_arr = scaler.transform(arr)
    return scaled_arr
