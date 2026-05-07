import numpy as np
import pickle

# Load the models and check what they expect
print("Loading disease model...")
with open('models/svm_model.pkl', 'rb') as f:
    svm_disease = pickle.load(f)
with open('models/label_encoder.pkl', 'rb') as f:
    label_encoder_disease = pickle.load(f)
with open('models/feature_scaler.pkl', 'rb') as f:
    scaler_disease = pickle.load(f)

print(f"\nDisease Model Info:")
print(f"Number of support vectors: {svm_disease.n_support_}")
print(f"Classes: {label_encoder_disease.classes_}")
print(f"Expected feature dimension: {svm_disease.n_features_in_}")
print(f"Scaler mean shape: {scaler_disease.mean_.shape}")
print(f"Scaler scale shape: {scaler_disease.scale_.shape}")

print("\n" + "="*60)

print("\nLoading tumor model...")
with open('models/svm_model_tumor.pkl', 'rb') as f:
    svm_tumor = pickle.load(f)
with open('models/tumor_label_encoder.pkl', 'rb') as f:
    label_encoder_tumor = pickle.load(f)
with open('models/tumor_feature_scaler.pkl', 'rb') as f:
    scaler_tumor = pickle.load(f)

print(f"\nTumor Model Info:")
print(f"Number of support vectors: {svm_tumor.n_support_}")
print(f"Classes: {label_encoder_tumor.classes_}")
print(f"Expected feature dimension: {svm_tumor.n_features_in_}")
print(f"Scaler mean shape: {scaler_tumor.mean_.shape}")
print(f"Scaler scale shape: {scaler_tumor.scale_.shape}")

# Test with random features
print("\n" + "="*60)
print("\nTesting with random features...")

random_features = np.random.rand(1, 2290)
scaled_features = scaler_disease.transform(random_features)
prediction = svm_disease.predict(scaled_features)
decision = svm_disease.decision_function(scaled_features)

print(f"Random prediction: {label_encoder_disease.inverse_transform(prediction)[0]}")
print(f"Decision values: {decision}")

# Test another random
random_features2 = np.random.rand(1, 2290)
scaled_features2 = scaler_disease.transform(random_features2)
prediction2 = svm_disease.predict(scaled_features2)
decision2 = svm_disease.decision_function(scaled_features2)

print(f"\nAnother random prediction: {label_encoder_disease.inverse_transform(prediction2)[0]}")
print(f"Decision values: {decision2}")
print("\nIf both predictions are different, the model is working correctly.")