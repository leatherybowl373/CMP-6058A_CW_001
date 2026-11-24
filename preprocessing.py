"""
Group : B13 (IDs: 100430639, 100432516, 100463712, 100463800)
Author : Tommy Bullard (100463712)
On : 2026-11-24
Aim : Clean the hand data, make every hand the same position and size,
split it 70/30 and scale it, so everyone trains on the same data
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_exploration import load_data

SEED = 2026
TEST_SIZE = 0.30


def clean(data):
    features = data.drop(['image_path', 'label'], axis=1)

    data[features.columns] = features.fillna(0)
    noise = (data[features.columns] == 0).all(axis=1)
    print(f'noise rows removed: {noise.sum()}')
    data = data[~noise]

    before = len(data)
    data = data.drop_duplicates(subset=features.columns)
    print(f'duplicate rows removed: {before - len(data)}')
    return data


def normalise_hand(data):
    for axis in ['x', 'y']:
        cols = [f'landmark_{i}_{axis}' for i in range(21)]
        values = data[cols].to_numpy()
        low = values.min(axis=1, keepdims=True)
        high = values.max(axis=1, keepdims=True)
        data[cols] = (values - low) / (high - low)
    return data


def find_outliers(data, threshold=3.0):
    outliers = np.zeros(len(data), dtype=bool)
    labels = data['label'].to_numpy()
    features = data.drop(['image_path', 'label'], axis=1).to_numpy()

    for letter in set(labels):
        rows = labels == letter
        values = features[rows]
        z = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-9)
        extreme = (np.abs(z) > threshold).sum(axis=1)
        outliers[rows] = extreme > features.shape[1] / 4

    print(f'outlier rows removed: {outliers.sum()}')
    print(data[outliers]['image_path'])
    return outliers


def preprocess(csv_file='hand_landmarks.csv'):
    data = load_data(csv_file)
    data = clean(data)
    data = normalise_hand(data)
    data = data[~find_outliers(data)]
    return data


def load_dataset(csv_file='hand_landmarks.csv'):
    data = preprocess(csv_file)

    X = data.drop(['image_path', 'label'], axis=1).to_numpy()
    y = data['label'].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def tester():
    X_train, X_test, y_train, y_test = load_dataset()
    print(f'train: {X_train.shape}, test: {X_test.shape}')
    print(f'letters in train: {len(set(y_train))}, in test: {len(set(y_test))}')


if __name__ == '__main__':
    tester()