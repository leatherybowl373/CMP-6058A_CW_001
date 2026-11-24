"""
Group : B13 (IDs: 100430639, 100432516, 100463712, 100463800)
Author : Tommy Bullard (100463712)
On : 2026-11-24
Aim : Look at the hand data before using it:
how many photos per letter, empty rows,
repeated rows, and the range of the numbers
"""

import pandas as pd
import matplotlib.pyplot as plt

CSV_FILE = 'hand_landmarks.csv'


def load_data(csv_file=CSV_FILE):
    data = pd.read_csv(csv_file)
    data['label'] = [path.split('_')[1] for path in data['image_path']]
    return data


def explore(data):
    features = data.drop(['image_path', 'label'], axis=1)

    print(f'shape: {data.shape}')
    print(data.head())

    no_hand = features.isna().all(axis=1)
    print(f'rows with no hand detected: {no_hand.sum()}')
    print(data[no_hand]['image_path'])

    print(f'duplicate rows: {len(features) - len(features.drop_duplicates())}')

    print(features.describe())

    label_distr = data['label'].value_counts()
    print(label_distr)

    label_distr.plot(kind='bar', rot=0)
    plt.title('Distribution of ASL letters')
    plt.xlabel('Letter')
    plt.ylabel('Count')
    plt.savefig('class_distribution.png')
    plt.show()


def tester():
    data = load_data()
    explore(data)


if __name__ == '__main__':
    tester()