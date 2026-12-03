"""
Group : B13 (IDs: 100430639, 100432516, 100463712, 100463800)
Author : Will (100430639)
On : 2026-11-26
Aim : k-Nearest Neighbours classifier written from scratch using only the
Python standard library. It copies the scikit-learn interface (fit, predict,
predict_proba, score, get_params, set_params) so the same training and test
data, and the same evaluation code, can be used for every classifier in
training_and_optimisation.py
"""

import heapq
import math
from operator import sub


# ---------------------------------------------------------------------------
# Distance functions (kNN lecture, "Other distance metrics")
# ---------------------------------------------------------------------------

def euclidean(a, b):
    """Straight-line distance: sqrt(sum((a_i - b_i)^2))."""
    return math.dist(a, b)


def manhattan(a, b):
    """City-block distance: sum(|a_i - b_i|)."""
    return sum(map(abs, map(sub, a, b)))


def minkowski(a, b, p):
    """General form: (sum(|a_i - b_i|^p))^(1/p). p=1 is Manhattan, p=2 is Euclidean."""
    return sum(abs(x - y) ** p for x, y in zip(a, b)) ** (1 / p)


class KNNClassifier:
    """
    k-Nearest Neighbours classifier.

    kNN is a lazy learner: fit() only stores the training data. To classify a
    query, it measures the distance from the query to every stored instance,
    keeps the k closest, and lets them vote for a class label.

    Hyperparameters (defaults match sklearn's KNeighborsClassifier, so the
    defaults give a fair baseline):
    - n_neighbors : int, number of neighbours k that vote (default 5)
    - metric : 'euclidean', 'manhattan' or 'minkowski' (default 'euclidean')
    - weights : 'uniform' (one vote each) or 'distance' (vote = 1 / distance)
    - p : power used only when metric='minkowski' (default 2)

    Attributes set by fit():
    - X_train_ : list of feature vectors (lists of floats)
    - y_train_ : list of class labels
    - classes_ : sorted list of the distinct class labels; the columns of
      predict_proba() follow this order
    """

    METRICS = ('euclidean', 'manhattan', 'minkowski')
    WEIGHTS = ('uniform', 'distance')

    def __init__(self, n_neighbors=5, metric='euclidean', weights='uniform', p=2):
        # Store the arguments unchanged (sklearn convention); they are
        # validated in fit() so set_params() can change them later
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.p = p

    def __repr__(self):
        return (f'KNNClassifier(n_neighbors={self.n_neighbors}, '
                f'metric={self.metric!r}, weights={self.weights!r}, p={self.p})')

    # ----- sklearn-style parameter handling -----

    def get_params(self, deep=True):
        """Return the hyperparameters as a dict."""
        return {'n_neighbors': self.n_neighbors, 'metric': self.metric,
                'weights': self.weights, 'p': self.p}

    def set_params(self, **params):
        """Change hyperparameters, e.g. knn.set_params(n_neighbors=7)."""
        for name, value in params.items():
            if name not in self.get_params():
                raise ValueError(f'Unknown parameter: {name}')
            setattr(self, name, value)
        return self

    def _check_params(self):
        assert isinstance(self.n_neighbors, int) and self.n_neighbors >= 1, \
            'n_neighbors must be a positive integer'
        assert self.metric in self.METRICS, f'metric must be one of {self.METRICS}'
        assert self.weights in self.WEIGHTS, f'weights must be one of {self.WEIGHTS}'
        assert self.p >= 1, 'p must be >= 1'

    # ----- training -----

    @staticmethod
    def _to_rows(X):
        """
        Convert any 2D input (list of lists, NumPy array, ...) into a list of
        lists of floats, so the classifier accepts the same data as sklearn
        """
        return [[float(v) for v in row] for row in X]

    def fit(self, X, y):
        """Store the training data (kNN has no training phase)."""
        self._check_params()
        self.X_train_ = self._to_rows(X)
        self.y_train_ = list(y)

        assert len(self.X_train_) == len(self.y_train_), 'X and y have different lengths'
        assert len(self.X_train_) >= self.n_neighbors, 'k is larger than the training set'

        self.classes_ = sorted(set(self.y_train_))

        if self.metric == 'euclidean':
            self._distance = euclidean
        elif self.metric == 'manhattan':
            self._distance = manhattan
        else:
            self._distance = lambda a, b: minkowski(a, b, self.p)
        return self

    # ----- prediction -----

    def kneighbors(self, x):
        """
        Return the k nearest training instances to one query x as a list of
        (distance, training_index) pairs, closest first.
        heapq.nsmallest keeps only the k best while scanning, so we never sort
        all distances. Equal distances are ordered by training index, which
        makes the result deterministic.
        """
        distances = ((self._distance(x, row), i) for i, row in enumerate(self.X_train_))
        return heapq.nsmallest(self.n_neighbors, distances)

    def _votes(self, neighbours):
        """
        Count the (weighted) votes of the neighbours for each class.
        - uniform: every neighbour has 1 vote
        - distance: a neighbour's vote is 1 / distance, so closer neighbours
          count more. If the query matches a training instance exactly
          (distance 0), only the exact matches vote, to avoid dividing by 0.
        """
        votes = {}
        if self.weights == 'distance' and neighbours[0][0] == 0:
            neighbours = [(d, i) for d, i in neighbours if d == 0]
            weight = lambda d: 1.0
        elif self.weights == 'distance':
            weight = lambda d: 1.0 / d
        else:
            weight = lambda d: 1.0

        for d, i in neighbours:
            label = self.y_train_[i]
            votes[label] = votes.get(label, 0.0) + weight(d)
        return votes

    def _predict_one(self, x):
        """Return (predicted label, votes) for one query vector."""
        neighbours = self.kneighbors(x)
        votes = self._votes(neighbours)

        # Majority vote. Ties are broken in favour of the class whose
        # neighbour is closest to the query (first seen in the sorted list)
        first_seen = {}
        for rank, (_, i) in enumerate(neighbours):
            first_seen.setdefault(self.y_train_[i], rank)
        label = max(votes, key=lambda c: (votes[c], -first_seen[c]))
        return label, votes

    def predict(self, X):
        """Predict a class label for every row of X."""
        return [self._predict_one(x)[0] for x in self._to_rows(X)]

    def predict_proba(self, X):
        """
        Vote proportions per class (kNN lecture, "Vote proportions as
        confidence"), one row per query, columns in the order of classes_.
        Needed to compute ROC AUC, like sklearn's predict_proba().
        """
        probabilities = []
        for x in self._to_rows(X):
            _, votes = self._predict_one(x)
            total = sum(votes.values())
            probabilities.append([votes.get(c, 0.0) / total for c in self.classes_])
        return probabilities

    def score(self, X, y):
        """Accuracy = correct predictions / total predictions."""
        predictions = self.predict(X)
        correct = sum(1 for pred, actual in zip(predictions, y) if pred == actual)
        return correct / len(predictions)


def tester():
    """
    Check the classifier against the worked example in the kNN lecture
    (Katydids vs Grasshoppers, query = (5.10, 7.00))
    """
    X = [[2.70, 5.50], [8.00, 9.10], [0.90, 4.70], [1.10, 3.10], [5.40, 8.50],
         [2.90, 1.90], [6.10, 6.60], [0.50, 1.00], [8.30, 6.60], [8.10, 4.70]]
    y = ['Grasshopper', 'Katydid', 'Grasshopper', 'Grasshopper', 'Katydid',
         'Grasshopper', 'Katydid', 'Grasshopper', 'Katydid', 'Katydid']
    query = [5.10, 7.00]

    # Distances from the lecture table
    print('Euclidean(Q, C1) =', round(euclidean(query, X[0]), 4), '(lecture: 2.8302)')
    print('Manhattan(Q, C6) =', round(manhattan(query, X[5]), 2), '(lecture: 7.30)')
    print('Minkowski p=2 equals Euclidean:',
          math.isclose(minkowski(query, X[0], 2), euclidean(query, X[0])))
    assert round(euclidean(query, X[0]), 4) == 2.8302
    assert round(manhattan(query, X[5]), 2) == 7.30

    # 1-NN: nearest is instance 7 (index 6), a Katydid, at distance 1.077
    knn = KNNClassifier(n_neighbors=1).fit(X, y)
    print('\n1-NN neighbours:', knn.kneighbors(query))
    print('1-NN prediction:', knn.predict([query])[0], '(lecture: Katydid)')
    assert knn.predict([query]) == ['Katydid']

    # Vote proportions: k=3 gives K, K, G -> P(Katydid) = 0.67; k=5 -> 0.80
    for k, expected in [(3, 0.67), (5, 0.80)]:
        knn = KNNClassifier(n_neighbors=k).fit(X, y)
        p_katydid = knn.predict_proba([query])[0][knn.classes_.index('Katydid')]
        print(f'k={k}: P(Katydid) = {p_katydid:.2f} (lecture: {expected:.2f})')
        assert round(p_katydid, 2) == expected

    # Manhattan, k=3 votes K, K, K (lecture slide "Does the metric change...")
    knn = KNNClassifier(n_neighbors=3, metric='manhattan').fit(X, y)
    neighbour_ids = [i + 1 for _, i in knn.kneighbors(query)]
    print('\nManhattan k=3 neighbours (instance IDs):', neighbour_ids, '(lecture: 7, 5, 9)')
    assert neighbour_ids == [7, 5, 9]

    # Distance weighting and an exact match (distance 0) do not crash
    knn = KNNClassifier(n_neighbors=5, weights='distance').fit(X, y)
    print('Distance-weighted k=5 prediction:', knn.predict([query])[0])
    print('Exact match of a training point:', knn.predict([X[0]])[0], '(expected Grasshopper)')
    assert knn.predict([X[0]]) == ['Grasshopper']

    # Accuracy on the training data with k=1 is always 1.0 (each point is
    # its own nearest neighbour) - the reason k is chosen on validation data
    knn = KNNClassifier(n_neighbors=1).fit(X, y)
    print('\nTraining accuracy, k=1:', knn.score(X, y))
    for k in (3, 7):
        print(f'Training accuracy, k={k}:',
              round(KNNClassifier(n_neighbors=k).fit(X, y).score(X, y), 2))

    print('\nAll kNN checks passed.')


if __name__ == '__main__':
    tester()