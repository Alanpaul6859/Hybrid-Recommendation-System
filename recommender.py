import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class HybridRecommender:
    def __init__(self):
        self.user_item_matrix = None

    def fit(self, matrix):
        self.user_item_matrix = matrix

    def recommend(self, user_index, top_n=3):
        user_vector = self.user_item_matrix[user_index].reshape(1, -1)
        similarities = cosine_similarity(user_vector, self.user_item_matrix)[0]

        similar_users = np.argsort(similarities)[::-1][1:]
        recommendations = []

        for u in similar_users:
            for item_idx, val in enumerate(self.user_item_matrix[u]):
                if val > 0 and self.user_item_matrix[user_index][item_idx] == 0:
                    recommendations.append(item_idx)

        return list(set(recommendations))[:top_n]
