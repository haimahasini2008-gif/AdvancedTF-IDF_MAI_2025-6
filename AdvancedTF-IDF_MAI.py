import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MovieRecommender:
    def __init__(self, dataset_path: str = "movies.csv"):
        self.dataset_path = dataset_path
        self.data = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self._prepare_model()

    def _prepare_model(self):
        # 1. Load Dataset
        self.data = pd.read_csv(self.dataset_path)
        self.data.columns = self.data.columns.str.lower()
        
        # 2. Handle missing values
        self.data['overview'] = self.data['overview'].fillna('')
        self.data['genre'] = self.data['genre'].fillna('')
        
        # 3. Feature Combination
        self.data['content'] = self.data['overview'] + " " + self.data['genre']
        
        # 4. TF-IDF Vectorization
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.data['content'])
        
        # 5. Compute Cosine Similarity Matrix
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def recommend(self, title: str, top_n: int = 5):
        matches = self.data[self.data['title'].str.lower() == title.lower()]
        
        if matches.empty:
            return f"Movie '{title}' not found in the database."
        
        idx = matches.index[0]
        similarity_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort descending, skipping the query movie itself (index 0)
        sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]
        
        results = [
            {
                "title": self.data.iloc[i[0]]['title'],
                "similarity_score": round(float(i[1]), 4)
            }
            for i in sorted_scores
        ]
        return results

if __name__ == "__main__":
    recommender = MovieRecommender("movies.csv")
    recommendations = recommender.recommend("Avatar", top_n=5)
    for rank, item in enumerate(recommendations, 1):
        print(f"{rank}. {item['title']} (Score: {item['similarity_score']})")