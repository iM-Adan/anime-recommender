import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# Load dataset
data_path = Path(__file__).resolve().parent / "animeList.csv"
df = pd.read_csv(data_path)
df = df[['Name', 'Tags', 'Rating']].dropna().reset_index(drop=True)

# TF-IDF vectorization on Tags
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Tags'])

# Mapping from anime title to index
anime_indices = pd.Series(df.index, index=df['Name']).drop_duplicates()

# Function to recommend anime based on multiple liked titles
def recommend_from_likes(liked_titles, top_n=5):
    valid_indices = [anime_indices[title] for title in liked_titles if title in anime_indices]
    
    if not valid_indices:
        return "None of the liked titles found in the dataset."
    
    # Compare liked titles with all titles without building an all-pairs matrix.
    sim_scores = cosine_similarity(
        tfidf_matrix[valid_indices], tfidf_matrix
    ).mean(axis=0)
    
    # Get top recommendations, excluding input titles
    sim_scores = list(enumerate(sim_scores))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    recommended = [i for i, score in sim_scores if df['Name'].iloc[i] not in liked_titles][:top_n]
    
    return df['Name'].iloc[recommended].reset_index(drop=True)

liked = [title.strip() for title in input("Input liked anime (comma-separated): ").split(",") if title.strip()]
print(recommend_from_likes(liked))

# import pandas as pd
# anime = pd.read_csv('animeList.csv')
# genre = input("Enter your preferred genre: ")
# rating = float(input("Enter minimum rating: "))
# release = float(input("Enter max allowed released year: "))
# mask1 = anime['Tags'].fillna('')
# mask1 = mask1.str.split(",").apply(lambda tag:genre.lower() in [t.strip().lower() for t in tag])
# a = anime[(anime['Release_year']<release) & (anime['Rating']>rating) & mask1]
# a = a.sort_values(by='Rating', ascending=False)
# print(a[['Name', 'Rating', 'Release_year', 'Description']])