import pickle

# Load model files
movies = pickle.load(open("model/movie_list.pkl", "rb"))
similarity = pickle.load(open("model/similarity.pkl", "rb"))

def recommend(movie):
    movie = movie.lower()

    movies['title_lower'] = movies['title'].str.lower()

    if movie not in movies['title_lower'].values:
        print("\nMovie not found!")
        return

    index = movies[movies['title_lower'] == movie].index[0]

    distances = sorted(
        list(enumerate(similarity[index])),
        reverse=True,
        key=lambda x: x[1]
    )

    print("\nRecommended Movies:\n")

    count = 0
    for i in distances[1:6]:
        print(movies.iloc[i[0]].title)
        count += 1

if __name__ == "__main__":
    movie_name = input("Enter Movie Name: ")
    recommend(movie_name)