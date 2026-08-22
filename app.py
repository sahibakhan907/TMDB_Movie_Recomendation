import streamlit as st
import pickle
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="MovieMatch | Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #808080;
        margin-bottom: 35px;
    }

    .movie-card {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #dddddd;
        margin-top: 10px;
        min-height: 100px;
    }

    .footer {
        text-align: center;
        color: gray;
        margin-top: 50px;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# Load data
@st.cache_data
def load_data():
    with open("notebooks/movies.pkl", "rb") as file:
        movies_dict = pickle.load(file)

    movies = pd.DataFrame(movies_dict)

    with open("notebooks/similarity.pkl", "rb") as file:
        similarity = pickle.load(file)

    return movies, similarity


movies, similarity = load_data()


# Recommendation function
def recommend(movie):
    movie_index = movies[movies["title"] == movie].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movie_list:
        recommended_movies.append(
            movies.iloc[i[0]]["title"]
        )

    return recommended_movies


# Header
st.markdown(
    '<div class="main-title">🎬 MovieMatch</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Discover movies similar to the ones you love</div>',
    unsafe_allow_html=True
)

st.divider()


# Movie selection
col1, col2, col3 = st.columns([1, 3, 1])

with col2:
    selected_movie = st.selectbox(
        "🍿 Choose a movie",
        movies["title"].values
    )

    recommend_button = st.button(
        "✨ Find Recommendations",
        use_container_width=True
    )


# Show recommendations
if recommend_button:

    recommendations = recommend(selected_movie)

    st.divider()

    st.subheader("🎥 You may also like")

    cols = st.columns(5)

    for col, movie in zip(cols, recommendations):
        with col:
            st.markdown(
                f"""
                <div class="movie-card">
                    🎬<br><br>
                    <b>{movie}</b>
                </div>
                """,
                unsafe_allow_html=True
            )


# Footer
st.markdown(
    '<div class="footer">Built with Python • Machine Learning • Streamlit</div>',
    unsafe_allow_html=True
)