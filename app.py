from flask import Flask, render_template, request, jsonify, redirect
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

import pandas as pd
import ast, requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================
# APP
# =====================
app = Flask(__name__)
app.secret_key = "secret123"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"
db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = "login"

API_KEY = "325d0b9a8bcc55876d1342daad35a171"

# =====================
# MODELS
# =====================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

class Favorite(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer)
    title = db.Column(db.String(200))
    poster = db.Column(db.String(300))
    genres = db.Column(db.String(300))

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# =====================
# LOAD MOVIES
# =====================
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

movies = movies.merge(credits, on="title")
movies = movies[["title","overview","genres","keywords","cast","crew"]]
movies.dropna(inplace=True)

def convert(x):
    return [i["name"] for i in ast.literal_eval(x)]

movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)
movies["cast"] = movies["cast"].apply(lambda x: convert(x)[:3])

def director(x):
    for i in ast.literal_eval(x):
        if i["job"]=="Director":
            return i["name"]
    return ""

movies["director"] = movies["crew"].apply(director)
movies["overview"] = movies["overview"].apply(lambda x: x.split())

def collapse(l):
    return [i.replace(" ","") for i in l]

movies["genres"]=movies["genres"].apply(collapse)
movies["keywords"]=movies["keywords"].apply(collapse)
movies["cast"]=movies["cast"].apply(collapse)

movies["tags"] = movies["overview"] + movies["genres"] + movies["keywords"] + movies["cast"]

df = movies[["title","tags","genres","director"]]
df["tags"] = df["tags"].apply(lambda x:" ".join(x))

cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(df["tags"]).toarray()
similarity = cosine_similarity(vectors)

# =====================
# TMDB DATA
# =====================
def get_tmdb(title):
    try:
        s = requests.get(
            f"https://api.themoviedb.org/3/search/movie?api_key={API_KEY}&query={title}"
        ).json()

        if not s["results"]:
            return "", ""

        mid = s["results"][0]["id"]
        poster = s["results"][0]["poster_path"]
        poster_url = ""

        if poster:
            poster_url = "https://image.tmdb.org/t/p/w500" + poster

        v = requests.get(
            f"https://api.themoviedb.org/3/movie/{mid}/videos?api_key={API_KEY}"
        ).json()

        trailer_url = ""
        for i in v["results"]:
            if i["site"]=="YouTube":
                trailer_url = f"https://www.youtube.com/embed/{i['key']}"
                break

        return poster_url, trailer_url

    except:
        return "", ""

# =====================
# RECOMMEND
# =====================
def recommend(movie):
    if movie not in df["title"].values:
        return []

    idx = df[df["title"]==movie].index[0]
    sims = sorted(list(enumerate(similarity[idx])), reverse=True, key=lambda x:x[1])[1:6]

    out=[]
    for i in sims:
        m=df.iloc[i[0]]
        poster,trailer = get_tmdb(m.title)

        out.append({
            "title": m.title,
            "genres": ", ".join(m.genres),
            "director": m.director,
            "score": round(i[1]*100,2),
            "poster": poster,
            "trailer": trailer
        })

    return out

# =====================
# ROUTES
# =====================
@app.route("/",methods=["GET","POST"])
@login_required
def home():
    rec=[]
    selected=None
    if request.method=="POST":
        selected=request.form["movie"]
        rec=recommend(selected)

    return render_template("index.html",
                           recommendations=rec,
                           selected_movie=selected)

@app.route("/add_favorite",methods=["POST"])
@login_required
def add_favorite():
    data = request.get_json()

    f = Favorite(
        user_id=current_user.id,
        title=data["title"],
        poster=data["poster"],
        genres=data["genres"]
    )

    db.session.add(f)
    db.session.commit()

    return jsonify({"status":"ok"})

@app.route("/favorites")
@login_required
def favorites():
    favs = Favorite.query.filter_by(user_id=current_user.id).all()
    return render_template("favorites.html",favs=favs)

@app.route("/suggest")
def suggest():
    q=request.args.get("q","")
    matches=df[df["title"].str.contains(q,case=False)]["title"].head(7)
    return jsonify({"results":matches.tolist()})

@app.route("/signup",methods=["GET","POST"])
def signup():
    if request.method=="POST":
        u=User(
            username=request.form["username"],
            password=generate_password_hash(request.form["password"])
        )
        db.session.add(u)
        db.session.commit()
        return redirect("/login")
    return render_template("signup.html")

@app.route("/login",methods=["GET","POST"])
def login():
    if request.method=="POST":
        u=User.query.filter_by(username=request.form["username"]).first()
        if u and check_password_hash(u.password,request.form["password"]):
            login_user(u)
            return redirect("/")
    return render_template("login.html")

@app.route("/logout")
def logout():
    logout_user()
    return redirect("/login")

# =====================
# RUN
# =====================
if __name__=="__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
