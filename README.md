# 🎬 Movie Recommendation System

A Content-Based Movie Recommendation System built using Python and Machine Learning. The system recommends movies similar to the movie entered by the user using Cosine Similarity.

---

## 📌 Features

- Content-Based Movie Recommendation
- Uses TMDB Movie Dataset
- Cosine Similarity
- Text Processing using NLTK
- Command Line Based Recommendation

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Pickle

---

## 📂 Project Structure

```
Movie_Recommendation_System/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
│
└── model/
    ├── movie_list.pkl
    └── similarity.pkl
```

---

## 📥 Dataset

The dataset is not included in this repository because of GitHub file size limitations.

Download the dataset from:

https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

After downloading, copy these files into the **dataset** folder:

```
dataset/
├── tmdb_5000_movies.csv
└── tmdb_5000_credits.csv
```

---

## ⚙ Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## ▶ Generate Similarity File

Run the following command:

```bash
python train_model.py
```

This will generate:

```
model/
└── similarity.pkl
```

> **movie_list.pkl is already included in this repository.**

---

## ▶ Run the Project

```bash
python app.py
```

Example:

```
Enter Movie Name: Avatar
```

Output:

```
Recommended Movies:

Aliens vs Predator: Requiem
Aliens
Falcon Rising
Independence Day
Titan A.E.
```

---

## 📦 Requirements

- pandas
- numpy
- scikit-learn
- nltk

Install using:

```bash
pip install -r requirements.txt
```

---

## 👩‍💻 Author

**Rithika V**

AI & ML Internship Project

---

