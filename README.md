# Collaborative Filtering Recommender

Predicts how a user would rate an item they have not rated yet, by comparing their ratings with everyone else's. It contains three recommenders written in C++ from scratch, without any libraries beyond the standard one, and a small Python notebook that shows the method step by step.

## Results

Tested on 1,000 held-out ratings, using 30,308 training ratings from 330 users on 325 items. Ratings run from 0.5 to 4.5, and lower error is better.

| Method | File | RMSE | MAE |
| --- | --- | ---: | ---: |
| **Hybrid, mean-centred** | [`hybrid_mean_centered.cpp`](cpp/hybrid_mean_centered.cpp) | **0.931** | **0.732** |
| Hybrid, plain cosine | [`hybrid_cosine.cpp`](cpp/hybrid_cosine.cpp) | 0.963 | 0.764 |
| User-based, 75 nearest neighbours | [`user_knn.cpp`](cpp/user_knn.cpp) | 0.982 | 0.782 |
| Baseline: the item's average rating | – | 0.987 | 0.789 |

Each method takes well under a second on this data.

## How it works

1. Build a user × item table from the known ratings.
2. Measure the cosine similarity between users and between items.
3. Predict a missing rating from similar users (user-based) and from similar items (item-based).
4. The hybrid versions average the two predictions.

The best version first subtracts each user's and each item's average rating. Some people rate everything high and others rate everything low, so this compares what they prefer instead of how generous they are.

## Run it

You need a C++17 compiler. `evaluate.py` needs only Python 3.

```bash
cd cpp
g++ -O2 -std=c++17 hybrid_mean_centered.cpp -o hybrid_mean_centered
./hybrid_mean_centered sample_data.txt > predictions.txt
python evaluate.py sample_data.txt predictions.txt
```

The input has a training part (`user item rating`) and a test part (`user item`, plus the real rating if you want to use `evaluate.py`):

```
train dataset
1 101 5.0
1 102 3.0
test dataset
2 101 4.5
```

`sample_data.txt` is a tiny made-up example. The dataset behind the results came with a university course, so it is not included here.

## Python notebook

[`recommendation_system.ipynb`](recommendation_system.ipynb) runs the plain cosine hybrid with PyTorch and pandas on 6 ratings, small enough to check by hand. GitHub shows it with its results. To run it yourself:

```bash
pip install -r requirements.txt
jupyter notebook recommendation_system.ipynb
```

## Limitations

- It cannot say much about a new user or item without ratings, and falls back to a neutral value.
- Every pair of users and items is compared in the hybrid versions, so they would be slow and use a lot of memory on much larger data.
- Results come from one fixed train/test split. The 75 neighbours were not tuned here.

## Author

Helia Faghihpour
