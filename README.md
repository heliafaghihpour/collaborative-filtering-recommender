# Collaborative Filtering Recommender

A small notebook that predicts how a user would rate an item they have not rated yet, using PyTorch and pandas. It shows each step of collaborative filtering on a sample small enough to check by hand.

## How it works

1. Build a user × item matrix from the known ratings.
2. Measure the cosine similarity between users, and between items.
3. Make two estimates for each missing rating:
   - **User-based:** what similar users gave this item
   - **Item-based:** what this user gave to similar items
4. Average the two estimates. If there are no similar ratings to learn from, use a neutral 3.5.

## Results

| User | Item | User-based | Item-based | Prediction |
|---:|---:|---:|---:|---:|
| 1 | 103 | 2.0 | 5.0 | **3.5** |
| 2 | 104 | – | – | **3.5** (default) |
| 3 | 101 | 5.0 | 5.0 | **5.0** |

User 2 and user 3, the only person who rated item 104, have no items in common. That leaves nothing to compare, so the default is used.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook recommendation_system.ipynb
```

GitHub also shows the notebook with its results, so you can read it without installing anything.

## Limitations

- The sample has only 3 users, 4 items and 6 ratings. It demonstrates the method, and says nothing about accuracy on real data.
- Ratings are not adjusted for users who generally rate high or low.
- Unrated items count as 0 in the cosine similarity, which is simple but lowers the similarity between users who share few items.

## Author

Helia Faghihpour
