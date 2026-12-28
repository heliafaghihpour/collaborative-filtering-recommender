"""Compare predictions with the real ratings.

Usage: python evaluate.py data.txt predictions.txt [more_predictions.txt ...]

Every line of the test part of data.txt must include the real rating.
"""
import math
import sys


def read_data(path):
    train, test, current = [], [], None
    with open(path) as file:
        for line in file:
            line = line.strip()
            if line == "train dataset":
                current = train
            elif line == "test dataset":
                current = test
            elif line and current is not None:
                user, item, rating = line.split()
                current.append((user, item, float(rating)))
    return train, test


def report(name, predicted, actual):
    if len(predicted) != len(actual):
        sys.exit(f"{name}: {len(predicted)} predictions for {len(actual)} test ratings")
    errors = [p - a for p, a in zip(predicted, actual)]
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    mae = sum(abs(e) for e in errors) / len(errors)
    print(f"{name:<32} RMSE {rmse:.3f}   MAE {mae:.3f}")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    train, test = read_data(sys.argv[1])
    actual = [rating for _, _, rating in test]

    overall = sum(rating for _, _, rating in train) / len(train)
    by_item = {}
    for _, item, rating in train:
        by_item.setdefault(item, []).append(rating)
    averages = {item: sum(r) / len(r) for item, r in by_item.items()}
    report("baseline: item average", [averages.get(i, overall) for _, i, _ in test], actual)

    for path in sys.argv[2:]:
        with open(path) as file:
            report(path, [float(line) for line in file if line.strip()], actual)


if __name__ == "__main__":
    main()
