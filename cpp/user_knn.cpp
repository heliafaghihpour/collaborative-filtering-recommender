// User-based k-nearest-neighbours collaborative filtering (k = 75) with cosine
// similarity. Similarities are cached because many predictions share users.
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <map>
#include <cmath>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <utility>

using namespace std;

struct pair_hash {
    template <class T1, class T2>
    size_t operator()(const pair<T1, T2>& p) const {
        auto hash1 = hash<T1>()(p.first);
        auto hash2 = hash<T2>()(p.second);
        return hash1 ^ (hash2 << 1);
    }
};

static unordered_map<pair<int, int>, double, pair_hash> similarity_cache;
static unordered_map<int, unordered_map<int, double>> user_ratings;
static unordered_map<int, double> user_norms;
static unordered_map<int, vector<pair<int, double>>> movie_users;

double cosine_similarity(int userA, int userB);
vector<double> predict(int k, const vector<pair<int, int>>& test_data);

int main(int argc, char* argv[]) {
    unordered_map<pair<int, int>, double, pair_hash> train_data;
    vector<pair<int, int>> test_data;

    // Read from the file given on the command line, or from standard input.
    ifstream file;
    if (argc > 1) {
        file.open(argv[1]);
        if (!file.is_open()) {
            cerr << "Could not open " << argv[1] << "\n";
            return 1;
        }
    }
    istream& input = (argc > 1) ? static_cast<istream&>(file) : cin;

    string line;
    bool is_test = false;

    while (getline(input, line)) {
        // Files saved on Windows end each line with \r, so remove it first.
        if (!line.empty() && line.back() == '\r') line.pop_back();

        if (line == "train dataset") {
            is_test = false;
            continue;
        }
        if (line == "test dataset") {
            is_test = true;
            continue;
        }

        stringstream ss(line);
        int user_id;
        int movie_id;
        double rating;

        if (is_test) {

            if (!(ss >> user_id >> movie_id)) continue;
            test_data.push_back({ user_id, movie_id });
        }
        else {

            if (!(ss >> user_id >> movie_id >> rating)) continue;
            train_data[{user_id, movie_id}] = rating;
        }
    }

    for (auto& kv : train_data) {
        int user = kv.first.first;
        int movie = kv.first.second;
        double rating = kv.second;
        user_ratings[user][movie] = rating;
        movie_users[movie].push_back({ user, rating });
    }

    for (auto& ur : user_ratings) {
        double sum_sq = 0.0;
        for (auto& mr : ur.second) sum_sq += mr.second * mr.second;
        user_norms[ur.first] = sqrt(sum_sq);
    }

    vector<double> answers = predict(75, test_data);

    for (size_t i = 0; i < answers.size(); i++) {
        cout << answers[i] << endl;
    }

    return 0;
}

double cosine_similarity(int userA, int userB) {

    double normA = user_norms[userA];
    double normB = user_norms[userB];

    if (normA == 0.0 || normB == 0.0) return 0.0;

    const auto& ratingsA = user_ratings[userA];
    const auto& ratingsB = user_ratings[userB];

    const auto& smaller = (ratingsA.size() < ratingsB.size()) ? ratingsA : ratingsB;
    const auto& larger = (ratingsA.size() < ratingsB.size()) ? ratingsB : ratingsA;

    double dot_product = 0.0;
    for (const auto& item_rating : smaller) {
        int item = item_rating.first;
        double rA = item_rating.second;
        auto it = larger.find(item);
        if (it != larger.end()) {
            double rB = it->second;
            dot_product += rA * rB;
        }
    }

    if (dot_product == 0.0) return 0.0;

    double sim = dot_product / (normA * normB);
    return sim;
}

vector<double> predict(int k, const vector<pair<int, int>>& test_data) {
    vector<double> predictions;
    predictions.reserve(test_data.size());

    for (const auto& testpair : test_data) {
        int target_user = testpair.first;
        int target_movie = testpair.second;

        const auto& candidates = movie_users[target_movie];

        vector<pair<double, int>> similarities;
        similarities.reserve(candidates.size());

        for (auto& c : candidates) {
            int neighbor = c.first;
            if (neighbor == target_user) continue;

            pair<int, int> user_pair = (target_user < neighbor) ? make_pair(target_user, neighbor) : make_pair(neighbor, target_user);

            double sim;
            auto cache_it = similarity_cache.find(user_pair);
            if (cache_it == similarity_cache.end()) {
                sim = cosine_similarity(target_user, neighbor);
                similarity_cache[user_pair] = sim;
            }
            else {
                sim = cache_it->second;
            }

            if (sim > 0.0) {
                similarities.push_back({ sim, neighbor });
            }
        }

        if ((int)similarities.size() > k) {
            nth_element(similarities.begin(), similarities.begin() + k, similarities.end(), greater<>());
            similarities.resize(k);
        }
        else {
            sort(similarities.begin(), similarities.end(), greater<>());
        }

        double numerator = 0.0;
        double denominator = 0.0;

        for (const auto& sim_pair : similarities) {
            double similarity = sim_pair.first;
            int neighbor_user = sim_pair.second;

            const auto& nr = user_ratings[neighbor_user];
            auto it = nr.find(target_movie);
            if (it != nr.end()) {
                numerator += similarity * it->second;
                denominator += abs(similarity);
            }
        }

        double predicted = (denominator > 0.0) ? (numerator / denominator) : 3.0;
        predictions.push_back(predicted);
    }

    return predictions;
}
