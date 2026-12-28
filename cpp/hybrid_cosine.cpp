// Hybrid collaborative filtering: the average of a user-based and an item-based
// prediction, both using plain cosine similarity.
#include <iostream>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <string>
#include <fstream>

using namespace std;

struct TrainEntry {
    int UserID;
    int ItemID;
    double Rating;
};

struct TestEntry {
    int UserID;
    int ItemID;
    double Predicted;
};

double cosine_similarity(const vector<double>& vec1, const vector<double>& vec2) {
    double dot_product = 0.0;
    double norm_vec1 = 0.0;
    double norm_vec2 = 0.0;

    for (size_t i = 0; i < vec1.size(); ++i) {
        dot_product += vec1[i] * vec2[i];
        norm_vec1 += vec1[i] * vec1[i];
        norm_vec2 += vec2[i] * vec2[i];
    }

    if (norm_vec1 == 0.0 || norm_vec2 == 0.0)
        return 0.0;

    return dot_product / (sqrt(norm_vec1) * sqrt(norm_vec2));
}

int main(int argc, char* argv[]) {
    ios::sync_with_stdio(false);
    cin.tie(0);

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
    bool isTrain = false;
    bool isTest = false;

    vector<TrainEntry> train_data;
    vector<TestEntry> test_data;

    unordered_set<int> unique_users;
    unordered_set<int> unique_items;

    while (getline(input, line)) {
        size_t start = line.find_first_not_of(" \t\r\n");
        size_t end = line.find_last_not_of(" \t\r\n");
        if (start == string::npos) continue;
        string trimmed = line.substr(start, end - start + 1);

        if (trimmed == "train dataset") {
            isTrain = true;
            isTest = false;
            continue;
        }
        if (trimmed == "test dataset") {
            isTest = true;
            isTrain = false;
            continue;
        }

        if (isTrain) {
            int u, i;
            double r;
            stringstream ss(trimmed);
            if (!(ss >> u >> i >> r)) {
                continue;
            }
            TrainEntry entry = {u, i, r};
            train_data.push_back(entry);
            unique_users.insert(u);
            unique_items.insert(i);
        }
        else if (isTest) {
            int u, i;
            stringstream ss(trimmed);
            if (!(ss >> u >> i)) {
                continue;
            }
            TestEntry entry = {u, i, 0.0};
            test_data.push_back(entry);
            unique_users.insert(u);
            unique_items.insert(i);
        }
    }

    unordered_map<int, int> user_id_map;
    unordered_map<int, int> item_id_map;

    int idx = 0;
    for (const auto& user : unique_users) {
        user_id_map[user] = idx++;
    }

    int num_users = user_id_map.size();

    idx = 0;
    for (const auto& item : unique_items) {
        item_id_map[item] = idx++;
    }

    int num_items = item_id_map.size();

    vector<vector<double>> user_item_matrix(num_users, vector<double>(num_items, 0.0));
    vector<vector<double>> item_user_matrix(num_items, vector<double>(num_users, 0.0));

    for (const auto& entry : train_data) {
        int user_idx = user_id_map[entry.UserID];
        int item_idx = item_id_map[entry.ItemID];
        user_item_matrix[user_idx][item_idx] = entry.Rating;
        item_user_matrix[item_idx][user_idx] = entry.Rating;
    }

    vector<vector<double>> user_similarity(num_users, vector<double>(num_users, 0.0));
    for (int u1 = 0; u1 < num_users; ++u1) {
        for (int u2 = u1; u2 < num_users; ++u2) {
            double sim = cosine_similarity(user_item_matrix[u1], user_item_matrix[u2]);
            user_similarity[u1][u2] = sim;
            user_similarity[u2][u1] = sim;
        }
    }

    vector<vector<double>> item_similarity(num_items, vector<double>(num_items, 0.0));
    for (int i1 = 0; i1 < num_items; ++i1) {
        for (int i2 = i1; i2 < num_items; ++i2) {
            double sim = cosine_similarity(item_user_matrix[i1], item_user_matrix[i2]);
            item_similarity[i1][i2] = sim;
            item_similarity[i2][i1] = sim;
        }
    }

    for (auto& test_entry : test_data) {
        if (user_id_map.find(test_entry.UserID) == user_id_map.end() ||
            item_id_map.find(test_entry.ItemID) == item_id_map.end()) {
            test_entry.Predicted = 3.5;
            continue;
        }

        int user_idx = user_id_map[test_entry.UserID];
        int item_idx = item_id_map[test_entry.ItemID];

        double user_pred_numerator = 0.0;
        double user_pred_denominator = 0.0;

        for (int other_user = 0; other_user < num_users; ++other_user) {
            if (other_user == user_idx) continue;
            double sim = user_similarity[user_idx][other_user];
            if (sim > 0.0 && user_item_matrix[other_user][item_idx] > 0.0) {
                user_pred_numerator += sim * user_item_matrix[other_user][item_idx];
                user_pred_denominator += sim;
            }
        }

        double user_based_pred = 0.0;
        if (user_pred_denominator > 0.0)
            user_based_pred = user_pred_numerator / user_pred_denominator;

        double item_pred_numerator = 0.0;
        double item_pred_denominator = 0.0;

        for (int other_item = 0; other_item < num_items; ++other_item) {
            if (other_item == item_idx) continue;
            double sim = item_similarity[item_idx][other_item];
            if (sim > 0.0 && user_item_matrix[user_idx][other_item] > 0.0) {
                item_pred_numerator += sim * user_item_matrix[user_idx][other_item];
                item_pred_denominator += sim;
            }
        }

        double item_based_pred = 0.0;
        if (item_pred_denominator > 0.0)
            item_based_pred = item_pred_numerator / item_pred_denominator;

        double final_pred = 0.0;
        int count = 0;
        if (user_based_pred > 0.0) {
            final_pred += user_based_pred;
            count++;
        }
        if (item_based_pred > 0.0) {
            final_pred += item_based_pred;
            count++;
        }
        if (count > 0)
            final_pred /= count;
        else
            final_pred = 3.5;

        final_pred = max(1.0, min(5.0, final_pred));

        test_entry.Predicted = final_pred;
    }

    cout << fixed << setprecision(6);
    for (const auto& test_entry : test_data) {
        cout << test_entry.Predicted << "\n";
    }

    return 0;
}
