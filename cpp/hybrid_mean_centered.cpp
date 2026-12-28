// Hybrid collaborative filtering with mean-centred ratings: each user's and item's
// average is removed first, so generous and strict raters can be compared fairly.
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

double mean_centered_cosine_similarity(const vector<double>& vec1, const vector<double>& vec2) {
    double dot_product = 0.0;
    double norm_vec1 = 0.0;
    double norm_vec2 = 0.0;

    for (size_t i = 0; i < vec1.size(); ++i) {
        dot_product += vec1[i] * vec2[i];
        norm_vec1 += vec1[i] * vec1[i];
        norm_vec2 += vec2[i] * vec2[i];
    }

    if (norm_vec1 == 0.0 || norm_vec2 == 0.0) {
        return 0.0;
    }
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
            TrainEntry entry = { u, i, r };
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
            TestEntry entry = { u, i, 0.0 };
            test_data.push_back(entry);
            unique_users.insert(u);
            unique_items.insert(i);
        }
    }

    unordered_map<int, int> user_id_map;
    unordered_map<int, int> item_id_map;

    int idx = 0;
    for (int user : unique_users) {
        user_id_map[user] = idx++;
    }
    int num_users = user_id_map.size();

    idx = 0;
    for (int item : unique_items) {
        item_id_map[item] = idx++;
    }
    int num_items = item_id_map.size();

    vector<vector<double>> user_item_matrix(num_users, vector<double>(num_items, 0.0));

    vector<double> sum_user_ratings(num_users, 0.0);
    vector<int>    count_user_ratings(num_users, 0);
    vector<double> sum_item_ratings(num_items, 0.0);
    vector<int>    count_item_ratings(num_items, 0);

    for (auto& entry : train_data) {
        int uidx = user_id_map[entry.UserID];
        int iidx = item_id_map[entry.ItemID];
        user_item_matrix[uidx][iidx] = entry.Rating;

        sum_user_ratings[uidx] += entry.Rating;
        count_user_ratings[uidx]++;
        sum_item_ratings[iidx] += entry.Rating;
        count_item_ratings[iidx]++;
    }

    vector<double> user_avg(num_users, 0.0);
    vector<double> item_avg(num_items, 0.0);

    for (int u = 0; u < num_users; ++u) {
        if (count_user_ratings[u] > 0) {
            user_avg[u] = sum_user_ratings[u] / count_user_ratings[u];
        }
        else {

            user_avg[u] = 3.5;
        }
    }
    for (int i = 0; i < num_items; ++i) {
        if (count_item_ratings[i] > 0) {
            item_avg[i] = sum_item_ratings[i] / count_item_ratings[i];
        }
        else {

            item_avg[i] = 3.5;
        }
    }

    vector<vector<double>> user_mean_centered(num_users, vector<double>(num_items, 0.0));
    vector<vector<double>> item_mean_centered(num_items, vector<double>(num_users, 0.0));

    for (int u = 0; u < num_users; ++u) {
        for (int i = 0; i < num_items; ++i) {
            if (user_item_matrix[u][i] > 0.0) {

                user_mean_centered[u][i] = user_item_matrix[u][i] - user_avg[u];
            }
            else {
                user_mean_centered[u][i] = 0.0;
            }
        }
    }

    for (int i = 0; i < num_items; ++i) {
        for (int u = 0; u < num_users; ++u) {
            if (user_item_matrix[u][i] > 0.0) {

                item_mean_centered[i][u] = user_item_matrix[u][i] - item_avg[i];
            }
            else {
                item_mean_centered[i][u] = 0.0;
            }
        }
    }

    vector<vector<double>> user_similarity(num_users, vector<double>(num_users, 0.0));
    for (int u1 = 0; u1 < num_users; ++u1) {
        for (int u2 = u1; u2 < num_users; ++u2) {
            double sim = mean_centered_cosine_similarity(user_mean_centered[u1],
                user_mean_centered[u2]);
            user_similarity[u1][u2] = sim;
            user_similarity[u2][u1] = sim;
        }
    }

    vector<vector<double>> item_similarity(num_items, vector<double>(num_items, 0.0));
    for (int i1 = 0; i1 < num_items; ++i1) {
        for (int i2 = i1; i2 < num_items; ++i2) {
            double sim = mean_centered_cosine_similarity(item_mean_centered[i1],
                item_mean_centered[i2]);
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

        int uidx = user_id_map[test_entry.UserID];
        int iidx = item_id_map[test_entry.ItemID];

        double numerator = 0.0;
        double denominator = 0.0;
        for (int other_user = 0; other_user < num_users; ++other_user) {
            if (other_user == uidx) continue;
            double sim = user_similarity[uidx][other_user];

            if (sim > 0.0 && user_item_matrix[other_user][iidx] > 0.0) {

                double diff = user_item_matrix[other_user][iidx] - user_avg[other_user];
                numerator += sim * diff;
                denominator += fabs(sim);
            }
        }
        double user_based_pred = user_avg[uidx];
        if (denominator > 0.0) {
            user_based_pred += (numerator / denominator);
        }

        numerator = 0.0;
        denominator = 0.0;
        for (int other_item = 0; other_item < num_items; ++other_item) {
            if (other_item == iidx) continue;
            double sim = item_similarity[iidx][other_item];

            if (sim > 0.0 && user_item_matrix[uidx][other_item] > 0.0) {
                double diff = user_item_matrix[uidx][other_item] - item_avg[other_item];
                numerator += sim * diff;
                denominator += fabs(sim);
            }
        }
        double item_based_pred = item_avg[iidx];
        if (denominator > 0.0) {
            item_based_pred += (numerator / denominator);
        }

        double final_pred = (user_based_pred + item_based_pred) / 2.0;

        final_pred = max(1.0, min(5.0, final_pred));

        test_entry.Predicted = final_pred;
    }

    cout << fixed << setprecision(6);
    for (auto& test_entry : test_data) {
        cout << test_entry.Predicted << "\n";
    }

    return 0;
}
