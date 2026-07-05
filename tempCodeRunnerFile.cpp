#include <iostream>
#include <vector>
using namespace std;

void recoverFromDeadlock(vector<vector<int>> &allocation, vector<vector<int>> &max, vector<int> &available) {
    int n = allocation.size(), m = available.size();
    vector<bool> finish(n, false);

    while (true) {
        vector<vector<int>> need(n, vector<int>(m));
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                need[i][j] = max[i][j] - allocation[i][j];

        bool changed = true;
        while (changed) {
            changed = false;
            for (int i = 0; i < n; i++) {
                if (!finish[i]) {
                    bool canRun = true;
                    for (int j = 0; j < m; j++) {
                        if (need[i][j] > available[j]) {
                            canRun = false;
                            break;
                        }
                    }
                    if (canRun) {
                        for (int j = 0; j < m; j++)
                            available[j] += allocation[i][j];
                        finish[i] = true;
                        changed = true;
                    }
                }
            }
        }

        bool deadlockExists = false;
        for (int i = 0; i < n; i++) {
            if (!finish[i]) {
                deadlockExists = true;
                cout << "Terminating Process P" << i << " to recover from deadlock.\n";
                for (int j = 0; j < m; j++)
                    available[j] += allocation[i][j];
                allocation[i] = vector<int>(m, 0);
                finish[i] = true;
                break;
            }
        }

        if (!deadlockExists) {
            cout << "Deadlock resolved.\n";
            break;
        }
    }
}

int main() {
    vector<vector<int>> allocation = {
        {0, 1, 0},
        {2, 0, 0},
        {3, 0, 2},
        {2, 1, 1},
        {0, 0, 2}
    };

    vector<vector<int>> max = {
        {7, 5, 3},
        {3, 2, 2},
        {9, 0, 2},
        {2, 2, 2},
        {4, 3, 3}
    };

    vector<int> available = {3, 3, 2};

    recoverFromDeadlock(allocation, max, available);
    return 0;
}
