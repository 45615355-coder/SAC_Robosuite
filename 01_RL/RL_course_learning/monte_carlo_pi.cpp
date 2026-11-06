#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <ctime>

int main() {
    // 1. Specify the sample count n and reset the counter m.
    long long n;
    std::cout << "Enter sample count n: ";
    if (!(std::cin >> n) || n <= 0) {
        std::cout << "n must be a positive integer.\n";
        return 1;
    }
    long long m = 0;

    std::srand(static_cast<unsigned int>(std::time(0)));

    // 2. Sample points uniformly in the square [-1, 1] x [-1, 1].
    for (long long i = 0; i < n; ++i) {
        double x = 2.0 * std::rand() / RAND_MAX - 1.0;
        double y = 2.0 * std::rand() / RAND_MAX - 1.0;
        if (x * x + y * y <= 1.0) {
            ++m;
        }
    }

    // 3. Estimate pi using the ratio of points inside the circle.
    double pi = 4.0 * m / n;
    std::cout << "Points inside circle: " << m << '\n';
    std::cout << std::setprecision(10) << "Estimated pi: " << pi << '\n';
    return 0;
}
