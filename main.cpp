#include <iostream>
#include <chrono>
#include <fstream>

#include "randomSystem.hpp"

int main() {
    // Input a random system with a given number of fermions N and 1p-states M, also specify a random seed
    unsigned int N, M, seed;
    double g;
    std::cout << "Enter the number of fermions (N): ";
    std::cin >> N;
    std::cout << "Enter the number of 1p-states (M): ";
    std::cin >> M;
    std:: cout << "Enter g: ";
    std::cin >> g;
    std::cout << "Enter the random seed: ";
    std::cin >> seed;

    randomSystem sys(N, M, g, seed);

    // Save the system to a JSON file for SDPT3
    // sys.saveToSDPT3Json("system_SDPT3.json");

    // Print the system information
    sys.printSystem();

    bool running = true;

    while (running)
    {
        std::cout << "1. Load T and V from csv" << std::endl;
        std::cout << "2. Calculate exact eigenvalues" << std::endl;
        std::cout << "3. Perform Potential Reduction Method" << std::endl;
        std::cout << "4. Perform Projection Method" << std::endl;
        std::cout << "5. Perform Projection Method with exact projections" << std::endl;
        std::cout << "6. Perform ADMM Method" << std::endl;
        std::cout << "7. Test the closest PSD matrix with trace and norm constraints" << std::endl;
        std::cout << "8. Perform closest PSD matrix with trace and norm constraints" << std::endl;
        std::cout << "9. Run importance comparison of different methods" << std::endl;
        std::cout << "10. Run Exact eigenvalue and Lanczos comparison" << std::endl;
        std::cout << "11. Run PR and ED comparison" << std::endl;
        std::cout << "12. Run PR and ED comparison for multiple g values" << std::endl;
        std::cout << "13. Run Projection Method for multiple alpha values" << std::endl;
        std::cout << "14. Run Projection Method for multiple step sizes" << std::endl;
        std::cout << "15. Run saturation ratios comparison for multiple M values" << std::endl;
        std::cout << "16. Run bond-length comparison (H6_bond_lengths)" << std::endl;
        std::cout << "17. Run geminals comparison" << std::endl;
        std::cout << "18. Exit" << std::endl;

        int choice;
        std::cin >> choice;

        switch (choice) {
            case 1: {
                sys.loadFromCSV("T_matrix.csv", "V_tensor_flat.csv");

                bool loadEnuclear = false;
                std::cout << "Load nuclear repulsion energy? (0 for no, 1 for yes): ";
                std::cin >> loadEnuclear;
                if (loadEnuclear) {
                    sys.loadFromCSVEnuc("E_nuc.csv");
                }

                break;
            }
            case 2: {
                sys.diagonalizeH();
                sys.saveToJson("exactSol.json");
                break;
            }
            case 3: {
                sys.performPotentialReduction();
                sys.saveToJsonPR("potentialReduction.json");
                break;
            }
            case 4: {
                double alpha = 1e-3;
                sys.performProjectionMethod_Dykstra(alpha, 1e-3, 1e-3);
                sys.saveToJsonProjection("projectionMethod.json");
                break;
            }

            case 5: {
                double alpha = 1e-3;
                sys.performProjectionMethod_Dykstra_ExactProjection(alpha, 1e-3, 1e-3);
                sys.saveToJsonProjection("projectionMethod_exact.json");
                break;
            }

            case 6: {
                double alpha = 0.0;
                double rho = 1.0;

                bool norm = false;
                std::cout << "Use the norm condition? (0 for no, 1 for yes): ";
                std::cin >> norm;
                bool FrankWolfe = false;
                std::cout << "Use Frank-Wolfe for the projection? (0 for no, 1 for yes): ";
                std::cin >> FrankWolfe;

                sys.performADMM(alpha, rho, 1e-5, 10.0, 2.0, 100000, norm, FrankWolfe);

                if (norm) {
                    sys.saveToJsonADMM("ADMM_norms.json");
                } else {
                    sys.saveToJsonADMM("ADMM.json");
                }

                break;
            }

            case 7: {
                unsigned int n_tests;
                std::cout << "Enter the number of tests to run: ";
                std::cin >> n_tests;
                bool test_result = sys.test_getFClosestNorm(n_tests);
                if (test_result) {
                    std::cout << "All tests passed!" << std::endl;
                } else {
                    std::cout << "Some tests failed." << std::endl;
                }
                break;
            }

            case 8: {
                double alpha = 1e-3;
                sys.getClosestGamma(alpha);
                sys.saveToJsonClosestGamma("closestGamma.json");
                break;
            }

            case 9: {
                sys.calcSmallestEigenval("ADMM", "smallestEigenval_ADMM.json");
                sys.calcSmallestEigenval("Projection", "smallestEigenval_Projection.json");
                sys.calcSmallestEigenval("SDP", "smallestEigenval_SDP.json");
                break;
            }

            case 10: {
                unsigned int Dmin;
                unsigned int Dmax;
                unsigned int n;
                std::cout << "Enter the minimum dimension (Dmin): ";
                std::cin >> Dmin;
                std::cout << "Enter the maximum dimension (Dmax): ";
                std::cin >> Dmax;
                std::cout << "Enter the number of points (n): ";
                std::cin >> n;

                sys.compareLanczosToExact(Dmin, Dmax, n);
                break;
            }

            case 11: {
                // Inputs for the comparison
                unsigned int M_min;
                unsigned int M_max;
                unsigned int M_step;
                std::cout << "Enter the minimum number of 1p-states (M_min): ";
                std::cin >> M_min;
                std::cout << "Enter the maximum number of 1p-states (M_max): ";
                std::cin >> M_max;
                std::cout << "Enter the step size for 1p-states (M_step): ";
                std::cin >> M_step;

                sys.runExactDiagAndSDPMultiple(N, g, M_min, M_max, M_step);
                break;
            }
            case 12: {
                // Inputs for the comparison
                double g_min;
                double g_max;
                double n_g;
                std::cout << "Enter the minimum value of g (g_min): ";
                std::cin >> g_min;
                std::cout << "Enter the maximum value of g (g_max): ";
                std::cin >> g_max;
                std::cout << "Enter the number of g values (n_g): ";
                std::cin >> n_g;

                n_g = std::round(n_g);
                if (n_g < 1) {
                    std::cerr << "Invalid number of g values." << std::endl;
                    break;
                }

                sys.runExactDiagAndSDPMultipleG(N, M, g_min, g_max, n_g);
                break;
            }
            case 13: {
                // Inputs for the comparison
                double alpha_min;
                double alpha_max;
                double n_alpha;
                std::cout << "Enter the minimum value of alpha (alpha_min): ";
                std::cin >> alpha_min;
                std::cout << "Enter the maximum value of alpha (alpha_max): ";
                std::cin >> alpha_max;
                std::cout << "Enter the number of alpha values (n_alpha): ";
                std::cin >> n_alpha;

                n_alpha = std::round(n_alpha);
                if (n_alpha < 1) {
                    std::cerr << "Invalid number of alpha values." << std::endl;
                    break;
                }

                sys.runProjectionMethodMultipleAlphas(N, M, g, alpha_min, alpha_max, n_alpha);
                break;
            }
            case 14: {
                // Inputs for the comparison
                double step_size_min;
                double step_size_max;
                unsigned int n_step_sizes;
                std::cout << "Enter the minimum value of step size (step_size_min): ";
                std::cin >> step_size_min;
                std::cout << "Enter the maximum value of step size (step_size_max): ";
                std::cin >> step_size_max;
                std::cout << "Enter the number of step sizes (n_step_sizes): ";
                std::cin >> n_step_sizes;

                if (n_step_sizes < 1) {
                    std::cerr << "Invalid number of step sizes." << std::endl;
                    break;
                }

                sys.runProjectionMethodMultipleStepSizes(N, M, g, 1e-3, step_size_min, step_size_max, n_step_sizes);
                break;
            }

            case 15: {
                unsigned int M_min;
                unsigned int M_max;
                unsigned int M_step;
                std::cout << "Enter the minimum number of 1p-states (M_min): ";
                std::cin >> M_min;
                std::cout << "Enter the maximum number of 1p-states (M_max): ";
                std::cin >> M_max;
                std::cout << "Enter the step size for 1p-states (M_step): ";
                std::cin >> M_step;

                sys.runSaturationRatiosMultiple(N, g, M_min, M_max, M_step);
                break;
            }

            case 16: {
                sys.runBondLengthComparison();
                break;
            }

            case 17: {
                unsigned int M_min;
                unsigned int M_max;
                unsigned int M_step;
                double alpha;
                std::cout << "Enter the minimum number of 1p-states (M_min): ";
                std::cin >> M_min;
                std::cout << "Enter the maximum number of 1p-states (M_max): ";
                std::cin >> M_max;
                std::cout << "Enter the step size for 1p-states (M_step): ";
                std::cin >> M_step;
                std::cout << "Enter the value of alpha: ";
                std::cin >> alpha;
                sys.runGeminalsComparison(N, g, M_min, M_max, M_step, alpha);
                break;
            }

            case 18: {
                running = false;
                break;
            }
            default:
                std::cout << "Invalid choice." << std::endl;
        }
    }

    return 0;
}