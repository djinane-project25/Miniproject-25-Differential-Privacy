Project 25: Experimental Study of Differential Privacy Through Noise Addition

1. Project Overview

This project presents an experimental study of Differential Privacy through noise addition in a medical data scenario.
The main objective is to understand how adding random noise to statistical results can protect individual privacy while maintaining useful and accurate information.
The experiment uses synthetic patient data, not real medical records.

2. Objectives

- Understand the concept of Differential Privacy.
- Study the effect of noise addition on data privacy.
- Compare different privacy levels (Epsilon values).
- Evaluate the accuracy and utility of the results.
- Visualize the relationship between privacy and data accuracy.

3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib

4. Project Structure

Project-25/
│
├── project25_differential_privacy.py
│
├── outputs/
│   ├── Generated graphs and results
│
└── README.md

5. Methodology

The experiment generates a synthetic dataset containing 1,000 patients with glucose measurements.
The Laplace mechanism is used to add random noise to the calculated mean glucose level.
Different Epsilon (ε) values are tested to observe their impact on privacy and accuracy.
The experiment is repeated 500 times to study the variation in results.

6. How to Run the Project

First, install the required libraries:
pip install numpy pandas matplotlib
Then run the Python script:
python project25_differential_privacy.py

7. Results and Analysis

The experiment demonstrates the trade-off between privacy and data utility:

- Lower Epsilon values provide stronger privacy but introduce more noise.
- Higher Epsilon values introduce less noise and generally provide more accurate results.
- The generated graphs help visualize the relationship between privacy and accuracy.

8. Important Note
This project is an educational demonstration using synthetic medical data.
It does not use real patient information and is not intended for clinical applications.
The formal Differential Privacy guarantee applies to the specified bounded mean query under the assumptions described in the project.
9. Conclusion
This project demonstrates how Differential Privacy can help protect sensitive medical information through noise addition while preserving the usefulness of statistical analysis.


Course: Security and Privacy ( Medicine – Big Data)
