### Short Answer Reflection

Question 1:
Look at your Confusion Matrix. How many False Negatives (patients who actually have diabetes, but the model predicted they do not) did your model produce?

Answer:
Based on the Confusion Matrix, the model produced exactly 25 False Negatives (located in the lower-left cell of the matrix: row 2, column 1). These are the 25 patients who actually have diabetes (Outcome 1), but were incorrectly predicted as healthy (Outcome 0) by the model.

Question 2:
In the context of the Breast Cancer dataset, a False Negative is extremely dangerous (telling a patient they are cancer-free when they actually have cancer). In the context of this Diabetes dataset, what are the real-world consequences of a False Negative versus a False Positive?

Answer:
- Consequences of a False Negative (FN): This is the most dangerous clinical error. A patient with actual diabetes is told they are completely healthy. As a result, they will not receive medical treatment or lifestyle adjustments. Over time, unmanaged blood sugar levels can lead to severe, irreversible complications such as cardiovascular disease, nerve damage (neuropathy), kidney failure, or vision loss.
- Consequences of a False Positive (FP): A healthy patient is falsely classified as having diabetes. The real-world consequence is temporary psychological stress and anxiety for the patient. They will be sent for further diagnostic medical tests (like an HbA1c blood test). While this consumes extra healthcare resources and time, subsequent tests will quickly clear up the mistake, making it far less critical to human life than an overlooked case (False Negative).
- Switching to the required 75/25 split has increased the absolute number of test data points. Although the number of false negatives fluctuates minimally, the relative rate of missed patients has improved.
- Handling Invalid Zero Values (Imputation): The raw dataset contains several missing values hidden as '0' in critical biological columns like Insulin, BMI, Glucose, and BloodPressure. Leaving these zeros in the dataset severely distorts the model's coefficients. Replacing these zeros with the median value of the respective class (Outcome-based imputation) feeds the Logistic Regression with biologically plausible data, increasing the model's mathematical separation power.
- Feature Scaling (StandardScaler): Logistic Regression is highly sensitive to different feature scales (e.g., Insulin values up to 800 vs. Pedigree Function below 2.5). Implementing a StandardScaler (ensuring a mean of 0 and variance of 1) creates a symmetrical gradient descent landscape. This prevents large-scale features from dominating the weights and improves overall optimization.
- Custom Probability Thresholds: By default, the model splits predictions at a 0.50 (50%) threshold. In a medical screening context, it is crucial to lower this threshold (e.g., to 0.42). While a higher threshold makes the model conservative and increases absolute False Negatives, lowering the threshold forces the model to be more defensive. This directly improves the Recall (Sensitivity) for Diabetes, catching more true positive cases early and forcing the dangerous False Negatives down.