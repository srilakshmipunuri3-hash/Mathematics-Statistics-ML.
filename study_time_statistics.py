"""
Mathematics & Statistics for Machine Learning
Study-time Statistics - Week 02

Dataset: self-created synthetic paired observations (8 rows).
No external dataset is required.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

def safe_correlation(x, y):
    """Return None when correlation is undefined due to zero variance."""
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def gradient_descent(x, y, learning_rate, iterations=500):
    """Fit y = weight*x + bias using batch gradient descent and MSE."""
    weight = 0.0
    bias = 0.0
    n = len(x)
    losses = []

    for _ in range(iterations):
        predictions = weight * x + bias
        errors = predictions - y
        loss = float(np.mean(errors ** 2))
        losses.append(loss)

        dw = (2 / n) * np.sum(errors * x)
        db = (2 / n) * np.sum(errors)
        weight -= learning_rate * dw
        bias -= learning_rate * db

    final_loss = float(np.mean((weight * x + bias - y) ** 2))
    return weight, bias, losses, final_loss

def main():
    print("STUDY-TIME STATISTICS")
    print("---------------------")
    print("Study hours:", study_hours.tolist())
    print("Quiz marks:", quiz_marks.tolist())
    print(f"Mean study hours: {np.mean(study_hours):.4f}")
    print(f"Median study hours: {np.median(study_hours):.4f}")
    print(f"Population variance (ddof=0): {np.var(study_hours, ddof=0):.4f}")
    print(f"Sample variance (ddof=1): {np.var(study_hours, ddof=1):.4f}")
    print(f"Population standard deviation: {np.std(study_hours, ddof=0):.4f}")
    print(f"Sample standard deviation: {np.std(study_hours, ddof=1):.4f}")

    vector_a = np.array([1, 2, 3])
    vector_b = np.array([4, 5, 6])
    print("\nVECTOR CALCULATIONS")
    print("-------------------")
    print("Vector A:", vector_a.tolist())
    print("Vector B:", vector_b.tolist())
    print("Dot product:", int(np.dot(vector_a, vector_b)))
    print(f"Covariance (population): {np.cov(study_hours, quiz_marks, ddof=0)[0, 1]:.4f}")
    print(f"Correlation: {safe_correlation(study_hours, quiz_marks):.4f}")

    print("\nOUTLIER TEST")
    print("------------")
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    print(f"Original mean: {np.mean(study_hours):.4f}")
    print(f"Outlier mean: {np.mean(outlier_hours):.4f}")
    print(f"Original median: {np.median(study_hours):.4f}")
    print(f"Outlier median: {np.median(outlier_hours):.4f}")
    print(f"Original population variance: {np.var(study_hours):.4f}")
    print(f"Outlier population variance: {np.var(outlier_hours):.4f}")

    print("\nCONSTANT VECTOR TEST")
    print("--------------------")
    constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    print("Constant vector:", constant.tolist())
    print(f"Standard deviation: {np.std(constant):.4f}")
    constant_corr = safe_correlation(constant, quiz_marks)
    print("Correlation with quiz marks:", constant_corr)
    print("Handled safely: correlation is undefined when one vector has zero variance.")

    # Standardize both variables so the two learning rates can be compared
    # on a stable scale.
    x = (study_hours - np.mean(study_hours)) / np.std(study_hours)
    y = (quiz_marks - np.mean(quiz_marks)) / np.std(quiz_marks)

    print("\nGRADIENT DESCENT")
    print("----------------")
    results = {}
    for rate in (0.01, 0.1):
        weight, bias, losses, final_loss = gradient_descent(x, y, rate)
        results[rate] = losses
        print(f"Learning rate {rate}: final MSE = {final_loss:.8f}, "
              f"weight = {weight:.6f}, bias = {bias:.6f}")

    plt.figure(figsize=(8, 5))
    for rate, losses in results.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_path = OUTPUT_DIR / "loss_vs_iteration.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\nLoss plot saved to: {plot_path.name}")

    print("\nOBSERVATIONS")
    print("------------")
    print("1. The outlier increases the mean and variance much more than the median.")
    print("2. A constant vector has zero standard deviation, so its correlation is undefined.")
    print("3. The learning-rate comparison shows how quickly each setting reduces MSE.")
    print("4. Correlation describes association in this sample; it does not prove causation.")

if __name__ == "__main__":
    main()
