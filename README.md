# Study-time Statistics — Mathematics & Statistics for Machine Learning

## Project summary
This practical task uses eight synthetic daily study-hour values and paired quiz marks. It calculates descriptive statistics, vector operations, covariance/correlation, tests an outlier and a constant vector, and compares two gradient-descent learning rates.

## Folder contents
- `study_time_statistics.py` — complete runnable Python implementation.
- `output.txt` — actual terminal output from the run.
- `loss_vs_iteration.png` — generated loss-versus-iteration plot.
- `requirements.txt` — Python dependencies.

## Data provenance
The eight paired observations are a self-created synthetic example based on the sample values in the task description. No external file or dataset was used. The Sheet 3 walkthrough inputs were not available with this submission, so the same published sample inputs were used as the walkthrough baseline.

## Requirements
- Python 3.9 or later
- NumPy
- Matplotlib

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run
Open a terminal in this `week-02` folder and execute:
```bash
python study_time_statistics.py
```
The script prints the calculations and saves/updates `loss_vs_iteration.png` in the same folder.

## Calculation conventions
- Population variance and standard deviation use `ddof=0` (divide by N).
- Sample variance and standard deviation use `ddof=1` (divide by N-1).
- Covariance is reported as population covariance (`ddof=0`).
- Correlation is Pearson correlation. The function returns `None` when either vector has zero standard deviation, avoiding division by zero.
- Gradient descent fits a simple linear model `quiz_marks = weight * study_hours + bias`. Both variables are standardized before training so the learning-rate comparison is numerically stable. Loss is mean squared error (MSE).

## Key observations
1. Replacing the final study-hour value from 5 to 25 raises the mean and population variance substantially, while the median changes little.
2. A constant vector has zero standard deviation; Pearson correlation with it is undefined and is handled safely.
3. Compare the final MSE values and the plotted curves for learning rates 0.01 and 0.1. A larger learning rate can reduce loss faster, but an excessively large rate may overshoot or diverge.
4. Correlation measures association in the selected synthetic observations; it does not establish that study time causes higher marks.

## Walkthrough note
The original Sheet 3 Hands-On Code Walkthrough file was not present in the materials available for this run. This implementation uses the sample data explicitly supplied in the task prompt. If the instructor's Sheet 3 contains additional code or different inputs, reproduce those exact steps in a separate walkthrough section before final submission.
