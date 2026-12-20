# ANA 680 – Week 2: Breast Cancer ML Deployment

**Shawn D. Jones | National University | Machine Learning Operations**

Educational demonstration: this is not a diagnostic device and must not be used in patient care.

## 1. Model selection and results

Week 1 compared eight classifiers using the same holdout split. XGBoost was the top performer at 97.08% accuracy. This project retrains the same algorithm using the same nine predictors and a 75/25 stratified split (seed 42). Sixteen rows containing missing values and the patient ID predictor are excluded. Training rows: 512; testing rows: 171.

| Evaluation measure | Result |
|---|---:|
| Accuracy | 97.08% |
| Benign classified benign | 106 |
| Benign classified malignant | 5 |
| Malignant classified benign | 0 |
| Malignant classified malignant | 60 |

Confusion matrix uses rows for actual labels and columns for predicted labels, ordered benign (2), malignant (4). This is a reproduction of a single historical holdout, not independent clinical validation. No real patient data should be entered into the demonstration.

## 2. Project structure

- `train_model.py`: prepares the dataset, retrains XGBoost, evaluates the model, and generates the pickle.
- `schema.py`: consistent feature order and label mapping.
- `models/breast_cancer_model.pkl`: fitted model artifact.
- `models/metrics.json`: evaluation results.
- `app.py`: Flask prediction and health-check endpoints.
- `templates/index.html`: nine-feature form and validation feedback.
- `tests/test_app.py`: five automated Flask tests.
- `requirements.txt`, `requirements-dev.txt`, `.python-version`: environment definitions.
- `Procfile`: Gunicorn production start command.
- `.github/workflows/deploy.yaml`: GitHub Actions test and deployment workflow.

## 3. Run on a Windows laptop

Extract the ZIP. Open PowerShell or the VS Code terminal in the extracted project folder (the folder containing app.py). Python 3.12 and Git should be installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe app.py
```

Visit http://127.0.0.1:5000. Example benign class inputs (in form order): 5, 1, 1, 1, 2, 1, 3, 1, 1. Example malignant class inputs: 8, 10, 10, 8, 7, 10, 9, 7, 1. These are educational examples only. Press Ctrl+C in the terminal to stop the server.

For macOS/Linux, use `python3.12 -m venv .venv` followed by `.venv/bin/python` in place of the Windows interpreter command.

## 4. Create GitHub repository and Heroku app

1. Sign into GitHub and create an empty repository named `ANA680-Breast-Cancer-ML-Deployment`. Do not initialize it with README, license or .gitignore. Keep it private unless your instructor requires a public repository; ensure your instructor can access the submission.
2. Sign into Heroku. Create a **Cedar-generation** app with a unique app name; confirm any associated hosting charges before provisioning. Select the Python buildpack if not automatically detected. This project uses the classic Heroku Git push deployment method.
3. In the GitHub repository, go to Settings → Secrets and variables → Actions → Secrets. Create a repository secret named `HEROKU_API_KEY` containing an authorized Heroku deployment API token. Never paste the token in source code, chat or committed files.
4. Under Actions → Variables, create a repository variable named `HEROKU_APP_NAME` with your exact Heroku app name.
5. In PowerShell, from the extracted project root:

```powershell
git init -b main
git add .
git commit -m "Week 2: XGBoost Flask model deployment"
git remote add origin https://github.com/YOUR_USERNAME/ANA680-Breast-Cancer-ML-Deployment.git
git push -u origin main
```

Replace YOUR_USERNAME with your GitHub username. Authenticate using Git's normal sign-in prompt. If you already have an initialized repository, inspect existing remotes and branches before changing them.

## 5. Verify CI/CD and submit

Open GitHub Actions and select the latest **Test and deploy to Heroku** run. The workflow installs pinned dependencies, tests the committed pickle, retrains the same model and verifies its accuracy and prediction endpoints, then deploys the committed source only if tests pass on the main branch. Heroku builds the app and uses Gunicorn to serve it.

The workflow's first live run depends on your own Heroku app, API key, repository permissions and active hosting plan. Check the build and runtime logs if it fails. Do not share secrets.

Once deployed:
- Copy the actual web URL from your Heroku app dashboard; do not guess the domain.
- Visit the live URL and submit the sample feature values above.
- Check the same URL with /health appended. It should return {"model":"XGBoost","status":"ok"}.
- Capture the successful GitHub Actions run and the live form/prediction for your own submission evidence.
- Submit the actual GitHub repository URL and live Heroku web URL through Brightspace.

## References

Wolberg, W. (1990). *Breast Cancer Wisconsin (Original)* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HP4Z

The original database was contributed by Dr. William H. Wolberg of the University of Wisconsin Hospitals, Madison. The included CSV is the saved Week 1 educational dataset; source data are licensed CC BY 4.0: https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original

Heroku. (n.d.). *Deploying with Git*. https://devcenter.heroku.com/articles/git

Heroku. (n.d.). *Heroku CLI authentication*. https://devcenter.heroku.com/articles/authentication

Heroku. (n.d.). *Heroku Python support reference*. https://devcenter.heroku.com/articles/python-support

GitHub. (n.d.). *Using secrets in GitHub Actions*. https://docs.github.com/en/actions/security-for-github-actions/security-guides/using-secrets-in-github-actions
