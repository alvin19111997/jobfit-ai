"""Fixed inputs shared by the tests. Change them only together with the golden values."""

PARSED_RESUME = {
    "name": "Test Person",
    "professional_summary": "Data scientist with 2 years of experience building ML models in Python.",
    "skills": ["Python", "SQL", "Pandas", "Scikit-learn", "Docker", "Tableau", "Git", "XGBoost"],
    "experience": [{"job_title": "Data Science Consultant", "company": "Acme",
                    "description": "Built churn models in Python and SQL; improved recall by 12%.",
                    "duration_months": 7}],
    "education": [{"degree": "B.E. Software Engineering", "institution": "Uni", "year": "2021"}],
    "projects": [
        {"title": "Churn Prediction", "description": "XGBoost classifier on 50K customers, 95% accuracy",
         "technologies": ["Python", "Pandas", "Scikit-learn"]},
        {"title": "Loan Default", "description": "Gradient boosting with SQL feature pipeline",
         "technologies": ["SQL", "XGBoost"]},
    ],
    "action_verbs": ["built", "improved", "developed", "designed", "deployed", "led"],
    "keywords": ["machine learning", "python", "sql", "classification", "feature engineering",
                 "xgboost", "pandas", "data analysis", "model evaluation", "statistics", "churn"],
}

RESUME_TEXT = """Test Person
SUMMARY
Data scientist with 2 years of experience building ML models in Python.
EXPERIENCE
- Built churn models in Python and SQL; improved recall by 12%.
- Developed a feature pipeline serving 3 teams.
PROJECTS
- Churn Prediction: XGBoost classifier on 50K customers, 95% accuracy
- Loan Default: gradient boosting with SQL feature pipeline
SKILLS
Python, SQL, Pandas, Scikit-learn, Docker, Tableau, Git, XGBoost
"""

JD_KEYWORDS = ["Python", "SQL", "Docker", "FastAPI", "LLM", "machine learning", "AWS", "pandas"]

GRAMMAR = {"total_errors": 0, "penalty_applied": 0.0}
LOCATION = {"penalty_applied": 0.0}
