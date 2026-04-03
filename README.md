# RecruitIQ

RecruitIQ is a Python-based recruitment pipeline that ranks candidates based on keyword matching, experience, and semantic similarity.

## Requirements

- Python 3.10+
- pip

## Installation

Clone the repository:

git clone <your-repo-link>
cd recruitiq

Install dependencies:

pip install -r requirements.txt

## Run the Project

python main.py

## Notes

- On first run, the NLP model will be downloaded (~90MB), so an internet connection is required.
- If you encounter issues with NLP dependencies, you can disable the SemanticScorer in main.py.
