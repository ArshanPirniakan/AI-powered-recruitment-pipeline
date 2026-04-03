
from dataclasses import dataclass

@dataclass
class Candidate:
    name: str
    resume_text: str
    years_experience: int

    def __post_init__(self):
        if self.years_experience < 0:
            raise ValueError("Experience cannot be negative")
        
from dataclasses import dataclass
from typing import List

@dataclass
class JobPosting:
    title: str
    description: str
    required_keywords: List[str]
    min_experience: int


from abc import ABC, abstractmethod

class BaseScorer(ABC):
    @abstractmethod
    def score(self, candidate, job) -> float:
        pass


# =========================
# recruitiq/scorers/keyword.py
# =========================
from base import BaseScorer

class KeywordScorer(BaseScorer):
    def score(self, candidate, job):
        text = candidate.resume_text.lower()
        matches = sum(1 for kw in job.required_keywords if kw.lower() in text)
        return matches / len(job.required_keywords) if job.required_keywords else 0


# =========================
# recruitiq/scorers/experience.py
# =========================
from .base import BaseScorer

class ExperienceScorer(BaseScorer):
    def score(self, candidate, job):
        if candidate.years_experience >= job.min_experience:
            return 1.0
        return candidate.years_experience / job.min_experience


# =========================
# recruitiq/scorers/semantic.py
# =========================
from .base import BaseScorer
from sentence_transformers import SentenceTransformer, util

class SemanticScorer(BaseScorer):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def score(self, candidate, job):
        emb1 = self.model.encode(candidate.resume_text, convert_to_tensor=True)
        emb2 = self.model.encode(job.description, convert_to_tensor=True)
        similarity = util.cos_sim(emb1, emb2)
        return float(similarity)


# =========================
# recruitiq/pipeline/mixin.py
# =========================
class LoggableMixin:
    def log(self, message):
        print(f"[LOG]: {message}")


# =========================
# recruitiq/pipeline/pipeline.py
# =========================
class ScoringPipeline(LoggableMixin):
    def __init__(self, scorers):
        self.scorers = scorers

    def score_candidate(self, candidate, job):
        scores = {}
        for scorer in self.scorers:
            name = scorer.__class__.__name__
            scores[name] = scorer.score(candidate, job)
        final_score = sum(scores.values()) / len(scores)
        return final_score, scores

    def rank(self, candidates, job):
        results = []
        for c in candidates:
            score, breakdown = self.score_candidate(c, job)
            results.append((c, score, breakdown))
        return sorted(results, key=lambda x: x[1], reverse=True)


# =========================
# recruitiq/pipeline/pool.py
# =========================
class CandidatePool:
    def __init__(self, candidates):
        self._candidates = candidates

    def __iter__(self):
        return iter(self._candidates)

    def __len__(self):
        return len(self._candidates)

    def __getitem__(self, index):
        return self._candidates[index]


# =========================
# recruitiq/reporting/report.py
# =========================
class ReportGenerator:

    @staticmethod
    def generate(results):
        report = []
        for candidate, score, breakdown in results:
            report.append({
                "name": candidate.name,
                "score": round(score, 3),
                "details": breakdown
            })
        return report


# =========================
# recruitiq/cli.py
# =========================
from models.candidate import Candidate
from models.job_posting import JobPosting
from scorers.keyword import KeywordScorer
from scorers.experience import ExperienceScorer
from scorers.semantic import SemanticScorer
from pipeline.pipeline import ScoringPipeline
from reporting.report import ReportGenerator

if __name__ == "__main__":

    job = JobPosting(
        title="Python NLP Engineer",
        description="Looking for Python, NLP, machine learning experience",
        required_keywords=["python", "nlp", "machine learning"],
        min_experience=2
    )

    candidates = [
        Candidate("Alice", "Python NLP engineer with ML experience", 3),
        Candidate("Bob", "Frontend React developer", 1),
        Candidate("Charlie", "Python developer with APIs", 2),
    ]

    pipeline = ScoringPipeline([
        KeywordScorer(),
        ExperienceScorer(),
        SemanticScorer()
    ])

    results = pipeline.rank(candidates, job)
    report = ReportGenerator.generate(results)

    for r in report:
        print(r)


def test_basic():
    from models.candidate import Candidate
    from models.job_posting import JobPosting
    from scorers.keyword import KeywordScorer

    c = Candidate("Test", "python developer", 2)
    j = JobPosting("Dev", "python job", ["python"], 1)

    scorer = KeywordScorer()
    assert scorer.score(c, j) > 0
