import hashlib
from pathlib import Path

import joblib

from smishing.data import model_text
from smishing.evaluation import apply_platt
from smishing.normalize import normalize
from smishing.pii import mask


class Scorer:
    def __init__(self, path):
        bundle = joblib.load(path)
        self.model, self.platt = bundle["model"], bundle["platt"]
        self.block, self.review = bundle["block"], bundle["review"]
        self.version = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
        self("Bom dia")

    def __call__(self, text):
        masked = mask(normalize(text))
        risk = float(apply_platt(self.platt, self.model.decision_function(model_text([masked])))[0])
        return masked, risk

    def decide(self, risk):
        return "block" if risk >= self.block else "review" if risk >= self.review else "deliver"
