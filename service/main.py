import os

from service.api import create_app
from service.scorer import Scorer
from service.store import Store

app = create_app(
    lambda: Scorer(os.getenv("MODEL_PATH", "data/model.joblib")),
    Store(os.environ["DATABASE_URL"], review_days=int(os.getenv("REVIEW_DAYS", "30"))),
)
