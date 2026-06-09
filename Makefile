install:
	pip install -r requirements.txt

format:
	black src api tests

lint:
	ruff check src api tests

test:
	pytest

train:
	python -m src.training.train_model

api:
	uvicorn api.main:app --reload

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

all-checks:
	black src api tests
	ruff check src api tests
	pytest