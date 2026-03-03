# Create virtual environment and install dependencies
venv:
	python3 -m venv venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

# Run the full pipeline
preprocess:
	.venv/bin/python src/preprocess.py

feature_engineering:
	.venv/bin/python src/feature_engineering.py

train:
	.venv/bin/python src/train.py

evaluate:
	.venv/bin/python src/evaluate.py

# Delete the virtual environment
clean:
	rm -rf .venv/
	