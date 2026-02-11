venv:
	python3 -m venv venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

preprocess:
	.venv/bin/python src/preprocess.py

train:
	.venv/bin/python src/train.py



score:
	.venv/bin/python src/score.py


predict:
	.venv/bin/python src/predict.py
clean:
	rm -rf .venv/
	