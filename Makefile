setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

run-short:
	python -m src.run_experiment --mode both --epochs 3 --num-examples 500 --outdir results

run:
	python -m src.run_experiment --mode both --epochs 3 --outdir results
