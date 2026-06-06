.PHONY: install test lint clean web

install:
	pip install -e ".[test,web]"

test:
	python -m pytest tests/ -v

lint:
	ruff check papyr/ tests/

web:
	streamlit run papyr/web.py

clean:
	rm -rf __pycache__ papyr/__pycache__ tests/__pycache__ .pytest_cache outputs/

run:
	python -m papyr.agent "$(QUERY)"
