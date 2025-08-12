PY ?= python
VENV ?= .venv

all: venv install run

venv:
	$(PY) -m venv $(VENV)

install:
	. $(VENV)/bin/activate && pip install -r requirements.txt

run:
	. $(VENV)/bin/activate && $(PY) pbc_surv_tcav.py
