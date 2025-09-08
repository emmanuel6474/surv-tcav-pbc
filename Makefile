.PHONY: venv install run fast codecheck clean distclean

PY=python
VENVDIR=.venv
ACTIVATE=$(VENVDIR)/bin/activate

venv:
	test -d $(VENVDIR) || $(PY) -m venv $(VENVDIR)

install: venv
	. $(ACTIVATE) && pip install -U pip && pip install -r requirements.txt

run:
	. $(ACTIVATE) && python pbc_surv_tcav.py

fast:
	. $(ACTIVATE) && python pbc_surv_tcav.py --repeats 5 --no_shap

codecheck: install
	. $(ACTIVATE) && python pbc_surv_tcav.py --repeats 5 --no_shap

clean:
	rm -rf figures/*.png results/*.csv || true

distclean: clean
	rm -rf $(VENVDIR) __pycache__ .pytest_cache .mypy_cache
