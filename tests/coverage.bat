@echo off
cd..

CALL .\venv\Scripts\activate.bat

cd src

python -m  pytest --cov-config=../tests/.coveragerc --cov=../src ../tests -p no:warnings > ../tests/coverage.txt

# Coverage check
# > coverage run --source=../src -m pytest ../tests -p no:warnings
# > coverage report -m
# > coverage html -d ../tests/htmlcov

del .coverage
del coverage