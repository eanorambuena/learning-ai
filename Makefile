.PHONY: install run i

i:
	conda env list | grep -q '^tfenv ' || conda create -y -n tfenv python=3.12
	conda run -n tfenv pip install -r requirements.txt
	conda run -n tfenv python -m ipykernel install --user --name tfenv

run:
	conda run -n tfenv python $(file)
