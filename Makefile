.PHONY: install data index eval-retrieval eval-qa eval serve ui test lint docker

install:          ## install everything (CPU)
	pip install -e ".[all]"

data:             ## PubMedQA corpus (1k gold + 10k distractor abstracts) + an ophthalmology corpus
	medlens ingest-pubmedqa --distractors 10000
	medlens ingest-europepmc "(\"diabetic macular edema\" OR \"macular degeneration\" OR glaucoma) AND (trial OR meta-analysis)" --name ophthalmology --max 1500 --min-year 2015

index:
	medlens index

eval-retrieval:   ## no API cost for the first 4 configs
	medlens eval retrieval --n 1000

eval-qa:          ## ~ a few USD with deepseek-v4-flash for n=300
	medlens eval qa --n 300

eval: eval-retrieval eval-qa

serve:
	medlens serve

ui:
	streamlit run src/medlens/ui/app.py

test:
	pytest

lint:
	ruff check src tests && ruff format --check src tests

docker:
	docker compose up --build
