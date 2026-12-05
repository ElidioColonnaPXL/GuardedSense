.PHONY: install test validate data train report catalog

install:
	pip install -r requirements.txt

test: validate
	python -m pytest -q

validate:
	python -m guardedsense validate

data:
	python -m guardedsense data fetch sms-spam-collection
	python -m guardedsense data fetch nsl-kdd

train:
	python -m guardedsense train all

report:
	python -m guardedsense report all

catalog:
	python -m guardedsense catalog
