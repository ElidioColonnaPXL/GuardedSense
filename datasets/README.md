# Datasets

Datasets are described in [datasets.yml](datasets.yml) and downloaded on demand into `data/`,
which git ignores. Nothing here is committed: the files are large, some have their own licence
terms, and malware samples never belong in a public repository.

```bash
python -m guardedsense data list
python -m guardedsense data fetch nsl-kdd
python -m guardedsense data fetch sms-spam-collection --from ~/Downloads/SMSSpamCollection
```

`--from` copies a file you already have (for example the copy an HTB module gave you) instead of
downloading it. Every file is checked against the SHA-256 in `datasets.yml` either way.

## Adding a dataset

1. Add an entry to `datasets.yml` with the download URL and the SHA-256 of each file
   (`sha256sum <file>`).
2. If it cannot be downloaded automatically, set `manual: true` and write in `notes` how to get
   it. `fetch` will then only verify files placed in `data/<name>/`.
3. For malware work, store **features** (for example EMBER-style vectors or byte histograms), never
   the executables. If raw samples are unavoidable, keep them outside the repository in a
   password-protected archive and say so in `notes`.
