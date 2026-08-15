# Third-party data

No text in this repository was downloaded. Every source already ships inside a
standard Ubuntu image or a pip package, and only **derived** artefacts are
committed here — a corpus extract, a tokenizer, and vocabularies.

| Source | Used for | Licence |
|---|---|---|
| Unicode CLDR (via `babel`) | display names in 27 locales, 9 Brahmic scripts | Unicode-3.0 |
| Django translation catalogues | human-translated UI sentences | BSD-3-Clause |
| CPython standard library | English prose (docstrings) and code | PSF-2.0 |
| `hunspell-{hi,bn,gu,ml,te,en-us}` | word lists for the V5-scale vocabulary | GPL-2.0 / LGPL-2.1 / MPL-1.1 (per package) |
| `aspell-{ta,kn,mr,or,pa}` | word lists for the V5-scale vocabulary | GPL-2.0 |
| generated arithmetic | the math lane | MIT (this repo) |

Per-source statistics and the exact package list are in
`data/CORPUS_MANIFEST.json` and `data/LEXICON_MANIFEST.json`.

Repository code: MIT.
