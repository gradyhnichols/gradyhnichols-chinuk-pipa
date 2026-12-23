# chinuk-pipa

[![tests](https://github.com/gradyhnichols/gradyhnichols-chinuk-pipa/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/gradyhnichols/gradyhnichols-chinuk-pipa/actions/workflows/tests.yml)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
[![code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Open tools and open data toward reading **Chinuk Pipa**, the shorthand that Father J.-M.-R. Le Jeune (1855–1930)
adapted from French Duployan stenography to write Chinook Jargon (Chinuk Wawa) in Kamloops, British Columbia,
in the 1890s.

> **This is an amateur project, and the maintainer's first.** It was started in October 2026 and is carried
> out with AI research tools (see [How this was made](#how-this-was-made)). It is not affiliated with any
> university, archive or language community, and it is not an authority on the language or its history.
> Please treat everything here as a working draft. Corrections are very welcome.

## Results at a glance

Reading single word images from the 1892 and 1898 word lists, on words held out from training (five different
held-out sets, 85–106 words each; details in [the recognizer's README](chinukpipa/htr/README.md)):

![Right first choice on the same five word sets before and after the leak fix: the average fell from 68.5% to 65.3%](docs/leak_fix_retrain.svg)

The table below was made **before** the leak fix described under it, so its first-choice numbers may be a few points
too high:

| | Word-list first choice | Right word in the top five |
|---|---|---|
| one model (range over configurations) | 68–72% | 87–90% |
| three models combined (two configurations) | 72–73% | 88–90% |

- **Running text:** on one page of the 1899 *Chinook Bible History*, 153 of 208 words read right (167 with the
  experimental options of v0.4). That page has since been used to tune settings, so it is no longer an unbiased
  test ([details](chinukpipa/text/README.md)).
- **Leak fix, retrained:** in November 2026 we found that a few test words reached training under another Roman
  spelling (5–8% of test words). v0.4.1 removes them, and the base configuration was retrained on the same five
  word splits: mean first choice fell from 68.5% to 65.3% (−3.1 points, more than the 0 to 1.1 points we had
  estimated; pooled McNemar p = 0.11), and top five rose from 86.5% to 87.4% (+0.9). One model per split; see
  [results/fix_2026-11/summary.md](results/fix_2026-11/summary.md).
  The five test sets share some words (472 rows, 306 different images), so the p-value is a rough guide.
- **How results are kept honest:** fixed held-out word sets with a test that fails if they change, paired
  significance tests between configurations (`python -m chinukpipa.htr.paired`), and a record of the code
  version, data checksums and package versions in every training and evaluation output.

## Engineering

- Python package with typed public modules (`py.typed`), checked by **mypy** in CI; lint and formatting by
  **Ruff**; tests by **pytest** on Python 3.10, 3.12 and 3.13, with the recognizer tests run on CPU PyTorch.
- `pip install -e ".[test,htr,text]"` for the full set; `pre-commit install` runs the same checks before each commit.
- Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Why

According to David Robertson's 2011 dissertation (page numbers in brackets):

- The script was written primarily by Salish people; he calls it a "first group literacy", taught informally within communities [abstract].
- He located about 600 texts that Indigenous people wrote in the script between 1891 and 1912 [p. 12].
- He estimates that 50–75% of all documented Chinuk Wawa is written in it [pp. 11, 25; p. 50 gives "about 75%"].
- Le Jeune's newspaper, the *Kamloops Wawa*, was written in it for Indigenous readers from 1891 through 1904 [p. 12].

We have not found published software that reads the script from page images (OCR or handwriting
recognition). Our search was informal and may have missed something. This project builds small, open, checkable pieces
toward that, and shares them freely.

## What's here (October 2026)

| Piece | What it is | Notes |
|---|---|---|
| **Ground truth** [`data/gt/`](data/gt/) | 961 shorthand word images from the vocabularies of three Kamloops books: word lists of 1892 (mimeographed) and 1898, and the 1924 edition of the *Chinook Rudiments*, each paired with the Roman spelling and English gloss written beside it; 880 outlines of narrative text from the 1924 book's exercises, each with the Roman spelling printed beside it. Plus 245 images of the same 1892 words in a second copy of that list. | Stored as page coordinates plus readings. Images regenerate from Internet Archive scans. Readings were made by AI and have not yet been reviewed by a human expert. |
| **Transliterator** [`chinukpipa/translit.py`](chinukpipa/translit.py) | Le Jeune's Roman spelling → shorthand sign tokens → Unicode Duployan text. | The spelling-to-sign rules are hypotheses, to be tested against the ground truth. |
| **Sign data** [`data/signs/`](data/signs/) | 81 sign entries (70 with a Unicode code point) and 58 abbreviations/logograms, each with its sound value, stroke description, joining notes and sources. | Compiled by AI agents from Robertson (2011) and his blog posts (most abbreviation entries), Le Jeune's printed sign tables, the Unicode documents and the Kaltash Wawa guide. Not yet reviewed by a specialist. |
| **Chinook word list** [`data/lexicon/`](data/lexicon/) | About 2,000 headwords parsed from 10 public-domain dictionaries and word lists (1863–1924). Each row names its source (for the lowest-grade rows, in the `notes` column). Plus `brief_forms.tsv`, one row for the abbreviation S.T., written by the project (AI-assisted) from Le Jeune 1898 p. 13 and Robertson (2011) (experimental). | Parsed from OCR text, so expect errors. Each row carries a quality grade. Glosses are quoted as printed in 1863–1924 and include terms now considered offensive. They are kept as historical evidence, not endorsed. |
| **Page tools** [`chinukpipa/gt/`](chinukpipa/gt/) | Deskewing, column and row segmentation, crop regeneration, review sheets, and matching a second scanned copy of a page to the first. | |
| **Word recognizer** [`chinukpipa/htr/`](chinukpipa/htr/) | A small experimental model that reads a word image as a sequence of signs, trained on font-drawn words and the ground truth. | Early results and their limits are in [its README](chinukpipa/htr/README.md). Not a working OCR system. |
| **Running text** [`chinukpipa/text/`](chinukpipa/text/) | Cuts scanned pages of running shorthand into word images and reads every word with the recognizer, choosing from the word list. | Tested on one page whose wording is also printed in Roman letters (153 of its 208 words read right; 167, or 173 counting two words read from one box, with the experimental options of v0.4 and models trained also on the 1924 exercises, on a page now used to judge about ten changes) and on 823 outlines of the 1924 exercises read from correct word boxes (77% for models that had not seen that book, though most of its words occur in the other two books; 83% for models that had seen its vocabulary pages but not the exercises, 87% with the v0.4 options). Measured internally: the models and run outputs behind these numbers are not published. One page, aligned by AI; see [its README](chinukpipa/text/README.md). |
| **Rule notes** [`docs/rule_notes.md`](docs/rule_notes.md) | Where the word images have led to a change in the spelling-to-sign rules, and questions still open. | |

## Quick start

```bash
pip install pyyaml pillow numpy scipy scikit-image   # add requests (downloads) and pytesseract (harvest_vocab) as needed
python -m chinukpipa.translit          # prints a few example words as tokens and Unicode
```

```python
from chinukpipa.translit import latin_to_tokens, tokens_to_unicode

latin_to_tokens("kamooks")  # ['K', 'A', 'M', 'OO', 'K', 'S']
```

To display Duployan text you need a font that supports it, such as Noto Sans Duployan, or David Corbett's
[Rawnd Musmus Duployan](https://github.com/dscorbett/duployan-font).

## Built on the work of others

- **David D. Robertson**: *Kamloops Chinúk Wawa, Chinuk Pipa, and the Vitality of Pidgins* (PhD dissertation,
  University of Victoria, 2011) and his blog [chinookjargon.com](https://chinookjargon.com). The sign data leans on
  both: sign entries record his value wherever he gives one (`chinook_value.robertson`), and most abbreviation entries come from his
  blog posts, cited by date. His analysis remains his work (see [DATA_LICENSE.md](DATA_LICENSE.md)).
- **Kaltash Wawa**: the *Chinuk Pipa Guide* (2024).
- **David Corbett**: the Rawnd Musmus Duployan font and online Duployan keyboard.
- **Van Anderson** (with later contributions from Michael Everson and others): the proposals that brought
  Duployan, with its Chinook letters, into Unicode 7.0.
- The **CIHM/ICMH microfiche series** and **Canadiana.org**, **University of Alberta Libraries**, the **Newberry Library** and the **Internet Archive**, for the digitized books.

Any mistakes here are ours, not theirs.

## Respect for the languages and communities

Chinuk Wawa is a living language with its own communities of speakers and learners. The Salish languages that
also appear in Le Jeune's books belong to their nations. This repository does not publish transcriptions or
analysis of Salish-language texts. The sign data only records the Unicode letters that are tagged as Salishan
and a few place-name abbreviations. If you speak for a community and want something changed or removed,
please open an issue.

## Sources and rights

- The ground truth comes from *Chinook Vocabulary, Chinook–English* (Kamloops, 1892, "from the original of
  Rt. Rev. Bishop Durieu") and Le Jeune's *Chinook and Shorthand Rudiments* (Kamloops, 1898). We used the
  Internet Archive copies of the CIHM microfilm, items `cihm_15474` and `cihm_15465`. The Internet Archive
  records list the contributor as Canadiana.org and the sponsor as University of Alberta Libraries. A second
  copy of the 1892 list, the Newberry Library's (Internet Archive item `Ayer_PM848_L4_1892`), supplies the
  extra images and the Roman words of two pages that are hidden in the binding of the first scan.
- The 1924 rows come from the Newberry Library's copy of Le Jeune's *Chinook Rudiments* (dated 1924), Internet
  Archive item `Ayer_PM843_L45_1924`. The running-text test page comes from Bishop Paul Durieu's *Chinook Bible
  History* (Kamloops, 1899; "written in Chinook shorthand by J.M. Le Jeune", says the catalogue), the Smithsonian
  Libraries' copy on the Internet Archive, item `chinookbiblehist00duri` (marked "not in copyright").
- Page images are **not** stored in this repository. Annotations point into those scans by item, page and
  pixel coordinates, and `python -m chinukpipa.gt.make_crops` regenerates the crops.
- The word list cites, for each row, the public-domain source it was parsed from. All were published before 1931.

## Licences

- Code: [Apache-2.0](LICENSE).
- Data and annotations created here: [CC BY 4.0](DATA_LICENSE.md).

## Contributing

The most useful help is **checking readings**: confirming or correcting what a shorthand word says. See
[CONTRIBUTING.md](CONTRIBUTING.md). You don't need to write code.

## How this was made

This is an amateur project. AI research agents (Anthropic's Claude) found and read sources, wrote the code,
read the word images, and compiled the sign data. Most claims in the data carry an evidence tag (VERIFIED /
COMPUTED / INFERRED / UNVERIFIED) and a source. VERIFIED means an AI read the cited passage, not that a person
confirmed it. AI tools can be confidently wrong, so please check anything you rely on against the cited
source, and tell us when we got it wrong.
