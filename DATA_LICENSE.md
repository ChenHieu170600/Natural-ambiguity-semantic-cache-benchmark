# Data licence and attribution

The data files in this release (`data/` folders, `misspellings*` files) are licensed under the
[Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).

They are adapted from the following sources:

| Source | Licence | What we used | Changes |
|---|---|---|---|
| [AmbigQA / AmbigNQ](https://github.com/shmsw25/AmbigQA) (Min et al., 2020) | CC BY-SA 3.0 ([dataset card](https://huggingface.co/datasets/sewon/ambig_qa)) | Ambiguous questions, disambiguated questions, answers | Selected, split into calibration and test, paired into wrong-meaning pairs |
| [Natural Questions](https://github.com/google-research-datasets/natural-questions) (Kwiatkowski et al., 2019; Lee et al., 2019) | CC BY-SA 3.0 | Source questions underlying AmbigQA | As above |
| [ASQA](https://github.com/google-research/language/tree/master/language/asqa) (Stelmakh et al., 2022) | Repository Apache-2.0; disambiguated questions come from AmbigQA | Disambiguated questions and short answers | As above |
| [Wikipedia: Lists of common misspellings/For machines](https://en.wikipedia.org/wiki/Wikipedia:Lists_of_common_misspellings/For_machines) | CC BY-SA 4.0 | Misspelling-to-correct-word list | Parsed into JSON; used to substitute words |

Paraphrases were generated with [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
(Apache-2.0) from the questions above and are released under the same CC BY-SA 4.0 terms.

If you use this data, please cite the sources above as well as the paper.
