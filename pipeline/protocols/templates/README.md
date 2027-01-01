# Protocol templates

`synaptext protocol new` builds a local protocol from a dataset and one of these templates (docs/protocols-local.md). A template fixes everything a dataset does not decide, and a protocol built from it cannot override any of it:
- the held-out units it allows;
- the key that must not cross roles (`disjoint_on`);
- the decoding;
- the metrics;
- the required controls and their null;
- the comparison rule.

The default template for each task is the newest version of the one whose `tasks` lists it. A template changes only as a new version (`@2`), by pull request. The protocols built from `@1` keep `@1`.

The templates, each read from its TOML file:

| Template | Tasks | Held-out units | `disjoint_on` | Decoding | Headline metric | Required controls |
|---|---|---|---|---|---|---|
| `classes@1` | `classes` | `participant`, `session`, `run`, `trial` | `none` | `classify` | `bal_acc.macro@1` | `shuffled`, `noise` |
| `phonemes-classification@1` | `phonemes` | `participant`, `session`, `run`, `story` | `story` | `classify` | `f1_micro.phoneme@1` | `noise`, `shuffled` |
| `sentences-generation@1` | `sentences` | `participant`, `session`, `run`, `story`, `sentence`, `trial` | `text` | `autoregressive` | `bleu1.torchmetrics_word@1` | `noise`, `zero`, `shuffled` |
| `sentences-generation@2` | `sentences` | `participant`, `session`, `run`, `story`, `sentence`, `trial` | `text` | `autoregressive` | `bleu1.torchmetrics_word@1` | `noise`, `zero`, `shuffled` |
| `speech-detection@1` | `speech` | `participant`, `session`, `run`, `story` | `story` | `classify` | `f1_speech.binary@1` | `noise`, `shuffled` |
| `words-retrieval@1` | `words` | `participant`, `session`, `run`, `story`, `sentence`, `trial` | `text` | `classify` | `top10_of_50.balanced@1` | `noise`, `shuffled` |
| `words-retrieval@2` | `words` | `participant`, `session`, `run`, `story`, `sentence`, `trial` | `text` | `classify` | `top10_of_50.balanced@1` | `noise`, `shuffled` |

Version 2 of a template here differs from version 1 in the comparison's unit only (`[compare] unit`: `text`, where version 1 has `sample`).

`disjoint_on`:

| Value | Meaning |
|---|---|
| `text` | the item's text key (`text_key_sha256`: `loose@2` of a word or sentence, docs/data.md) |
| `story` | the `story` grouping column, when the dataset has one; when it has none, nothing is dropped and `synaptext protocol new` says so |
| `none` | nothing beyond the held-out unit; classes repeat by design |

The held-out unit itself never crosses roles, whatever the template says.
