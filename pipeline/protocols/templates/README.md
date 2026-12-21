# Protocol templates

`synaptext protocol new` builds a local protocol from a dataset and one of these templates (docs/protocols-local.md). A template fixes everything a dataset does not decide, and a protocol built from it cannot override any of it:
- the held-out units it allows;
- the key that must not cross roles (`disjoint_on`);
- the decoding;
- the metrics;
- the required controls and their null;
- the comparison rule.

The default template for each task is the newest version of the one whose `tasks` lists it. A template changes only as a new version (`@2`), by pull request. The protocols built from `@1` keep `@1`.

`disjoint_on`:

| Value | Meaning |
|---|---|
| `text` | the item's text key (`text_key_sha256`: `loose@2` of a word or sentence, docs/data.md) |
| `story` | the `story` grouping column, when the dataset has one; when it has none, nothing is dropped and `synaptext protocol new` says so |
| `none` | nothing beyond the held-out unit; classes repeat by design |

The held-out unit itself never crosses roles, whatever the template says.
