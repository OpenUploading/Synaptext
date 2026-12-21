# Local protocols: `synaptext protocol new`

<!-- description: Lock a train, val and test split of your own dataset into a leak-checked protocol with synaptext protocol new, and share it with protocol export. -->
<!-- nav: Local protocols -->

`synaptext protocol new` turns a dataset of [`synaptext data add`](data.md) into a locked protocol. A protocol is the split into train, val and test, plus the rules a run on that split is judged by. To train a method on one (`synaptext dev new --protocol local:…`), see [views.md](views.md); the design is in [`design/extensibility.md`](design/extensibility.md).

## 1. Making one

```bash
synaptext protocol new --data local:labmeg --held-out session --test ses-5 --val ses-4 --json
synaptext protocol new --data local:labread --held-out sentence --fractions 80,10,10 --seed 0 --json
```

1. **The held-out unit** (`--held-out`) is what a test item must not share with any training item:

   | Unit | Its values |
   |---|---|
   | `participant` | participant codes |
   | `session` | session codes across participants: `ses-5` holds out every participant's `ses-5` |
   | `run` | `<session>/<run>` |
   | `story` | the dataset's `story` column |
   | `sentence` | the `sentence` column, or, for a sentences dataset, the text key |
   | `trial` | the `trial` column, or each item on its own |

   `--test` and `--val` name values (the rest go to train). `--fractions train,val,test` instead takes whole values in a seeded random order until each role has its share of the items.
2. **The template** fixes everything else. It is chosen by the dataset's task (`--template` picks another), from `pipeline/protocols/templates/`:

   | Template | Task | Held out by | Kept apart (`disjoint_on`) | Headline | Required controls |
   |---|---|---|---|---|---|
   | `sentences-generation@2` | sentences | any unit | the text | `bleu1.torchmetrics_word@1` | noise, zero, shuffled |
   | `words-retrieval@2` | words | any unit | the word | `top10_of_50.balanced@1` | noise, shuffled |
   | `speech-detection@1` | speech | participant, session, run, story | the story | `f1_speech.binary@1` | noise, shuffled |
   | `phonemes-classification@1` | phonemes | participant, session, run, story | the story | `f1_micro.phoneme@1` | noise, shuffled |
   | `classes@1` | classes | participant, session, run, trial | nothing more | `bal_acc.macro@1` | shuffled, noise |

   - **Speech and phonemes** are held out by run or coarser: the method's own dataset class cuts the windows from the runs.
   - **Story-disjointness** applies only when the dataset has a `story` column; when it has none, nothing is dropped and the command says so.
   - **The comparison rule** of every template is the bench's: a swap test with 10,000 draws, alpha 0.05, Holm across metrics, at least 3 seeds, and per-participant results with Benjamini–Hochberg.
     The sentence and word templates swap every item of a text together (`compare.unit = "text"`, [compare.md](compare.md)): people who read the same sentence are not independent evidence. Their first versions, `sentences-generation@1` and `words-retrieval@1`, swap each item alone; the protocols built from them keep that rule.
3. **Keeping the key apart.** An item whose key value also occurs in a role ranked before its own is excluded, and listed by id in the manifest with the reason. The ranking is test, then val, then train. So a test sentence is never trained on, and a val sentence never either.
4. **The leak check** is the audit's own `split_leakage`, run on each pair of roles (train–test, val–test, train–val). It counts shared values of the held-out unit, the key, participant, session, run, the text key and every grouping column. A protocol is refused, and nothing is written, when the held-out unit or the key is shared, or when a role is empty. Other shared values are recorded: participants across roles are expected when sessions are held out.

For example, when several participants read the same sentences, they cannot be held out by participant under `sentences-generation@2`: keeping the text apart would leave train empty, and the command says so.

### With a plugin's splitter or template

```bash
synaptext protocol new --data local:labread --splitter example:block@1 --template example:sentences-cer@1 --fractions 60,20,20 --json
```

- **`--splitter <plugin>:<name>@<n>`** takes the place of `--held-out`. The splitter holds out its own unit, which must be a grouping column of the dataset's index (here `block`) and one of the template's held-out units. It is given the distinct values with `--test`/`--val` or `--fractions` (default 60,20,20) and the seed; each value must get exactly one role.
- **`--template <plugin>:<name>@<n>`** builds from a plugin's template ([`plugins.md`](plugins.md)); the plugin metrics it names must be installed.
- The protocol lists every plugin part it uses (template, splitter, metrics) under `plugins`, each with its source, distribution, version and sha256, and the manifest's `splitter` is the plugin splitter's name. `synaptext check` warns when a plugin name in a local protocol is not listed there.

## 2. What is written

`<workspace>/protocols/local/<name>@<v>.toml`, never in the repository. The name defaults to `<dataset>-<held-out>`, and the version is the next free one:

```toml
id = "local:labread-sentence@1"
scope = "local"
template = "sentences-generation@2"
template_sha256 = "…"
datasets = ["local:labread"]
dataset_sha256 = { "local:labread" = "<the dataset's content_sha256>" }
view = "{method_view}"                 # filled per method by its view builder (views.md)
held_out_unit = "sentence"
disjoint_on = "text"
decoding = "autoregressive"
attestation = "ids"

[split]
manifest = "splits/labread-sentence@1.json"   # relative to this file
sha256 = "…"
splitter = "sentence@1"
# then [roles], [labels] (source = "dataset"), and the template's [metrics], [controls] and [compare]
```

The split manifest `splits/<name>@<v>.json` has schema `synaptext.split_manifest/2`. It holds the item index's rows that have a role: id, codes, role, `label_sha256`, `text_key_sha256`, and the grouping columns. It has no text. `text_key` names the key behind `text_key_sha256` ([data.md](data.md#3-the-dataset)): `loose@2` for text, also when the dataset's card names `loose@1`, since the keys are then made again from the label store. A manifest of a text dataset without `text_key` has `loose@1` keys, and stays as it is. It also holds the excluded items with their reasons, the counts by role (items, participants, held-out values), the leak check's counts per pair of roles, and, for `--fractions`, the seed and the values in each role.

- **A protocol is locked.** Asking for the same split again (the same dataset, held-out unit, template and items in each role) points at the protocol that has it and writes nothing. A different split is a new version.
- **Dry runs.** `--dry-run` builds and checks a split and writes nothing.

`synaptext protocol list` shows the local protocols after the bench's own, and `synaptext protocol show local:<name>@<v>` shows one in full, with its problems. `synaptext check` checks every local protocol as it checks the repository's and reports their problems as warnings, since they are the user's files: the template's sha256, the dataset's, the manifest's sha256, the counts against the units, and no value of the held-out unit or of the key in two roles.

## 3. Sharing one: `synaptext protocol export`

```bash
synaptext protocol export local:labread-sentence@1 --dataset labread2027 --dry-run --json
synaptext protocol export local:labread-sentence@1 --dataset labread2027 --json
```

This writes `pipeline/protocols/<name>@<v>.toml` and `pipeline/protocols/splits/<name>@<v>.json` into the checkout, with `scope = "shared"`, and adds their sha256 to `pipeline/frozen.toml` (`frozen` in the JSON): once merged they never change ([stability.md](stability.md)). Then `synaptext check` runs on them, and a PR takes them to review; once merged, the protocol is the bench's. What is copied is the protocol and its manifest: ids, codes and hashes. The recordings and labels stay where they are.

- **`--dataset`** names the dataset in `pipeline/datasets/` whose fetch source gives the same recordings. Others get the data from there, so that entry comes first, in the same PR or before it.
- **`--name`** names the shared protocol (by default, the local one's name); its version is the next free one.

It refuses, and writes nothing, when:
- the local protocol has problems;
- its dataset's card says `access = "private"`;
- the dataset changed since the protocol was made (its `content_sha256` is not the protocol's);
- `--dataset` is not in `pipeline/datasets/`;
- the local protocol uses a plugin (its `plugins` is not empty): a shared protocol names built-in contributions only;
- the shared files would not pass `synaptext check`.

`synaptext check` also checks that a shared protocol's template is still in `pipeline/protocols/templates/` with the sha256 the protocol names. A changed template means a new template version, not an edit.

## 4. Not yet

- **Sharing a dev run** on a local protocol through `synaptext submit` is not built yet. A run on a private dataset
  will always be refused.
