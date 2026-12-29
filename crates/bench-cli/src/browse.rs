//! Read-only views of the dev layer (docs/design/dev-layer.md 2.5 and 5): `synaptext zoo [list|show <method>]` and
//! `synaptext protocol [list|show <id>]`. They show a newcomer what the bench offers to build on:
//! - the method cards under `pipeline/zoo/`, measured, planned or example;
//! - the experiments and `results/` records behind each card;
//! - the locked protocols under `pipeline/protocols/`, with their split manifests' counts.
//!
//! They read the checkout only. Nothing runs, nothing is downloaded, and nothing is written, so they work on a laptop
//! with the binary alone. Numbers come from the files, never retyped. The views show no published values: `synaptext report`
//! is the published-vs-measured table.
//!
//! Exit 0, and 1 when `show` names an id that is not in the checkout.

use crate::config::{Config, Experiment};
use crate::output::Doc;
use crate::paths::Paths;
use crate::protocol::{self, Manifest, Protocol};
use crate::report;
use crate::zoo::{self, Card, CardStatus};
use anyhow::{Context, Result};
use clap::Subcommand;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Subcommand, Clone, Debug)]
pub enum ZooCmd {
    /// Every method card (pipeline/zoo/<method>/method.toml): measured, planned or example, its experiments,
    /// protocols and env.
    List,
    /// One card in full: upstream pins, env and its lock, driver, knobs, hooks, protected keys, controls, protocols,
    /// resources, and the experiments and results/ records behind it.
    Show {
        /// The method id (pipeline/zoo/<id>/method.toml).
        method: String,
    },
}

#[derive(Subcommand, Clone, Debug)]
pub enum ProtocolCmd {
    /// Every protocol (pipeline/protocols/<id>.toml): datasets, held-out unit, headline metric, required controls,
    /// unit counts by role, and the cards that allow it.
    List,
    /// One protocol in full: view, exclusions, split manifest (sha256 checked, counts by role, task and
    /// participant), labels, metrics, controls, the comparison rule and the anchor's drift rule.
    Show {
        /// The protocol id, `<name>@<version>` (pipeline/protocols/<id>.toml), or a local protocol's
        /// `local:<name>@<version>` (<workspace>/protocols/local/).
        id: String,
    },
    /// A local protocol from a dataset of `synaptext data add` (docs/protocols-local.md): train, val and test by a held-out
    /// unit, kept apart on the template's key, checked for leaks by the audit's split_leakage, and locked with the
    /// template's metrics, controls and comparison rule. Written to <workspace>/protocols/local/, never to the
    /// repository. Refuses, writing nothing, when a held-out value or key would be in two roles or a role is empty.
    New(Box<crate::data::ProtocolNewArgs>),
    /// Share a local protocol: writes it into the repository as pipeline/protocols/<name>@<v>.toml with its split manifest
    /// (`scope = "shared"`), for a PR and review (docs/protocols-local.md §3). Ids, codes and hashes only; never the
    /// recordings or labels. Refuses a private dataset, a dataset changed since the protocol was made, and a
    /// dataset without a fetch source in pipeline/datasets/.
    Export {
        /// The local protocol, `local:<name>@<version>`.
        id: String,
        /// The dataset in pipeline/datasets/ whose fetch source gives the same recordings.
        #[arg(long)]
        dataset: String,
        /// The shared protocol's name (default: the local one's); its version is the next free one.
        #[arg(long)]
        name: Option<String>,
        /// Check everything and write nothing.
        #[arg(long)]
        dry_run: bool,
    },
}

/// The command name of a `--json` document.
pub fn zoo_name(cmd: &Option<ZooCmd>) -> &'static str {
    match cmd {
        Some(ZooCmd::Show { .. }) => "zoo show",
        _ => "zoo list",
    }
}

pub fn protocol_name(cmd: &Option<ProtocolCmd>) -> &'static str {
    match cmd {
        Some(ProtocolCmd::Show { .. }) => "protocol show",
        Some(ProtocolCmd::New(_)) => "protocol new",
        Some(ProtocolCmd::Export { .. }) => "protocol export",
        _ => "protocol list",
    }
}

pub fn zoo(paths: &Paths, cfg: &Config, cmd: Option<ZooCmd>, json: bool) -> Result<Doc> {
    let repo = &paths.repo;
    let (value, text) = match cmd.unwrap_or(ZooCmd::List) {
        ZooCmd::List => {
            let (plugins, note) = plugin_cards(paths);
            let mut v = zoo_list_with(repo, cfg, &plugins);
            v["plugin_cards"] = json!({"read": note.is_none(), "note": note});
            let t = zoo_list_text(&v);
            (v, t)
        }
        ZooCmd::Show { method } if method.contains(':') => {
            let (plugins, note) = plugin_cards(paths);
            let Some(pc) = plugins.iter().find(|p| p.name == method) else {
                let have: Vec<&str> = plugins.iter().map(|p| p.name.as_str()).collect();
                anyhow::bail!(
                    "no plugin card {method}; the plugin cards are: {}{}",
                    list_or_none(&have),
                    note.map(|n| format!(" ({n})")).unwrap_or_default()
                );
            };
            let c = Card::load(&pc.path.join(zoo::CARD))?;
            let mut v = card_detail(repo, cfg, &pc.dir(), &c)?;
            v["name"] = json!(pc.name);
            v["origin"] = pc.origin();
            let t = zoo_show_text(&v);
            (v, t)
        }
        ZooCmd::Show { method } => {
            let v = zoo_show(repo, cfg, &method)?;
            let t = zoo_show_text(&v);
            (v, t)
        }
    };
    if !json {
        print!("{text}");
    }
    Ok(Doc::ok(value))
}

pub fn protocol(paths: &Paths, cfg: &Config, cmd: Option<ProtocolCmd>, json: bool) -> Result<Doc> {
    let repo = &paths.repo;
    let local = crate::data::workspace(paths).ok().map(|w| w.join("protocols").join("local"));
    let (value, text) = match cmd.unwrap_or(ProtocolCmd::List) {
        ProtocolCmd::New(_) => anyhow::bail!("protocol new is run by data::protocol_new"),
        ProtocolCmd::Export { id, dataset, name, dry_run } => {
            let ws = crate::data::workspace(paths)?;
            let mut v = protocol::Export {
                repo,
                cfg,
                workspace: &ws,
                id: &id,
                dataset: &dataset,
                name: name.as_deref(),
                dry_run,
            }
            .run()?;
            let t = format!(
                "{} {} from {} ({} units); {}\n",
                if dry_run { "would write" } else { "wrote" },
                v["path"].as_str().unwrap_or_default(),
                id,
                v["units"],
                "check it with `synaptext check`, then open a PR with it and its split manifest for review"
            );
            v["command"] = json!("protocol export");
            (v, t)
        }
        ProtocolCmd::Show { id } if id.starts_with("local:") => {
            let mut v = local_show(local.as_deref(), &id)?;
            if let Some(d) = local.as_deref() {
                let stem = &id["local:".len()..];
                v["problems"] = json!(match Protocol::load(&d.join(format!("{stem}.toml"))) {
                    Ok(p) => p.problems(d, cfg, stem),
                    Err(e) => vec![format!("{e:#}")],
                });
            }
            let t = local_show_text(&v);
            (v, t)
        }
        ProtocolCmd::List => {
            let mut v = protocol_list(repo, cfg);
            v["local"] = json!(local.as_deref().map(local_list).unwrap_or_default());
            let t = protocol_list_text(&v);
            (v, t)
        }
        ProtocolCmd::Show { id } => {
            let v = protocol_show(repo, cfg, &id)?;
            let t = protocol_show_text(&v);
            (v, t)
        }
    };
    if !json {
        print!("{text}");
    }
    Ok(Doc::ok(value))
}

// ----------------------------------------------------------------------------------------------------------- zoo

/// Every card directory under pipeline/zoo/, sorted, with its card or the error reading it.
fn cards(repo: &Path) -> Vec<(String, Result<Card>)> {
    let mut dirs: Vec<_> = std::fs::read_dir(repo.join(zoo::DIR))
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    dirs.sort();
    dirs.into_iter()
        .map(|d| {
            let name = d.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            (name, Card::load(&d.join(zoo::CARD)))
        })
        .collect()
}

fn status_name(s: CardStatus) -> &'static str {
    match s {
        CardStatus::Measured => "measured",
        CardStatus::Planned => "planned",
        CardStatus::Example => "example",
    }
}

/// `owner/repo` -> the pinned commit, from families/<family>/upstream.lock.
fn pins(repo: &Path, family: &str) -> BTreeMap<String, String> {
    std::fs::read_to_string(repo.join("families").join(family).join("upstream.lock"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter(|w| !w.starts_with('#'))
        .filter_map(|w| w.split_once('@').map(|(k, s)| (k.to_string(), s.to_string())))
        .collect()
}

/// The results/ records of an experiment: path, run id, bench commit and when it was written. Records only; no
/// values.
fn records(repo: &Path, e: &Experiment) -> Vec<Value> {
    let mut out = Vec::new();
    for m in &e.methods {
        for p in report::records_in(&repo.join("results").join(&e.family).join(m)) {
            let v = std::fs::read_to_string(&p)
                .ok()
                .and_then(|t| report::records::parse_value(&t).ok())
                .unwrap_or(Value::Null);
            let rel = p.strip_prefix(repo).unwrap_or(&p).display().to_string();
            let run_id = v
                .get("run_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| p.file_stem().unwrap_or_default().to_string_lossy().into_owned());
            out.push(json!({"path": rel, "run_id": run_id, "bench_commit": v.get("bench_commit"),
                            "written_utc": v.get("written_utc")}));
        }
    }
    out
}

/// The card's experiments: those that measured it, then its control runs.
fn experiments(repo: &Path, cfg: &Config, c: &Card, with_records: bool) -> Vec<Value> {
    let roles = c.measured_in.iter().map(|id| (id, "measured")).chain(c.control_runs.iter().map(|id| (id, "control")));
    roles
        .map(|(id, role)| match cfg.experiments.iter().find(|e| &e.id == id) {
            None => json!({"id": id, "role": role, "missing": true}),
            Some(e) => {
                let recs = records(repo, e);
                let mut v = json!({"id": e.id, "role": role, "name": e.name.as_deref().unwrap_or(&e.title),
                                   "status": e.status, "records": recs.len()});
                if with_records {
                    v["record_files"] = json!(recs);
                }
                v
            }
        })
        .collect()
}

fn card_summary(repo: &Path, cfg: &Config, protocols: &BTreeMap<String, Protocol>, dir: &str, c: &Card) -> Value {
    let pins = pins(repo, &c.family);
    let upstream: Vec<String> = c
        .upstream
        .values()
        .map(|u| match pins.get(&u.lock_key) {
            Some(sha) => format!("{}@{}", u.lock_key, sha),
            None => u.lock_key.clone(),
        })
        .collect();
    json!({
        "id": c.id, "version": c.version, "family": c.family, "title": c.title, "paper": c.paper, "status": status_name(c.status),
        "experiments": experiments(repo, cfg, c, false),
        "protocols": c.protocols.allowed, "default_protocol": c.protocols.default,
        "upstream": upstream, "env": c.env.name, "python": c.env.python, "torch": c.env.torch,
        "problems": c.problems(repo, cfg, protocols, dir).len(),
    })
}

/// A method card a plugin contributes (`synaptext plugins list --kind card`, docs/plugins.md).
#[derive(Debug, Clone)]
pub struct PluginCard {
    /// `<plugin>:<card id>`.
    pub name: String,
    /// The card's directory.
    pub path: std::path::PathBuf,
    pub source: String,
    pub dist: String,
    pub version: String,
    pub sha256: String,
}

impl PluginCard {
    fn dir(&self) -> String {
        self.path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    }

    fn origin(&self) -> Value {
        json!({"kind": "plugin", "name": self.name, "source": self.source, "dist": self.dist, "version": self.version,
               "sha256": self.sha256})
    }
}

/// The plugin cards as the core env's registry lists them, or a note saying why there are none to read (no core
/// env, or the registry failed). `synaptext zoo` stays usable without Python: it then lists the repository's cards.
pub fn plugin_cards(paths: &Paths) -> (Vec<PluginCard>, Option<String>) {
    let cmd = crate::plugins::PluginsCmd::List { kind: Some("card".into()) };
    let doc = crate::data::workspace(paths).and_then(|ws| {
        let cwd = std::env::current_dir().context("the current directory")?;
        crate::data::run_module(paths, None, crate::plugins::argv(&cmd, &paths.repo, &ws, &cwd))
    });
    match doc {
        Ok((d, 0)) => (parse_plugin_cards(&d), None),
        Ok((d, _)) => (vec![], Some(format!("plugin cards not read: {}", str_of(&d["error"])))),
        Err(e) => {
            let e = format!("{e:#}");
            let why = if e.contains("no Python") {
                "no core env (synaptext setup core)"
            } else {
                e.lines().next().unwrap_or("")
            };
            (vec![], Some(format!("plugin cards not read: {why}")))
        }
    }
}

fn parse_plugin_cards(doc: &Value) -> Vec<PluginCard> {
    doc["contributions"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|c| c["kind"] == "card" && c["source"] != "builtin")
        .map(|c| PluginCard {
            name: str_of(&c["name"]),
            path: str_of(&c["path"]).into(),
            source: str_of(&c["source"]),
            dist: str_of(&c["dist"]),
            version: str_of(&c["version"]),
            sha256: str_of(&c["sha256"]),
        })
        .collect()
}

#[cfg(test)]
pub fn zoo_list(repo: &Path, cfg: &Config) -> Value {
    zoo_list_with(repo, cfg, &[])
}

/// Every card: the repository's (`origin` {kind: "repo"}), then the plugins' (`origin` {kind: "plugin", name,
/// source, dist, version, sha256}).
pub fn zoo_list_with(repo: &Path, cfg: &Config, plugins: &[PluginCard]) -> Value {
    let (protocols, _) = protocol::check_all(repo, cfg);
    let mut methods = Vec::new();
    let mut unreadable = Vec::new();
    for (dir, card) in cards(repo) {
        match card {
            Ok(c) => {
                let mut m = card_summary(repo, cfg, &protocols, &dir, &c);
                m["name"] = json!(c.id);
                m["origin"] = json!({"kind": "repo"});
                methods.push(m);
            }
            Err(e) => unreadable.push(json!({"dir": format!("{}/{dir}", zoo::DIR), "error": format!("{e:#}")})),
        }
    }
    for pc in plugins {
        match Card::load(&pc.path.join(zoo::CARD)) {
            Ok(c) => {
                let mut m = card_summary(repo, cfg, &protocols, &pc.dir(), &c);
                m["name"] = json!(pc.name);
                m["origin"] = pc.origin();
                methods.push(m);
            }
            Err(e) => unreadable.push(json!({"dir": pc.path.display().to_string(), "name": pc.name,
                                              "origin": pc.origin(), "error": format!("{e:#}")})),
        }
    }
    let count = |s: &str| methods.iter().filter(|m| m["status"] == s).count();
    json!({"command": "zoo list", "ok": true, "measured": count("measured"), "planned": count("planned"),
           "methods": methods, "unreadable": unreadable})
}

pub fn zoo_show(repo: &Path, cfg: &Config, id: &str) -> Result<Value> {
    let all = cards(repo);
    let Some((dir, card)) = all.iter().find(|(d, _)| d == id) else {
        let have: Vec<&str> = all.iter().map(|(d, _)| d.as_str()).collect();
        anyhow::bail!("no method card {}/{id}/{}; the zoo has: {}", zoo::DIR, zoo::CARD, list_or_none(&have));
    };
    let c = match card {
        Ok(c) => c,
        Err(e) => anyhow::bail!("{e:#}"),
    };
    let mut v = card_detail(repo, cfg, dir, c)?;
    v["name"] = json!(c.id);
    v["origin"] = json!({"kind": "repo"});
    Ok(v)
}

/// One card in full, as `synaptext zoo show` gives it; `dir` is the name of its directory.
fn card_detail(repo: &Path, cfg: &Config, dir: &str, c: &Card) -> Result<Value> {
    let (protocols, _) = protocol::check_all(repo, cfg);
    let pins = pins(repo, &c.family);
    let upstream: BTreeMap<&String, Value> = c
        .upstream
        .iter()
        .map(|(name, u)| {
            (
                name,
                json!({"lock_key": u.lock_key, "commit": pins.get(&u.lock_key), "series": u.series,
                          "upstream_tree": u.upstream_tree, "licence": u.licence}),
            )
        })
        .collect();
    let lock_sha = std::fs::read(repo.join(&c.env.lock)).ok().map(|b| protocol::sha256_hex(&b));
    let knobs: BTreeMap<&String, Value> = c
        .knobs
        .iter()
        .map(|(k, v)| {
            let a = v.as_array();
            (k, json!({"flag": a.and_then(|a| a.first()).map(toml_json), "value": a.and_then(|a| a.get(1)).map(toml_json)}))
        })
        .collect();
    let generate: BTreeMap<&String, Value> = c.protected.generate.iter().map(|(k, v)| (k, toml_json(v))).collect();
    let problems = c.problems(repo, cfg, &protocols, dir);
    let next = match c.status {
        CardStatus::Measured => vec![
            format!("synaptext protocol show {}", c.protocols.default),
            format!("synaptext dev new <project dir> --from {} --fork", c.id),
        ],
        CardStatus::Planned => vec![format!("synaptext method check {}", c.id)],
        CardStatus::Example => vec![
            "synaptext data add <dir> --name <name> --modality eeg --task classes".into(),
            format!("synaptext dev new <project dir> --from {} --protocol local:<name>@<v>", c.id),
        ],
    };
    Ok(json!({
        "command": "zoo show", "ok": true,
        "id": c.id, "version": c.version, "family": c.family, "title": c.title, "paper": c.paper, "status": status_name(c.status),
        "adapter_api": c.adapter_api,
        "experiments": experiments(repo, cfg, c, true),
        "upstream": upstream,
        "env": {"name": c.env.name, "lock": c.env.lock, "lock_sha256": lock_sha, "setup": c.env.setup,
                "python": c.env.python, "torch": c.env.torch, "cuda_archs": c.env.cuda_archs},
        "driver": c.driver.as_ref().map(|d| json!({"module": d.module, "shim": d.shim})),
        "knobs": knobs,
        "hooks": {"replace": c.hooks.replace, "deny": c.hooks.deny},
        "protected": {"keys": c.protected.keys, "aliases": c.protected.aliases, "paths": c.protected.paths,
                      "generate": generate},
        "controls": c.controls,
        "protocols": {"allowed": c.protocols.allowed, "default": c.protocols.default},
        "resources": {"gpus_per_seed": c.resources.gpus_per_seed, "gpu_mem_mib": c.resources.gpu_mem_mib},
        "data": c.data.as_ref().map(|d| json!({
            "accepts": d.accepts.iter().map(|a| json!({"modality": a.modality, "task": a.task})).collect::<Vec<_>>(),
            "view_builder": d.view_builder, "view_builder_version": d.view_builder_version,
            "manifest_builder": d.manifest_builder,
            "needs": d.needs.iter().map(|(k, v)| (k.clone(), toml_json(v))).collect::<BTreeMap<_, _>>(),
        })),
        "problems": problems,
        "next": next,
    }))
}

fn toml_json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

fn zoo_list_text(v: &Value) -> String {
    let methods = v["methods"].as_array().cloned().unwrap_or_default();
    let mut s = format!(
        "{} ({} measured, {} planned)\n",
        plural(Some(methods.len() as u64), "method card"),
        v["measured"],
        v["planned"]
    );
    if !methods.is_empty() {
        s += &format!("{:<20} {:<9} {:<14} {:<26} {}\n", "METHOD", "STATUS", "FAMILY", "PROTOCOLS", "EXPERIMENTS");
    }
    for m in &methods {
        let exps: Vec<String> = m["experiments"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|e| format!("{} ({})", str_of(&e["id"]), plural(e["records"].as_u64(), "record")))
                    .collect()
            })
            .unwrap_or_default();
        s += &format!(
            "{:<20} {:<9} {:<14} {:<26} {}\n",
            if m["origin"]["kind"] == "plugin" { str_of(&m["name"]) } else { str_of(&m["id"]) },
            str_of(&m["status"]),
            str_of(&m["family"]),
            strs(&m["protocols"]).join(", "),
            if exps.is_empty() { "-".to_string() } else { exps.join(", ") }
        );
        if m["problems"].as_u64().unwrap_or(0) > 0 {
            s += &format!("{:<20} {} problem(s): synaptext check\n", "", m["problems"]);
        }
    }
    for u in v["unreadable"].as_array().into_iter().flatten() {
        s += &format!("{}: {}\n", str_of(&u["dir"]), str_of(&u["error"]));
    }
    if let Some(n) = v["plugin_cards"]["note"].as_str() {
        s += &format!("{n}\n");
    }
    s += "next: synaptext zoo show <method>   (the card in full)\n";
    s
}

fn zoo_show_text(v: &Value) -> String {
    let mut s =
        format!("{} ({}, {}): {}\n", str_of(&v["id"]), str_of(&v["status"]), str_of(&v["family"]), str_of(&v["title"]));
    s += &format!("  paper      {}\n", str_of(&v["paper"]));
    for (name, u) in v["upstream"].as_object().into_iter().flatten() {
        s += &format!(
            "  upstream   {name}: {}@{}, tree {}, {} patch(es), licence {}\n",
            str_of(&u["lock_key"]),
            u["commit"].as_str().unwrap_or("(not pinned)"),
            str_of(&u["upstream_tree"]),
            u["series"].as_array().map_or(0, Vec::len),
            str_of(&u["licence"])
        );
    }
    let e = &v["env"];
    s += &format!(
        "  env        {} (python {}, torch {}), lock {} sha256 {}\n",
        str_of(&e["name"]),
        str_of(&e["python"]),
        str_of(&e["torch"]),
        str_of(&e["lock"]),
        e["lock_sha256"].as_str().map_or("(missing)", |h| &h[..12.min(h.len())])
    );
    s += &format!("  setup      {}\n", strs(&e["setup"]).join(" "));
    if let Some(d) = v["driver"].as_object() {
        s += &format!("  driver     {} (shim {})\n", str_of(&d["module"]), str_of(&d["shim"]));
    }
    s += "  experiments\n";
    for x in v["experiments"].as_array().into_iter().flatten() {
        if x["missing"] == true {
            s += &format!("    {} ({}): not in pipeline/experiments.toml\n", str_of(&x["id"]), str_of(&x["role"]));
            continue;
        }
        s += &format!(
            "    {} {} ({}, {}): {}\n",
            str_of(&x["id"]),
            str_of(&x["name"]),
            str_of(&x["role"]),
            str_of(&x["status"]),
            plural(x["records"].as_u64(), "record")
        );
        for r in x["record_files"].as_array().into_iter().flatten() {
            s += &format!("      {}\n", str_of(&r["path"]));
        }
    }
    let knobs: Vec<String> = v["knobs"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, x)| format!("{k}={} ({})", x["value"], str_of(&x["flag"])))
        .collect();
    s += &format!("  knobs      {}\n", if knobs.is_empty() { "-".into() } else { knobs.join(", ") });
    s += &format!("  replace    {}\n", or_dash(strs(&v["hooks"]["replace"])));
    s += &format!(
        "  protected  keys {}; paths {}\n",
        or_dash(strs(&v["protected"]["keys"])),
        or_dash(strs(&v["protected"]["paths"]))
    );
    let controls: Vec<String> =
        v["controls"].as_object().into_iter().flatten().map(|(k, d)| format!("{k} = {}", str_of(d))).collect();
    s += &format!("  controls   {}\n", or_dash(controls));
    s += &format!(
        "  protocols  {} (default {})\n",
        strs(&v["protocols"]["allowed"]).join(", "),
        str_of(&v["protocols"]["default"])
    );
    s += &format!(
        "  resources  {} GPU(s) per seed, {} MiB\n",
        v["resources"]["gpus_per_seed"], v["resources"]["gpu_mem_mib"]
    );
    if let Some(d) = v["data"].as_object() {
        let accepts: Vec<String> = d["accepts"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|a| format!("{} {}", str_of(&a["modality"]), str_of(&a["task"])))
            .collect();
        s += &format!(
            "  data       accepts {}; view builder {} (v{})\n",
            accepts.join(", "),
            str_of(&d["view_builder"]),
            d["view_builder_version"]
        );
    }
    let problems = strs(&v["problems"]);
    if !problems.is_empty() {
        s += &format!("  problems ({})\n", problems.len());
        for p in problems {
            s += &format!("    {p}\n");
        }
    }
    s += "published vs measured: synaptext report\n";
    for (i, n) in strs(&v["next"]).iter().enumerate() {
        s += &format!("{}{n}\n", if i == 0 { "next: " } else { "      " });
    }
    s
}

// ------------------------------------------------------------------------------------------------------ protocol

/// Every pipeline/protocols/<id>.toml, sorted by id, with the protocol or the error reading it.
fn protocol_files(repo: &Path) -> Vec<(String, Result<Protocol>)> {
    let mut files: Vec<_> = std::fs::read_dir(repo.join(protocol::DIR))
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
        .unwrap_or_default();
    files.sort();
    files
        .into_iter()
        .map(|f| (f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), Protocol::load(&f)))
        .collect()
}

/// The ids of the cards that allow each protocol.
fn allowed_by(repo: &Path) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (_, c) in cards(repo) {
        if let Ok(c) = c {
            for p in &c.protocols.allowed {
                out.entry(p.clone()).or_default().push(c.id.clone());
            }
        }
    }
    out
}

/// The split manifest: whether its bytes have the protocol's sha256, and the manifest when it parses.
fn manifest(repo: &Path, p: &Protocol) -> (Option<bool>, Option<Manifest>) {
    // a checkout protocol names its manifest relative to pipeline/
    let Ok(bytes) = std::fs::read(repo.join(protocol::BASE).join(&p.split.manifest)) else { return (None, None) };
    let matches = protocol::sha256_hex(&bytes) == p.split.sha256;
    (Some(matches), serde_json::from_slice(&bytes).ok())
}

fn participants(m: &Manifest) -> Value {
    let all: BTreeSet<&str> = m.units.iter().map(|u| u.participant.as_str()).collect();
    let mut by_role: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for u in &m.units {
        by_role.entry(u.role.as_str()).or_default().insert(u.participant.as_str());
    }
    let by_role: BTreeMap<&str, usize> = by_role.into_iter().map(|(r, s)| (r, s.len())).collect();
    json!({"n": all.len(), "by_role": by_role})
}

pub fn protocol_list(repo: &Path, cfg: &Config) -> Value {
    let cards = allowed_by(repo);
    let mut out = Vec::new();
    let mut unreadable = Vec::new();
    for (stem, p) in protocol_files(repo) {
        let p = match p {
            Ok(p) => p,
            Err(e) => {
                unreadable.push(json!({"file": format!("{}/{stem}.toml", protocol::DIR), "error": format!("{e:#}")}));
                continue;
            }
        };
        let (sha_ok, m) = manifest(repo, &p);
        out.push(json!({
            "id": p.id, "origin": {"kind": p.scope()}, "datasets": p.datasets, "held_out_unit": p.held_out_unit,
            "decoding": p.decoding,
            "input": p.real_input(),
            "headline": p.metrics.headline, "required_controls": p.controls.required,
            "units": m.as_ref().map(|m| m.counts.units), "by_role": m.as_ref().map(|m| &m.counts.by_role),
            "participants": m.as_ref().map(|m| participants(m)["n"].clone()),
            "manifest_sha256_matches": sha_ok,
            "cards": cards.get(&p.id).cloned().unwrap_or_default(),
            "problems": p.problems(repo, cfg, &stem).len(),
        }));
    }
    json!({"command": "protocol list", "ok": true, "protocols": out, "unreadable": unreadable})
}

// ------------------------------------------------------------------------------------------------ local protocols

/// A local protocol file and its split manifest: (protocol, manifest, whether the manifest has the pinned sha256).
fn local_read(path: &Path) -> Result<(Value, Option<Value>, bool)> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let t: toml::Value = toml::from_str(&text).with_context(|| format!("{}: not TOML", path.display()))?;
    let p = serde_json::to_value(t)?;
    let rel = p["split"]["manifest"].as_str().unwrap_or_default();
    let Ok(bytes) = std::fs::read(path.parent().unwrap_or(Path::new(".")).join(rel)) else {
        return Ok((p, None, false));
    };
    let ok = p["split"]["sha256"].as_str() == Some(protocol::sha256_hex(&bytes).as_str());
    Ok((p, serde_json::from_slice(&bytes).ok(), ok))
}

fn local_summary(p: &Value, m: Option<&Value>, sha_ok: bool, path: &Path) -> Value {
    let c = m.map(|m| m["counts"].clone()).unwrap_or(Value::Null);
    json!({
        "id": p["id"], "scope": "local", "origin": {"kind": "local", "plugins": p["plugins"].as_array().map(|a| a.iter().map(|x| x["name"].clone()).collect::<Vec<_>>()).unwrap_or_default()},
        "template": p["template"], "datasets": p["datasets"],
        "held_out_unit": p["held_out_unit"], "disjoint_on": p["disjoint_on"], "decoding": p["decoding"],
        "headline": p["metrics"]["headline"], "required_controls": p["controls"]["required"],
        "units": c["units"], "by_role": c["by_role"], "excluded": c["excluded"], "participants": c["participants"],
        "manifest_sha256_matches": sha_ok, "path": path.display().to_string(),
    })
}

/// Every <workspace>/protocols/local/*.toml, sorted by id.
fn local_list(dir: &Path) -> Vec<Value> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
        .unwrap_or_default();
    files.sort();
    files
        .iter()
        .map(|f| match local_read(f) {
            Ok((p, m, ok)) => local_summary(&p, m.as_ref(), ok, f),
            Err(e) => json!({"path": f.display().to_string(), "error": format!("{e:#}")}),
        })
        .collect()
}

fn local_show(dir: Option<&Path>, id: &str) -> Result<Value> {
    let Some(dir) = dir else { anyhow::bail!("no workspace, so no local protocols (set SYNAPTEXT_ROOT)") };
    let path = dir.join(format!("{}.toml", &id["local:".len()..]));
    if !path.is_file() {
        let have: Vec<String> = local_list(dir).iter().filter_map(|v| v["id"].as_str().map(String::from)).collect();
        let have: Vec<&str> = have.iter().map(String::as_str).collect();
        anyhow::bail!("no local protocol {id} in {}; the local protocols are: {}", dir.display(), list_or_none(&have));
    }
    let (p, m, ok) = local_read(&path)?;
    let mut v = local_summary(&p, m.as_ref(), ok, &path);
    v["command"] = json!("protocol show");
    v["ok"] = json!(true);
    for k in [
        "plugins",
        "dataset_sha256",
        "template_sha256",
        "view",
        "attestation",
        "split",
        "roles",
        "labels",
        "metrics",
        "controls",
        "compare",
    ] {
        v[k] = p[k].clone();
    }
    v["split"]["sha256_matches"] = json!(ok);
    v["leakage"] = m.as_ref().map(|m| m["leakage"].clone()).unwrap_or(Value::Null);
    v["problems"] = json!(if ok { vec![] } else { vec!["the split manifest is missing or differs from its sha256"] });
    Ok(v)
}

fn local_show_text(v: &Value) -> String {
    let roles: Vec<String> = v["by_role"].as_object().into_iter().flatten().map(|(r, n)| format!("{r} {n}")).collect();
    let mut s = format!(
        "{} (local, template {})
  dataset {}; held out by {}; disjoint on {}
  {} units ({}); manifest sha256 {}
",
        str_of(&v["id"]),
        str_of(&v["template"]),
        strs(&v["datasets"]).join(", "),
        str_of(&v["held_out_unit"]),
        str_of(&v["disjoint_on"]),
        v["units"],
        roles.join(", "),
        if v["manifest_sha256_matches"] == true { "matches" } else { "DIFFERS" },
    );
    s += &format!(
        "  headline {}; controls {}
  {}
",
        str_of(&v["metrics"]["headline"]),
        strs(&v["controls"]["required"]).join(", "),
        str_of(&v["path"])
    );
    for p in strs(&v["problems"]) {
        s += &format!("  problem: {p}\n");
    }
    s
}

pub fn protocol_show(repo: &Path, cfg: &Config, id: &str) -> Result<Value> {
    let files = protocol_files(repo);
    let Some((stem, p)) = files.iter().find(|(s, _)| s == id) else {
        let have: Vec<&str> = files.iter().map(|(s, _)| s.as_str()).collect();
        anyhow::bail!("no protocol {}/{id}.toml; the protocols are: {}", protocol::DIR, list_or_none(&have));
    };
    let p = p.as_ref().map_err(|e| anyhow::anyhow!("{e:#}"))?;
    let (sha_ok, m) = manifest(repo, p);
    let manifest = m.as_ref().map(|m| {
        json!({"schema": m.schema, "dataset": m.dataset, "units": m.counts.units, "by_role": m.counts.by_role,
               "by_task": m.counts.by_task, "excluded": m.counts.excluded, "participants": participants(m)})
    });
    let cards = allowed_by(repo).remove(&p.id).unwrap_or_default();
    let next: Vec<String> = cards.iter().map(|c| format!("synaptext zoo show {c}")).collect();
    let c = &p.compare;
    Ok(json!({
        "command": "protocol show", "ok": true,
        "id": p.id, "datasets": p.datasets, "view": p.view, "held_out_unit": p.held_out_unit,
        "decoding": p.decoding, "input": p.real_input(), "attestation": p.attestation,
        "exclude": p.exclude.as_ref().map(|x| json!({"reason": x.reason, "units": x.units.len()})),
        "split": {"manifest": p.split.manifest, "sha256": p.split.sha256, "sha256_matches": sha_ok},
        "manifest": manifest,
        "roles": p.roles,
        "labels": {"source": p.labels.source, "key": p.labels.key, "text": p.labels.text},
        "metrics": {"headline": p.metrics.headline, "primary": p.metrics.primary, "report": p.metrics.report},
        "controls": {"required": p.controls.required,
                     "null": p.controls.null.as_ref().map(|n| json!({"kind": n.kind, "within": n.within, "n": n.n}))},
        "compare": {"unit": c.unit, "test": c.test, "n": c.n, "alpha": c.alpha, "correction": c.correction,
                    "seeds_min": c.seeds_min, "brain_specific": c.brain_specific, "per_participant": c.per_participant},
        "drift": p.drift.as_ref().map(|d| json!({"experiment": d.experiment, "tolerance_points": d.tolerance_points,
                                                 "metric": d.metric, "cells": d.cells})),
        "cards": cards,
        "problems": p.problems(repo, cfg, stem),
        "next": next,
    }))
}

fn protocol_list_text(v: &Value) -> String {
    let ps = v["protocols"].as_array().cloned().unwrap_or_default();
    let mut s = format!("{}\n", plural(Some(ps.len() as u64), "protocol"));
    for p in &ps {
        let roles: Vec<String> =
            p["by_role"].as_object().into_iter().flatten().map(|(r, n)| format!("{r} {n}")).collect();
        s += &format!(
            "{}{}  datasets {}; {} units ({}), {} participants; headline {}; controls {}; cards {}\n",
            str_of(&p["id"]),
            if p["origin"]["kind"] == "shared" { " (shared)" } else { "" },
            strs(&p["datasets"]).join(", "),
            p["units"],
            roles.join(", "),
            p["participants"],
            str_of(&p["headline"]),
            strs(&p["required_controls"]).join(", "),
            or_dash(strs(&p["cards"]))
        );
        s += &format!("  held-out unit: {}\n", str_of(&p["held_out_unit"]));
        if p["manifest_sha256_matches"] != true {
            s += "  the split manifest is missing or does not have the protocol's sha256: synaptext check\n";
        }
        if p["problems"].as_u64().unwrap_or(0) > 0 {
            s += &format!("  {} problem(s): synaptext check\n", p["problems"]);
        }
    }
    for u in v["unreadable"].as_array().into_iter().flatten() {
        s += &format!("{}: {}\n", str_of(&u["file"]), str_of(&u["error"]));
    }
    let local = v["local"].as_array().cloned().unwrap_or_default();
    if !local.is_empty() {
        s += &format!("{} on this machine:\n", plural(Some(local.len() as u64), "local protocol"));
    }
    for p in &local {
        if p["error"].is_string() {
            s += &format!("{}: {}\n", str_of(&p["path"]), str_of(&p["error"]));
            continue;
        }
        let roles: Vec<String> =
            p["by_role"].as_object().into_iter().flatten().map(|(r, n)| format!("{r} {n}")).collect();
        s += &format!(
            "{}  template {}; dataset {}; held out by {}; {} units ({})\n",
            str_of(&p["id"]),
            str_of(&p["template"]),
            strs(&p["datasets"]).join(", "),
            str_of(&p["held_out_unit"]),
            p["units"],
            roles.join(", ")
        );
        let plugins = strs(&p["origin"]["plugins"]);
        if !plugins.is_empty() {
            s += &format!("  uses plugins: {}\n", plugins.join(", "));
        }
    }
    s += "next: synaptext protocol show <id>   (the protocol in full)\n";
    s
}

fn protocol_show_text(v: &Value) -> String {
    let mut s = format!("{}  datasets {}\n", str_of(&v["id"]), strs(&v["datasets"]).join(", "));
    s += &format!("  view           {}\n", str_of(&v["view"]));
    s += &format!("  held-out unit  {}\n", str_of(&v["held_out_unit"]));
    s += &format!(
        "  decoding       {} on input {} (teacher-forced cells are shown, never compared); attestation {}\n",
        str_of(&v["decoding"]),
        str_of(&v["input"]),
        v["attestation"].as_str().unwrap_or("none")
    );
    if let Some(x) = v["exclude"].as_object() {
        s += &format!("  excluded       {} units: {}\n", x["units"], str_of(&x["reason"]));
    }
    let sp = &v["split"];
    let state = match sp["sha256_matches"].as_bool() {
        Some(true) => "sha256 matches",
        Some(false) => "sha256 does NOT match: synaptext check",
        None => "missing",
    };
    s += &format!("  split          {} ({state})\n", str_of(&sp["manifest"]));
    if let Some(m) = v["manifest"].as_object() {
        let roles: Vec<String> =
            m["by_role"].as_object().into_iter().flatten().map(|(r, n)| format!("{r} {n}")).collect();
        let parts: Vec<String> =
            m["participants"]["by_role"].as_object().into_iter().flatten().map(|(r, n)| format!("{r} {n}")).collect();
        s += &format!("  units          {} ({})\n", m["units"], roles.join(", "));
        s += &format!("  participants   {} ({})\n", m["participants"]["n"], parts.join(", "));
        for (task, by) in m["by_task"].as_object().into_iter().flatten() {
            let r: Vec<String> = by.as_object().into_iter().flatten().map(|(r, n)| format!("{r} {n}")).collect();
            s += &format!("    {task}: {}\n", r.join(", "));
        }
    }
    let roles: Vec<String> =
        v["roles"].as_object().into_iter().flatten().map(|(r, n)| format!("{r} = {}", str_of(n))).collect();
    s += &format!("  roles          {} (protocol role = the loader's phase)\n", roles.join(", "));
    s += &format!(
        "  labels         from the {}, keyed by {}: {}\n",
        str_of(&v["labels"]["source"]),
        str_of(&v["labels"]["key"]),
        str_of(&v["labels"]["text"])
    );
    let mt = &v["metrics"];
    s += &format!(
        "  metrics        headline {}; primary {}; report {}\n",
        str_of(&mt["headline"]),
        strs(&mt["primary"]).join(", "),
        or_dash(strs(&mt["report"]))
    );
    s += &format!("  controls       required {}", strs(&v["controls"]["required"]).join(", "));
    if let Some(n) = v["controls"]["null"].as_object() {
        s += &format!("; null {} within {}, n {}", str_of(&n["kind"]), str_of(&n["within"]), n["n"]);
    }
    s += "\n";
    let c = &v["compare"];
    s += &format!(
        "  compare        {} test per {}, n {}, alpha {}, {} correction, at least {} seeds; DiD vs {}; per participant {}\n",
        str_of(&c["test"]),
        str_of(&c["unit"]),
        c["n"],
        c["alpha"],
        str_of(&c["correction"]),
        c["seeds_min"],
        strs(&c["brain_specific"]).join(", "),
        str_of(&c["per_participant"])
    );
    if let Some(d) = v["drift"].as_object() {
        s += &format!(
            "  drift          an anchor stays within {} points of {}\n",
            d["tolerance_points"],
            str_of(&d["experiment"])
        );
    }
    s += &format!("  cards          {}\n", or_dash(strs(&v["cards"])));
    let problems = strs(&v["problems"]);
    if !problems.is_empty() {
        s += &format!("  problems ({})\n", problems.len());
        for p in problems {
            s += &format!("    {p}\n");
        }
    }
    for (i, n) in strs(&v["next"]).iter().enumerate() {
        s += &format!("{}{n}\n", if i == 0 { "next: " } else { "      " });
    }
    s
}

// ---------------------------------------------------------------------------------------------------------- util

fn str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "-".into(),
        other => other.to_string(),
    }
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().map(str_of).collect()).unwrap_or_default()
}

/// "1 record", "2 records".
fn plural(n: Option<u64>, noun: &str) -> String {
    let n = n.unwrap_or(0);
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}

fn or_dash(v: Vec<String>) -> String {
    if v.is_empty() {
        "-".into()
    } else {
        v.join(", ")
    }
}

fn list_or_none(v: &[&str]) -> String {
    if v.is_empty() {
        "none".into()
    } else {
        v.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zoo::tests::{setup, CARD_TOML};

    #[test]
    fn zoo_list_shows_each_card_with_its_status_experiments_and_protocols() {
        let f = setup(CARD_TOML);
        std::fs::create_dir_all(f.paths.repo.join("pipeline/zoo/toy")).unwrap();
        let planned = CARD_TOML.replacen("id = \"wang_bart\"", "id = \"toy\"", 1).replacen(
            "adapter_api = 1",
            "adapter_api = 1\nstatus = \"planned\"",
            1,
        );
        std::fs::write(f.paths.repo.join("pipeline/zoo/toy/method.toml"), planned).unwrap();
        let v = zoo_list(&f.paths.repo, &f.cfg);
        assert_eq!((v["measured"].as_u64(), v["planned"].as_u64()), (Some(1), Some(1)));
        let m = &v["methods"].as_array().unwrap();
        assert_eq!(m.iter().map(|x| x["id"].as_str().unwrap()).collect::<Vec<_>>(), ["toy", "wang_bart"]);
        let w = &m[1];
        assert_eq!(w["status"], "measured");
        assert_eq!(w["problems"], 0);
        assert_eq!(w["protocols"], json!(["zuco1-srnrtsr-disjoint@1"]));
        assert_eq!(w["upstream"], json!(["MikeWangWZHL/EEG-To-Text@a07cf91452a4ee67eb413c38ff7bab56c6987545"]));
        let roles: Vec<(&str, &str)> = w["experiments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e["id"].as_str().unwrap(), e["role"].as_str().unwrap()))
            .collect();
        assert_eq!(roles, [("E2.2", "measured"), ("E2.5", "control")]);
        assert_eq!(m[0]["status"], "planned");
        let text = zoo_list_text(&v);
        assert!(text.starts_with("2 method cards (1 measured, 1 planned)"), "{text}");
    }

    #[test]
    fn zoo_list_marks_each_card_with_where_it_came_from() {
        let f = setup(CARD_TOML);
        let outside = f.paths.repo.parent().unwrap().join("vendor");
        std::fs::create_dir_all(outside.join("wang_bart")).unwrap();
        std::fs::write(
            outside.join("wang_bart").join(zoo::CARD),
            CARD_TOML.replace("adapter_api = 1", "adapter_api = 1\nstatus = \"planned\""),
        )
        .unwrap();
        std::fs::create_dir_all(outside.join("broken")).unwrap();
        std::fs::write(outside.join("broken").join(zoo::CARD), "id = ").unwrap();
        let doc = json!({"contributions": [
            {"name": "lab:wang_bart", "kind": "card", "source": "entry_point", "dist": "lab", "version": "1.0",
             "sha256": "s", "path": outside.join("wang_bart").display().to_string()},
            {"name": "lab:broken", "kind": "card", "source": "toml", "dist": "toml:lab", "version": "",
             "sha256": "t", "path": outside.join("broken").display().to_string()},
            {"name": "wang_bart", "kind": "card", "source": "builtin", "dist": "synaptext", "version": "",
             "sha256": "u", "path": f.paths.repo.join("pipeline/zoo/wang_bart").display().to_string()},
        ]});
        let plugins = parse_plugin_cards(&doc);
        assert_eq!(plugins.len(), 2, "the built-in card is the repository's, not a plugin's");
        let v = zoo_list_with(&f.paths.repo, &f.cfg, &plugins);
        let m = v["methods"].as_array().unwrap();
        assert_eq!((m[0]["name"].as_str(), m[0]["origin"]["kind"].as_str()), (Some("wang_bart"), Some("repo")));
        assert_eq!((m[1]["name"].as_str(), m[1]["origin"]["dist"].as_str()), (Some("lab:wang_bart"), Some("lab")));
        assert_eq!(m[1]["status"], "planned");
        assert_eq!(v["unreadable"][0]["name"], "lab:broken");
        assert!(zoo_list_text(&v).contains("lab:wang_bart"));
    }

    #[test]
    fn zoo_list_reports_an_unreadable_card_and_an_empty_zoo() {
        let f = setup("id = ");
        let v = zoo_list(&f.paths.repo, &f.cfg);
        assert_eq!(v["methods"], json!([]));
        assert_eq!(v["unreadable"][0]["dir"], "pipeline/zoo/wang_bart");
        std::fs::remove_dir_all(f.paths.repo.join("pipeline/zoo")).unwrap();
        let v = zoo_list(&f.paths.repo, &f.cfg);
        assert_eq!((v["methods"].clone(), v["unreadable"].clone()), (json!([]), json!([])));
    }

    #[test]
    fn zoo_show_gives_the_card_its_pins_env_lock_and_records() {
        let mut f = setup(CARD_TOML);
        f.cfg.experiments.iter_mut().find(|e| e.id == "E2.2").unwrap().methods = vec!["wang".into()];
        let (repo, cfg) = (&f.paths.repo, &f.cfg);
        std::fs::create_dir_all(repo.join("results/fam/wang")).unwrap();
        std::fs::write(
            repo.join("results/fam/wang/r1.json"),
            r#"{"run_id": "r1", "bench_commit": "abc1234", "written_utc": "2026-12-01T00:00:00Z"}"#,
        )
        .unwrap();
        let v = zoo_show(repo, cfg, "wang_bart").unwrap();
        assert_eq!(v["upstream"]["wang"]["commit"], "a07cf91452a4ee67eb413c38ff7bab56c6987545");
        assert_eq!(v["env"]["lock_sha256"], protocol::sha256_hex(b"torch==1.9.0+cu111\n"));
        assert_eq!(v["knobs"]["lr2"], json!({"flag": "-lr2", "value": 5e-7}));
        assert_eq!(v["protected"]["generate"]["num_beams"], 5);
        let e22 = &v["experiments"][0];
        assert_eq!((e22["id"].as_str(), e22["records"].as_u64()), (Some("E2.2"), Some(1)));
        assert_eq!(e22["record_files"][0]["path"], "results/fam/wang/r1.json");
        assert_eq!(e22["record_files"][0]["bench_commit"], "abc1234");
        assert_eq!(v["problems"], json!([]));
        assert_eq!(v["next"][1], "synaptext dev new <project dir> --from wang_bart --fork");
        let text = zoo_show_text(&v);
        assert!(
            text.contains("upstream   wang: MikeWangWZHL/EEG-To-Text@a07cf91452a4ee67eb413c38ff7bab56c6987545"),
            "{text}"
        );
        assert!(
            text.contains("results/fam/wang/r1.json") && text.contains("published vs measured: synaptext report"),
            "{text}"
        );
        // No published value, gap, tolerance or within/outside state appears in the view (docs/protocol.md section 1).
        assert_eq!(comparison_fields(&v), Vec::<String>::new());
    }

    /// The keys and values of `v` that would carry a comparison with a published value: a key named published,
    /// target, gap, tolerance or state (or with one of those as a part, e.g. `gap_points`), or a value that is a
    /// within / outside tolerance state. Control ids such as `derange_within_participant@1` are not one.
    fn comparison_fields(v: &Value) -> Vec<String> {
        const KEYS: [&str; 6] = ["published", "target", "targets", "gap", "tolerance", "state"];
        let mut out = Vec::new();
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    if k.split('_').any(|part| KEYS.contains(&part)) {
                        out.push(format!("key {k}"));
                    }
                    out.extend(comparison_fields(x));
                }
            }
            Value::Array(a) => a.iter().for_each(|x| out.extend(comparison_fields(x))),
            Value::String(s) => {
                let s = s.to_lowercase().replace('_', " ");
                if s.contains("within tolerance") || s.contains("outside tolerance") {
                    out.push(format!("value {s}"));
                }
            }
            _ => {}
        }
        out
    }

    #[test]
    fn the_comparison_field_check_can_fail() {
        let bad = json!({"a": [{"gap_points": 1.0}], "b": {"state": "within_tolerance"}, "c": "Outside tolerance"});
        assert_eq!(
            comparison_fields(&bad),
            ["key gap_points", "key state", "value within tolerance", "value outside tolerance"]
        );
        let ok = json!({"controls": {"shuffled": "derange_within_participant@1"}, "status": "measured"});
        assert!(comparison_fields(&ok).is_empty());
    }

    #[test]
    fn zoo_show_refuses_an_unknown_method_and_names_the_cards() {
        let f = setup(CARD_TOML);
        let e = zoo_show(&f.paths.repo, &f.cfg, "glim").unwrap_err();
        assert_eq!(format!("{e:#}"), "no method card pipeline/zoo/glim/method.toml; the zoo has: wang_bart");
        assert_eq!(crate::output::code_of(&e), crate::output::ERROR);
    }

    #[test]
    fn a_planned_card_points_to_method_check() {
        let f = setup(&CARD_TOML.replacen("adapter_api = 1", "adapter_api = 1\nstatus = \"planned\"", 1));
        let v = zoo_show(&f.paths.repo, &f.cfg, "wang_bart").unwrap();
        assert_eq!(
            (v["status"].as_str(), v["next"].clone()),
            (Some("planned"), json!(["synaptext method check wang_bart"]))
        );
    }

    #[test]
    fn protocol_list_and_show_count_the_manifest_and_name_the_cards() {
        let f = setup(CARD_TOML);
        let id = crate::protocol::tests::ID;
        let v = protocol_list(&f.paths.repo, &f.cfg);
        let p = &v["protocols"][0];
        assert_eq!(p["id"], id);
        assert_eq!((p["units"].as_u64(), p["participants"].as_u64()), (Some(4), Some(1)));
        assert_eq!(p["by_role"], json!({"train": 2, "val": 1, "test": 1}));
        assert_eq!((p["manifest_sha256_matches"].as_bool(), p["cards"].clone()), (Some(true), json!(["wang_bart"])));
        assert_eq!(p["problems"], 0);
        assert!(protocol_list_text(&v).contains("4 units (test 1, train 2, val 1), 1 participants"));

        let v = protocol_show(&f.paths.repo, &f.cfg, id).unwrap();
        assert_eq!(v["manifest"]["participants"], json!({"n": 1, "by_role": {"test": 1, "train": 1, "val": 1}}));
        assert_eq!(v["compare"]["brain_specific"], json!(["zero", "shuffled"]));
        assert_eq!(v["drift"]["tolerance_points"], 2.0);
        assert_eq!((v["split"]["sha256_matches"].as_bool(), v["problems"].clone()), (Some(true), json!([])));
        assert_eq!(v["next"], json!(["synaptext zoo show wang_bart"]));
        let text = protocol_show_text(&v);
        assert!(
            text.contains("split          protocols/splits/zuco1-srnrtsr-disjoint@1.json (sha256 matches)"),
            "{text}"
        );
        assert!(text.contains("drift          an anchor stays within 2.0 points of E2.5"), "{text}");
    }

    #[test]
    fn protocol_show_flags_a_changed_manifest_and_refuses_an_unknown_id() {
        let f = setup(CARD_TOML);
        let id = crate::protocol::tests::ID;
        let path = f.paths.repo.join(protocol::SPLITS_DIR).join(format!("{id}.json"));
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replacen("ZAB", "ZAC", 1)).unwrap();
        let v = protocol_show(&f.paths.repo, &f.cfg, id).unwrap();
        assert_eq!(v["split"]["sha256_matches"], false);
        assert!(!v["problems"].as_array().unwrap().is_empty());
        assert!(protocol_show_text(&v).contains("sha256 does NOT match"));
        let e = protocol_show(&f.paths.repo, &f.cfg, "x@1").unwrap_err();
        assert_eq!(format!("{e:#}"), format!("no protocol pipeline/protocols/x@1.toml; the protocols are: {id}"));
    }

    #[test]
    fn the_views_of_this_checkout_list_wang_bart_and_its_protocol() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&crate::paths::Paths::for_tests(repo.clone(), tmp.path().to_path_buf())).unwrap();
        let v = zoo_show(&repo, &cfg, "wang_bart").unwrap();
        assert_eq!((v["status"].as_str(), v["problems"].clone()), (Some("measured"), json!([])));
        let v = protocol_show(&repo, &cfg, "zuco1-srnrtsr-disjoint@1").unwrap();
        assert_eq!(v["manifest"]["by_role"]["test"], 1068);
        assert!(v["cards"].as_array().unwrap().iter().any(|c| c == "wang_bart"));
        let v2 = protocol_show(&repo, &cfg, "zuco1-srnrtsr-disjoint@2").unwrap();
        assert_eq!((&v2["manifest"]["by_role"], &v2["compare"]["unit"]), (&v["manifest"]["by_role"], &json!("text")));
    }

    #[test]
    fn local_protocols_are_listed_and_shown_with_their_manifest_check() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("splits")).unwrap();
        let manifest = br#"{"counts": {"units": 3, "by_role": {"train": 1, "val": 1, "test": 1}, "excluded": {},
            "participants": {"train": 1, "val": 1, "test": 1}}, "leakage": {}, "units": []}"#;
        std::fs::write(d.path().join("splits/rd-sentence@1.json"), manifest).unwrap();
        let toml = format!(
            "id = \"local:rd-sentence@1\"\nscope = \"local\"\ntemplate = \"sentences-generation@1\"\n\
             datasets = [\"local:rd\"]\nheld_out_unit = \"sentence\"\ndisjoint_on = \"text\"\n\
             [split]\nmanifest = \"splits/rd-sentence@1.json\"\nsha256 = \"{}\"\n\
             [metrics]\nheadline = \"bleu1.torchmetrics_word@1\"\n[controls]\nrequired = [\"noise\"]\n",
            protocol::sha256_hex(manifest)
        );
        std::fs::write(d.path().join("rd-sentence@1.toml"), toml).unwrap();
        let l = local_list(d.path());
        assert_eq!(l.len(), 1, "{l:?}");
        assert_eq!((l[0]["id"].as_str(), l[0]["units"].as_u64()), (Some("local:rd-sentence@1"), Some(3)));
        assert_eq!(l[0]["manifest_sha256_matches"], true);
        let v = local_show(Some(d.path()), "local:rd-sentence@1").unwrap();
        assert_eq!(
            (v["template"].as_str(), v["split"]["sha256_matches"].as_bool()),
            (Some("sentences-generation@1"), Some(true))
        );
        assert!(local_show_text(&v).contains("disjoint on text"));
        std::fs::write(d.path().join("splits/rd-sentence@1.json"), b"{}").unwrap();
        assert_eq!(local_list(d.path())[0]["manifest_sha256_matches"], false);
        let e = local_show(Some(d.path()), "local:nope@1").unwrap_err().to_string();
        assert!(e.contains("local:rd-sentence@1"), "{e}");
    }
}
