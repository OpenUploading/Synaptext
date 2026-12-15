//! `synaptext plugins list|check` (docs/plugins.md): the plugin registry as the core env's Python sees it. Runs
//! `python -m synaptext.plugins`, as `synaptext data` runs `python -m synaptext.datacard`, and prints its document.

use crate::data;
use crate::paths::Paths;
use anyhow::{Context, Result};
use clap::{builder::PossibleValuesParser, Args, Subcommand};
use std::path::{Path, PathBuf};

/// The kinds a plugin contributes (synaptext/plugins/api.py KINDS).
pub const KINDS: [&str; 5] = ["metric", "splitter", "control", "template", "card"];

#[derive(Args, Clone, Debug)]
pub struct PluginsArgs {
    #[command(subcommand)]
    pub cmd: PluginsCmd,
    /// Python with the core env's packages and the plugins installed (default: $SYNAPTEXT_PYTHON, else
    /// <workspace>/envs/core/bin/python).
    #[arg(long, global = true)]
    pub python: Option<PathBuf>,
}

#[derive(Subcommand, Clone, Debug)]
pub enum PluginsCmd {
    /// Every contribution: built in, from installed packages (entry point group `synaptext.plugins`) and from
    /// TOML registries (`synaptext-plugins.toml` in this directory,
    /// <workspace>/plugins.d/*.toml), each with its distribution, version and sha256, and the names refused.
    List {
        /// Only this kind.
        #[arg(long, value_parser = PossibleValuesParser::new(KINDS))]
        kind: Option<String>,
    },
    /// Run the contract test of each named contribution, or of every contribution of a named plugin (all when none
    /// is named). Exit 1 when one fails or a name was refused.
    Check {
        /// Contribution names (`example:cer.example@1`) or plugin names (`example`).
        names: Vec<String>,
    },
}

pub fn name(cmd: &PluginsCmd) -> &'static str {
    match cmd {
        PluginsCmd::List { .. } => "plugins list",
        PluginsCmd::Check { .. } => "plugins check",
    }
}

/// The module's arguments.
pub fn argv(cmd: &PluginsCmd, repo: &Path, workspace: &Path, project: &Path) -> Vec<String> {
    let mut v: Vec<String> = vec!["-m".into(), "synaptext.plugins".into()];
    for (flag, p) in [("--repo", repo), ("--workspace", workspace), ("--project", project)] {
        v.push(flag.into());
        v.push(p.display().to_string());
    }
    match cmd {
        PluginsCmd::List { kind } => {
            v.push("list".into());
            if let Some(k) = kind {
                v.extend(["--kind".into(), k.clone()]);
            }
        }
        PluginsCmd::Check { names } => {
            v.push("check".into());
            v.extend(names.iter().cloned());
        }
    }
    v
}

pub fn cmd(paths: &Paths, a: PluginsArgs, as_json: bool) -> Result<()> {
    let name = name(&a.cmd);
    let r = data::workspace(paths).and_then(|ws| {
        let cwd = std::env::current_dir().context("the current directory")?;
        data::run_module(paths, a.python.as_deref(), argv(&a.cmd, &paths.repo, &ws, &cwd))
    });
    data::print_doc(name, r, as_json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct T {
        #[command(flatten)]
        a: PluginsArgs,
    }

    fn parse(args: &[&str]) -> Result<PluginsCmd, clap::Error> {
        T::try_parse_from(std::iter::once("plugins").chain(args.iter().copied())).map(|t| t.a.cmd)
    }

    #[test]
    fn plugins_pass_their_arguments_to_the_module() {
        let (r, w, p) = (Path::new("/repo"), Path::new("/ws"), Path::new("/here"));
        let list = argv(&parse(&["list", "--kind", "metric"]).unwrap(), r, w, p).join(" ");
        assert_eq!(list, "-m synaptext.plugins --repo /repo --workspace /ws --project /here list --kind metric");
        let check = argv(&parse(&["check", "example", "example:cer.example@1"]).unwrap(), r, w, p).join(" ");
        assert!(check.ends_with(" check example example:cer.example@1"), "{check}");
        assert!(parse(&["list", "--kind", "reader"]).is_err());
        assert_eq!(name(&parse(&["check"]).unwrap()), "plugins check");
    }
}
