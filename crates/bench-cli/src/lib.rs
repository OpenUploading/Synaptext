//! `synaptext`: orchestration for Synaptext.
//!
//! The methods themselves stay in Python (the authors' code, run at a pinned commit); this binary owns everything
//! around them: dataset download and verification, resource gates of the machine it runs on (CPU share, GPUs,
//! disk, data), supervised launches, multi-stage pipelines, job bookkeeping, the published-vs-measured report
//! and the dashboard.
//! Inputs are declarative files under `pipeline/` (see crates/bench-cli/README.md).
//!
//! The crate is a library with two thin binaries: `synaptext` (src/bin/synaptext.rs), and `bench`, its older name,
//! kept until a later change removes it. Both call [`main`]; one library means the code is compiled and unit-tested
//! once.

mod audit;
mod browse;
mod config;
mod data;
mod dev;
mod doctor;
pub mod env;
mod fetch;
mod frozen;
mod gpu;
mod jobs;
pub mod legacy;
mod mcp;
mod measure;
mod method;
mod output;
mod paths;
mod pipeline;
mod plugins;
mod profile;
mod protocol;
mod report;
mod setup;
mod span_edits;
mod stability;
mod submit;
mod sys;
mod zoo;

use anyhow::Result;
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use std::ffi::OsString;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "synaptext",
    version,
    about = "Measure published brain-to-text methods with controls, and build on them for research and applications",
    long_about = "Measure published brain-to-text methods with the authors' code and leakage and shortcut controls, \
                  and build on them for research and applications: audit your own decoder, train a measured baseline \
                  on your own data, tune it, compare it against the controls, and take a model toward use with its \
                  records. Outputs are measured values with their controls (docs/research.md)."
)]
struct Cli {
    /// Repository checkout (default: $SYNAPTEXT_REPO, else the nearest parent directory with pipeline/experiments.toml,
    /// else the snapshot the synaptext wheel installed, copied to <workspace>/home/).
    #[arg(long, global = true)]
    repo: Option<PathBuf>,
    /// Print one JSON document on stdout. `run`, `fetch`, `dashboard` and `mcp` have none: with this flag they do
    /// nothing and exit 1 with an error document (exit codes: crates/bench-cli/README.md)
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Validate pipeline/ (experiments, datasets, resource rules) before anything starts.
    Check {
        /// Treat missing module files and Python envs of non-planned experiments as errors.
        #[arg(long)]
        strict: bool,
    },
    /// List experiments (with status and running jobs) and datasets (with manifest status).
    List,
    /// Download a dataset with resume and checksum verification, and write its manifest.
    Fetch {
        /// A dataset id from `synaptext list`, e.g. ds003626.
        dataset: String,
        /// Only verify files already on disk; never download.
        #[arg(long)]
        verify_only: bool,
        /// List remote files and show the plan; download and write nothing.
        #[arg(long)]
        dry_run: bool,
        /// Only files whose dataset-relative path matches this regex.
        #[arg(long)]
        include: Option<String>,
        /// Download into this directory instead of $SYNAPTEXT_DATA/<dest> (must be under $SYNAPTEXT_ROOT).
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Parallel transfers (default: fetch.jobs in bench.toml).
        #[arg(long)]
        jobs: Option<usize>,
        /// Re-hash files even if the manifest says they were verified.
        #[arg(long)]
        rehash: bool,
    },
    /// Check the resource gates and launch an experiment under a supervisor.
    Run {
        /// An experiment id from `synaptext list`, e.g. E1.1.
        experiment: String,
        /// GPU index to use; required when the experiment needs GPUs.
        #[arg(long = "gpu")]
        gpus: Vec<u32>,
        /// Show the gate decisions and the exact command; start nothing and write nothing.
        #[arg(long)]
        dry_run: bool,
        /// Supervise in this terminal instead of detaching.
        #[arg(long)]
        foreground: bool,
        /// Run with N worker processes instead of the experiment's `procs`: replaces the value of the `--jobs` in
        /// its args and counts N x cores_per_proc against the CPU budget.
        #[arg(long)]
        procs: Option<u32>,
        /// Extra arguments appended to the experiment's command (after `--`).
        #[arg(last = true)]
        extra: Vec<String>,
    },
    /// Multi-stage pipelines (pipeline/pipelines/<name>.toml): experiments and commands with dependencies.
    Pipeline {
        #[command(subcommand)]
        cmd: PipelineCmd,
    },
    /// Show bench jobs and the CPU share in use.
    Status {
        /// Include finished jobs.
        #[arg(long)]
        all: bool,
    },
    /// Stop a job started by `synaptext run` (SIGTERM to its process group, SIGKILL after the grace period).
    Stop {
        /// The job id that `synaptext run` printed (`synaptext status` lists them).
        job: String,
        /// Seconds between SIGTERM and SIGKILL.
        #[arg(long, default_value_t = 30)]
        grace: u64,
    },
    /// Published vs measured table from pipeline/published/targets.csv and results/.
    Report {
        /// Write the Markdown table here instead of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// results/README.md: every measured value by family and experiment (measured values only), with results/index.* and
    /// README.md's results section.
    Dashboard {
        /// Write here instead of results/README.md in the checkout.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Write nothing; fail if the page differs from what would be written (it is out of date).
        #[arg(long)]
        check: bool,
    },
    /// The results site (docs/site/) built from results/index.json: the measured values with their runs and control
    /// charts, the documentation pages, and the data the page reads.
    Site {
        /// Directory to write the site to (created if needed).
        #[arg(long)]
        out: PathBuf,
    },
    /// Leakage and shortcut controls on any decoder's saved predictions or a dataset; writes an audit record
    /// (docs/audit.md).
    #[command(after_help = audit::AFTER_HELP)]
    Audit(audit::AuditArgs),
    /// Recordings of your own as a dataset the toolkit can use (docs/data.md): `add` reads BIDS or the minimal layout
    /// and writes a card, a files manifest, an item index and a local label store; `check` validates it; `list` and
    /// `show`. The recordings are never copied.
    Data(data::DataArgs),
    /// The plugin registry (docs/plugins.md): `list` shows every metric, splitter, control, protocol template and
    /// method card, built in or from installed packages and TOML registries, with its provenance; `check` runs their
    /// contract tests.
    Plugins(plugins::PluginsArgs),
    /// MCP server on stdio, for agents that do not use a shell: `list`, `check`, `report`, `status`, `doctor`, the
    /// results index and the dry runs of `run` and `audit` as tools (crates/bench-cli/MCP.md).
    Mcp {
        /// Also offer the tools that start, stop or download something (run, stop, fetch, audit, background tasks).
        #[arg(long)]
        allow_launch: bool,
        /// Time limit in seconds for a tool that runs in the foreground (background tasks have none).
        #[arg(long, default_value_t = 300)]
        timeout_s: u64,
    },
    /// What this machine has and lacks, and which experiments it can run (and which `measure` supports).
    Doctor,
    /// Build the core Python env (<workspace>/envs/core) with uv: the env of `audit` and of the inner-speech runs.
    ///
    /// The same step as `measure`'s env step. Idempotent: a second call checks the env and builds nothing. Asks
    /// nothing. Exit 0 when the env is ready, 1 when a step failed or uv is missing.
    Setup {
        /// What to build: `core` is the only one so far.
        #[arg(value_enum)]
        what: setup::What,
        /// Also install an optional extra of the core env (repeat): nibabel (fMRI NIfTI headers), h5py (H5 and .hf5
        /// recordings). `synaptext data add` names the extra a reader needs.
        #[arg(long = "extra", value_parser = ["nibabel", "h5py"])]
        extra: Vec<String>,
    },
    /// From a fresh clone to a measured value: checks, environment, data (asks first), run, comparison with the
    /// published value. Resumable.
    ///
    /// The run is `synaptext run <experiment> --foreground` with every gate on; a second invocation skips the steps
    /// already done. Exit 0 only when the run wrote a record, 3 when this machine cannot run the experiment or
    /// `measure` does not support it yet, 4 when a download needs `--yes`.
    Measure(MeasureArgs),
    /// The old name of `measure`: prints one note on stderr, then runs `measure` (deprecated since 0.1.0;
    /// docs/stability.md, "Deprecation").
    #[command(name = "reproduce", hide = true)]
    Reproduce(MeasureArgs),
    /// Add a method to the bench (docs/extending.md): `new` scaffolds its card, run module, SPEC section and
    /// experiment entry; `check` lists what it still needs before `synaptext measure` can run it.
    Method {
        #[command(subcommand)]
        cmd: method::MethodCmd,
    },
    /// The method cards the dev layer builds on (pipeline/zoo/): `list` (the default) shows each, measured,
    /// planned or example; `show <method>` gives one in full with the experiments and results/ records behind it. Reads the
    /// checkout only.
    Zoo {
        #[command(subcommand)]
        cmd: Option<browse::ZooCmd>,
    },
    /// The locked protocols (pipeline/protocols/): `list` (the default) shows each with its unit counts and the cards that
    /// allow it; `show <id>` gives one in full (split manifest, metrics, controls, comparison and drift rules).
    /// Reads the checkout only.
    Protocol {
        #[command(subcommand)]
        cmd: Option<browse::ProtocolCmd>,
    },
    /// Development layer (docs/design/dev-layer.md): `new` project, `check` a config, `setup` a local protocol's view,
    /// `prereg` a test comparison, `drift` of an anchor's test cells.
    Dev {
        #[command(subcommand)]
        cmd: dev::DevCmd,
    },
    /// Train a dev config (or, with --anchor, its anchor): one job per seed, one GPU each, then the val evaluation
    /// and the dev record in the project's records/. Never writes to results/.
    Train(dev::TrainArgs),
    /// Evaluate a trained dev run on the test split: counted in the project's test-use ledger; the config's first
    /// test use freezes its [compare] block.
    Test(dev::TestArgs),
    /// Search a card's knobs on val (a grid or a random search declared in a space file before the first run): each
    /// trial a dev run counted in the ledger, the best chosen on val only. Test stays untouched until the chosen
    /// config is trained again at the card's seeds, preregistered (`synaptext dev prereg`) and tested.
    Tune {
        #[command(subcommand)]
        cmd: dev::TuneCmd,
    },
    /// Compare a dev run with its anchor under the protocol's locked rule (swap test, Holm, the controls'
    /// difference-in-differences) and give the outcome. Exit 0, 5 invalid, 6 inconclusive.
    Compare(dev::CompareArgs),
    /// Package a dev run (after `synaptext test`) or a `synaptext audit` record as a community submission for
    /// results/submissions/<family>/<slug>/: the records, the comparison, the ledger, checksums and a checklist
    /// (docs/submit.md). Refuses, writing nothing, when controls, the ledger or the anchor are missing.
    Submit(submit::SubmitArgs),
    /// Recompute each dev submission's comparison from its per-unit scores (the core env's `synaptext.compare`, on the
    /// submission's own records and sidecars) and hold the result to its compare.json; with --mark, set a matching
    /// one's tier to `recomputed`. Default: every submission under results/submissions/. Exit 1 when one differs.
    Recompute(submit::recompute::RecomputeArgs),
    /// Internal: supervise a launched job (started by `synaptext run`).
    #[command(name = "_supervise", hide = true)]
    Supervise { job: String },
    /// Internal: run one background task of `synaptext mcp` (started by the server).
    #[command(name = "_mcp_task", hide = true)]
    McpTask { dir: PathBuf },
    /// Internal (families' setup scripts call it): span edits, our changes to an upstream checkout without its text
    /// (docs/span-edits.md).
    #[command(name = "_span_edits", hide = true)]
    SpanEdits {
        #[command(subcommand)]
        cmd: SpanEditsCmd,
    },
    /// Never parsed: what `take_dev` leaves in place of a dev command it took.
    #[command(skip)]
    Taken,
}

#[derive(Subcommand)]
enum SpanEditsCmd {
    /// Apply edit files in order to the tree DIR (a `series` file lists them). Every anchor and check is verified
    /// before anything is written; exit 1, writing nothing, when one fails.
    #[command(hide = true)]
    Apply {
        /// The tree to edit: an upstream checkout at the pinned commit.
        #[arg(long)]
        to: PathBuf,
        /// Verify only: write nothing.
        #[arg(long)]
        check: bool,
        /// The edit files, in the order to apply them.
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Exit 1 when a span's text holds a whole line (stripped, not blank) of the upstream file it edits, as that file
    /// stands in the pristine checkout DIR. Findings name the edit and the line of its text, never the text.
    #[command(hide = true)]
    Clean {
        /// The pristine upstream checkout at the pinned commit.
        #[arg(long)]
        upstream: PathBuf,
        /// The edit files to check.
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Convert a patch (`git diff` or `git format-patch`) into an edit file, printed on stdout. A new file's content
    /// is written under --add-dir, a directory beside the edit file, which names it `<DIR's last name>/<path>`.
    #[command(hide = true)]
    FromPatch {
        /// The patch file to convert.
        patch: PathBuf,
        /// The upstream it applies to, `owner/repo@sha`.
        #[arg(long)]
        upstream: Option<String>,
        /// Where a new file's content is written (a directory beside the edit file).
        #[arg(long)]
        add_dir: Option<PathBuf>,
        /// The tree as it stands before this patch: the edit file then holds each touched file's sha256 before and
        /// after (`[[check]]`), computed by applying it in memory. Adds are read relative to the current directory.
        #[arg(long)]
        before: Option<PathBuf>,
    },
}

/// `synaptext _span_edits`: needs no checkout and no resource rules.
fn span_edits_main(cmd: SpanEditsCmd, json: bool) -> Result<()> {
    let (doc, ok) = match cmd {
        SpanEditsCmd::Apply { to, check, files } => (span_edits::cmd_apply(&to, &files, check), true),
        SpanEditsCmd::Clean { upstream, files } => match span_edits::cmd_clean(&upstream, &files) {
            Ok((v, ok)) => (Ok(v), ok),
            Err(e) => (Err(e), false),
        },
        SpanEditsCmd::FromPatch { patch, upstream, add_dir, before } => {
            let text = span_edits::cmd_from_patch(&patch, upstream.as_deref(), add_dir.as_deref(), before.as_deref())?;
            print!("{text}");
            return Ok(());
        }
    };
    if json {
        output::emit(
            "_span_edits",
            doc.map(|v| output::Doc { value: v, code: if ok { output::OK } else { output::ERROR } }),
        );
    }
    let v = doc?;
    eprintln!("{}", serde_json::to_string_pretty(&v)?);
    if !ok {
        std::process::exit(output::ERROR);
    }
    Ok(())
}

#[derive(clap::Args)]
struct MeasureArgs {
    /// An experiment id from `synaptext list`, e.g. E1.1.
    experiment: String,
    /// GPU index to use; required when the experiment needs GPUs.
    #[arg(long = "gpu")]
    gpus: Vec<u32>,
    /// Download the experiment's datasets without asking (they are listed with size and licence first).
    #[arg(long)]
    yes: bool,
}

impl MeasureArgs {
    fn into_args(self, json: bool) -> measure::Args {
        measure::Args { experiment: self.experiment, gpus: self.gpus, yes: self.yes, json }
    }
}

/// A command called by its old name: one note on stderr, then the command under its new name. Exit code and
/// output are the new command's.
fn renamed(cmd: Cmd) -> Cmd {
    match cmd {
        Cmd::Reproduce(m) => {
            output::deprecated("reproduce", "measure", "0.1.0");
            Cmd::Measure(m)
        }
        c => c,
    }
}

#[derive(Subcommand)]
enum PipelineCmd {
    /// Run the stages in dependency order, every ready stage at once, one GPU stage per approved GPU; skip stages
    /// already marked done (the CLI guide says where); exit non-zero listing the stages that failed.
    Run {
        /// Pipeline file (or a name under pipeline/pipelines/).
        file: PathBuf,
    },
    /// Validate the pipeline and print the plan (selection, markers, run ids, commands); start nothing, write
    /// nothing.
    Check {
        /// Pipeline file (or a name under pipeline/pipelines/).
        file: PathBuf,
    },
}

/// The name the CLI shows in `--help`, `--version` and usage errors: `bench` when the program was started under its
/// older name, `synaptext` otherwise. Nothing else differs.
pub fn display_name(argv0: Option<&std::ffi::OsStr>) -> &'static str {
    let stem = argv0.and_then(|a| std::path::Path::new(a).file_stem()).and_then(|s| s.to_str());
    match stem {
        Some("bench") => "bench",
        _ => "synaptext",
    }
}

/// The entry point of the two binaries.
/// The command-line definition, for the CLI reference of the docs site (report/docs.rs), with the stability marks
/// `--help` shows (stability.rs).
pub fn cli_command() -> clap::Command {
    help_layout(stability::mark(Cli::command()))
}

/// The commands the top-level `--help` lists first, in this order: the three main uses.
const MAIN_FIRST: [&str; 3] = ["audit", "measure", "dev"];

/// The commands that keep the bench's own pipelines, records and pages: listed under a heading of their own, after
/// the others.
const MAINTAINER: [&str; 6] = ["pipeline", "report", "dashboard", "site", "recompute", "method"];

/// The top-level `--help`'s closing block: one command for each main use.
const EXAMPLES: &str = "Examples:
  synaptext audit --example honest                          audit a synthetic decoder whose outcome is known
  synaptext measure E1.1                                    measure a published experiment with its controls
  synaptext dev new ~/my-project --from linear_eeg_example  start a project on a baseline (docs/research.md)
";

/// The top-level `--help`: the commands in two groups, the main ones first (audit, measure, dev, then the rest in
/// their order) and the maintainers' after, then the options and the examples. Each group is laid out by clap
/// itself; the subcommands' own help pages keep clap's default layout.
fn help_layout(cmd: clap::Command) -> clap::Command {
    let shown: Vec<clap::Command> = cmd.get_subcommands().filter(|s| !s.is_hide_set()).cloned().collect();
    let (mut main, maint): (Vec<_>, Vec<_>) = shown.into_iter().partition(|s| !MAINTAINER.contains(&s.get_name()));
    let first = |n: &str| MAIN_FIRST.iter().position(|m| *m == n).unwrap_or(MAIN_FIRST.len());
    main.sort_by_key(|s| first(s.get_name()));
    let group = |subs: Vec<clap::Command>| {
        let mut g = clap::Command::new("group").disable_help_subcommand(true).help_template("{subcommands}");
        for (i, s) in subs.into_iter().enumerate() {
            g = g.subcommand(s.display_order(i));
        }
        g.render_help().to_string().trim_end().to_string()
    };
    let template = format!(
        "{{before-help}}{{about-with-newline}}\n{{usage-heading}} {{usage}}\n\nCommands:\n{}\n\nMaintainer \
         commands:\n{}\n\nOptions:\n{{options}}\n\n{EXAMPLES}{{after-help}}",
        group(main),
        group(maint)
    );
    cmd.help_template(template)
}

pub fn main() {
    output::end_quietly_on_a_closed_pipe();
    env::adopt_old_names();
    env::adopt_absolute_paths();
    if let Err(e) = real_main() {
        eprintln!("error: {e:#}");
        std::process::exit(output::code_of(&e));
    }
}

/// The end of a command line clap did not take. `--help` and `--version` print on stdout and exit 0; a usage error is
/// clap's message on stderr and exit 2. With `--json` a usage error also gives the error document on stdout.
fn usage_exit(e: &clap::Error) -> ! {
    let args: Vec<OsString> = std::env::args_os().skip(1).take_while(|a| a != "--").collect();
    if !e.use_stderr() || !args.iter().any(|a| a == "--json") {
        e.exit();
    }
    let text = e.render().to_string();
    let msg = match text.trim_end().strip_prefix("error: ") {
        Some(m) => m.to_string(),
        // clap answers a group without its subcommand (`synaptext dev`) with the help page alone
        None => format!("a subcommand is missing\n\n{}", text.trim_end()),
    };
    output::emit(&command_path(&args), Err(output::coded(e.exit_code(), msg)))
}

/// The `command` of a usage error's document: the subcommands named in `args` ("dev check"), or `synaptext`.
fn command_path(args: &[OsString]) -> String {
    let mut cmd = Cli::command();
    let mut path: Vec<String> = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if i > 0 && args[i - 1] == "--repo" {
            continue;
        }
        if let Some(sub) = cmd.find_subcommand(a).cloned() {
            path.push(sub.get_name().to_string());
            cmd = sub;
        }
    }
    if path.is_empty() {
        "synaptext".into()
    } else {
        path.join(" ")
    }
}

fn real_main() -> Result<()> {
    let name = display_name(std::env::args_os().next().as_deref());
    let matches = cli_command().name(name).bin_name(name).try_get_matches().unwrap_or_else(|e| usage_exit(&e));
    let mut cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| usage_exit(&e));
    cli.cmd = renamed(cli.cmd);
    if let Cmd::Audit(mut a) = cli.cmd {
        // `synaptext audit` writes its own document and exit code (docs/audit.md) and needs no resource rules. Its own
        // `--json` (after the subcommand) and the global one (before it) mean the same.
        a.json |= cli.json;
        let paths = match paths::Paths::discover(cli.repo) {
            Ok(p) => p,
            Err(e) if cli.json => output::emit("audit", Err(e)),
            Err(e) => return Err(e),
        };
        return audit::cmd(&paths, a);
    }
    if let Cmd::SpanEdits { cmd } = cli.cmd {
        return span_edits_main(cmd, cli.json);
    }
    if let Cmd::Protocol { cmd: Some(browse::ProtocolCmd::New(a)) } = &cli.cmd {
        // `synaptext protocol new` runs Python and prints its document and exit code, as `synaptext data` does.
        let paths = match paths::Paths::discover(cli.repo.clone()) {
            Ok(p) => p,
            Err(e) if cli.json => output::emit("protocol new", Err(e)),
            Err(e) => return Err(e),
        };
        return data::protocol_new(&paths, a, cli.json);
    }
    if let Cmd::Plugins(a) = cli.cmd {
        let name = plugins::name(&a.cmd);
        let paths = match paths::Paths::discover(cli.repo) {
            Ok(p) => p,
            Err(e) if cli.json => output::emit(name, Err(e)),
            Err(e) => return Err(e),
        };
        return plugins::cmd(&paths, a, cli.json);
    }
    if let Cmd::Data(a) = cli.cmd {
        // `synaptext data` runs Python and prints its document and exit code, as audit does; it needs no resource rules.
        let name = data::name(&a.cmd);
        let paths = match paths::Paths::discover(cli.repo) {
            Ok(p) => p,
            Err(e) if cli.json => output::emit(name, Err(e)),
            Err(e) => return Err(e),
        };
        return data::cmd(&paths, a, cli.json);
    }
    if cli.json {
        json_main(cli);
    }
    let paths = paths::Paths::discover(cli.repo)?;
    let cfg = config::Config::load(&paths)?;
    if let Some(d) = dev_command(cli.cmd.take_dev()) {
        let doc = dev::dispatch(&paths, &cfg, d, false)?;
        if doc.code != output::OK {
            std::process::exit(doc.code);
        }
        return Ok(());
    }
    match cli.cmd {
        Cmd::Check { strict } => report::cmd_check(&paths, &cfg, strict),
        Cmd::List => report::cmd_list(&paths, &cfg),
        Cmd::Fetch { dataset, verify_only, dry_run, include, dest, jobs, rehash } => {
            fetch::cmd(&paths, &cfg, &fetch::FetchArgs { dataset, verify_only, dry_run, include, dest, jobs, rehash })
        }
        Cmd::Run { experiment, gpus, dry_run, foreground, procs, extra } => {
            jobs::cmd_run(&paths, &cfg, &jobs::RunArgs { experiment, gpus, dry_run, foreground, procs, extra })
        }
        Cmd::Pipeline { cmd: PipelineCmd::Run { file } } => pipeline::cmd_run(&paths, &cfg, &file),
        Cmd::Pipeline { cmd: PipelineCmd::Check { file } } => pipeline::cmd_check(&paths, &cfg, &file),
        Cmd::Status { all } => jobs::cmd_status(&paths, &cfg, all),
        Cmd::Stop { job, grace } => jobs::cmd_stop(&paths, &cfg, &job, grace),
        Cmd::Report { out } => report::cmd_report(&paths, &cfg, out.as_deref()),
        Cmd::Dashboard { out, check } => report::cmd_dashboard(&paths, &cfg, out.as_deref(), check),
        Cmd::Site { out } => report::cmd_site(&paths, &cfg, &out),
        Cmd::Submit(a) => submit::cmd(&paths, &a, false).map(|_| ()),
        Cmd::Recompute(a) => {
            let doc = submit::recompute::cmd(&paths, &a, false)?;
            if doc.code != output::OK {
                std::process::exit(doc.code);
            }
            Ok(())
        }
        Cmd::Audit(_) | Cmd::Data(_) | Cmd::Plugins(_) | Cmd::SpanEdits { .. } => unreachable!("handled above"),
        Cmd::Supervise { job } => jobs::cmd_supervise(&paths, &cfg, &job),
        Cmd::Mcp { allow_launch, timeout_s } => mcp::cmd(&paths, &cfg, &mcp::Options { allow_launch, timeout_s }),
        Cmd::McpTask { dir } => mcp::tasks::cmd_wrapper(&paths, &dir),
        Cmd::Doctor => doctor::cmd(&paths, &cfg),
        Cmd::Setup { what, extra } => setup::cmd(&paths, &cfg, what, &extra, false).map(|_| ()),
        Cmd::Measure(m) => measure::cmd(&paths, &cfg, &m.into_args(false)).map(|_| ()),
        Cmd::Method { cmd } => {
            let doc = method::dispatch(&paths, &cfg, cmd, false)?;
            if doc.code != output::OK {
                std::process::exit(doc.code);
            }
            Ok(())
        }
        Cmd::Zoo { cmd } => browse::zoo(&paths, &cfg, cmd, false).map(|_| ()),
        Cmd::Protocol { cmd } => browse::protocol(&paths, &cfg, cmd, false).map(|_| ()),
        Cmd::Reproduce(_) => unreachable!("renamed to measure above"),
        Cmd::Dev { .. } | Cmd::Train(_) | Cmd::Test(_) | Cmd::Compare(_) | Cmd::Tune { .. } => {
            unreachable!("dev commands handled above")
        }
        Cmd::Taken => unreachable!("only take_dev leaves this"),
    }
}

impl Cmd {
    /// The dev-layer command, if this is one (leaving `Taken` behind); else None and the command is unchanged.
    fn take_dev(&mut self) -> Option<Cmd> {
        match self {
            Cmd::Dev { .. } | Cmd::Train(_) | Cmd::Test(_) | Cmd::Compare(_) | Cmd::Tune { .. } => {
                Some(std::mem::replace(self, Cmd::Taken))
            }
            _ => None,
        }
    }
}

fn dev_command(c: Option<Cmd>) -> Option<dev::Command> {
    match c? {
        Cmd::Dev { cmd } => Some(dev::Command::Dev(cmd)),
        Cmd::Train(a) => Some(dev::Command::Train(a)),
        Cmd::Test(a) => Some(dev::Command::Test(a)),
        Cmd::Compare(a) => Some(dev::Command::Compare(a)),
        Cmd::Tune { cmd } => Some(dev::Command::Tune(cmd)),
        _ => None,
    }
}

/// `--json`: one document on stdout for the commands that have one; exits with the document's code.
fn json_main(cli: Cli) -> ! {
    let name = match &cli.cmd {
        Cmd::Check { .. } => "check",
        Cmd::List => "list",
        Cmd::Status { .. } => "status",
        Cmd::Report { .. } => "report",
        Cmd::Doctor => "doctor",
        Cmd::Setup { .. } => "setup",
        Cmd::Measure(_) => "measure",
        Cmd::Method { cmd: method::MethodCmd::New(_) } => "method new",
        Cmd::Method { cmd: method::MethodCmd::Check { .. } } => "method check",
        Cmd::Zoo { cmd } => browse::zoo_name(cmd),
        Cmd::Protocol { cmd } => browse::protocol_name(cmd),
        Cmd::Fetch { .. } => "fetch",
        Cmd::Run { .. } => "run",
        Cmd::Stop { .. } => "stop",
        Cmd::Dashboard { .. } => "dashboard",
        Cmd::Site { .. } => "site",
        Cmd::Pipeline { cmd: PipelineCmd::Check { .. } } => "pipeline check",
        Cmd::Pipeline { cmd: PipelineCmd::Run { .. } } => "pipeline run",
        Cmd::Dev { cmd: dev::DevCmd::New { .. } } => "dev new",
        Cmd::Dev { cmd: dev::DevCmd::Check { .. } } => "dev check",
        Cmd::Dev { cmd: dev::DevCmd::Setup { .. } } => "dev setup",
        Cmd::Dev { cmd: dev::DevCmd::Prereg { .. } } => "dev prereg",
        Cmd::Dev { cmd: dev::DevCmd::Drift { .. } } => "dev drift",
        Cmd::Train(_) => "train",
        Cmd::Test(_) => "test",
        Cmd::Compare(_) => "compare",
        Cmd::Tune { cmd: dev::TuneCmd::New { .. } } => "tune new",
        Cmd::Tune { cmd: dev::TuneCmd::Run { .. } } => "tune run",
        Cmd::Tune { cmd: dev::TuneCmd::Show { .. } } => "tune show",
        Cmd::Submit(_) => "submit",
        Cmd::Recompute(_) => "recompute",
        Cmd::Mcp { .. } => "mcp",
        _ => "synaptext",
    };
    let mut cli = cli;
    let run = || -> Result<output::Doc> {
        let paths = paths::Paths::discover(cli.repo)?;
        let cfg = config::Config::load(&paths)?;
        if let Some(d) = dev_command(cli.cmd.take_dev()) {
            return dev::dispatch(&paths, &cfg, d, true);
        }
        match cli.cmd {
            Cmd::Check { strict } => report::json::check(&paths, &cfg, strict),
            Cmd::List => report::list_json(&paths, &cfg),
            Cmd::Status { all } => jobs::status_json(&paths, &cfg, all),
            Cmd::Stop { job, grace } => jobs::stop_json(&paths, &cfg, &job, grace),
            Cmd::Report { out: Some(_) } => anyhow::bail!("--out writes Markdown; drop it with --json"),
            Cmd::Report { out: None } => report::json::report(&paths, &cfg),
            Cmd::Doctor => doctor::json(&paths, &cfg),
            Cmd::Setup { what, extra } => setup::cmd(&paths, &cfg, what, &extra, true),
            Cmd::Measure(m) => measure::cmd(&paths, &cfg, &m.into_args(true)),
            Cmd::Method { cmd } => method::dispatch(&paths, &cfg, cmd, true),
            Cmd::Zoo { cmd } => browse::zoo(&paths, &cfg, cmd, true),
            Cmd::Protocol { cmd } => browse::protocol(&paths, &cfg, cmd, true),
            Cmd::Pipeline { cmd: PipelineCmd::Check { file } } => pipeline::check_json(&paths, &cfg, &file),
            Cmd::Pipeline { cmd: PipelineCmd::Run { file } } => pipeline::run_json(&paths, &cfg, &file),
            Cmd::Site { out } => report::site::json(&paths, &cfg, &out),
            Cmd::Submit(a) => submit::cmd(&paths, &a, true),
            Cmd::Recompute(a) => submit::recompute::cmd(&paths, &a, true),
            _ => anyhow::bail!("{name} has no JSON document; run it without --json"),
        }
    };
    output::emit(name, run())
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;
    use std::collections::BTreeSet;

    /// clap's own consistency checks over every subcommand (conflicting flags, bad defaults), here rather than in a
    /// user's shell.
    #[test]
    fn the_command_line_definition_is_consistent() {
        super::Cli::command().debug_assert();
    }

    /// `synaptext audit x --json` (audit's own flag) and `synaptext --json audit x` (the global one) both give audit a JSON
    /// document: real_main passes `a.json || cli.json`. Which of the two fields clap sets is clap's business.
    #[test]
    fn audit_json_works_before_and_after_the_subcommand() {
        let audit_json = |args: &[&str]| {
            let cli = <super::Cli as clap::Parser>::try_parse_from(args).unwrap();
            match cli.cmd {
                super::Cmd::Audit(a) => a.json || cli.json,
                _ => panic!("not audit"),
            }
        };
        assert!(audit_json(&["bench", "audit", "spec.toml", "--json"]));
        assert!(audit_json(&["bench", "--json", "audit", "spec.toml"]));
        assert!(!audit_json(&["bench", "audit", "spec.toml"]));
        let list = <super::Cli as clap::Parser>::try_parse_from(["bench", "list", "--json"]).unwrap();
        assert!(list.json);
    }

    /// The agent check of PLAN's "Finished means" that needs no node: what AGENTS.md tells an agent to type and to
    /// expect is what this `synaptext` takes and does. Every command of its Commands table and its code blocks parses
    /// (placeholders filled in), its exit-code table names the codes the code uses, and the experiments it says
    /// have run end to end on a fresh machine are `recipes::RUN_END_TO_END`. An agent following it end to end on a
    /// machine is not covered here.
    #[test]
    fn agents_md_commands_exit_codes_and_fresh_machine_list_match_the_cli() {
        let doc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../AGENTS.md")).unwrap();
        let alt = regex::Regex::new(r"(\S*?)\\\|\S+").unwrap();
        let angle = regex::Regex::new(r"<[^>]+>").unwrap();
        let upper = regex::Regex::new(r"\b[A-Z]+\b").unwrap();
        let fill = |cmd: &str| -> Vec<String> {
            let c = alt.replace_all(cmd, "$1");
            let c = angle.replace_all(&c, "x");
            let c =
                upper.replace_all(&c, |m: &regex::Captures| if &m[0] == "N" { "0".into() } else { "x".to_string() });
            c.replace(['[', ']'], "").replace(" ...", "").split_whitespace().map(str::to_string).collect()
        };
        let parses = |cmd: &str| {
            let args = fill(cmd);
            assert_eq!(args.first().map(String::as_str), Some("synaptext"), "{cmd}");
            if let Err(e) = <super::Cli as clap::Parser>::try_parse_from(&args) {
                panic!("AGENTS.md: `{cmd}` ({args:?}) does not parse: {e}");
            }
        };

        // The Commands table: every backticked `synaptext ...` of a row's first cell.
        let tick = regex::Regex::new(r"`(synaptext [^`]+)`").unwrap();
        let mut n = 0;
        for row in doc.lines().filter(|l| l.starts_with("| `synaptext ")) {
            let first = row.trim_start_matches('|').split(" | ").next().unwrap();
            for c in tick.captures_iter(first) {
                parses(&c[1]);
                n += 1;
            }
        }
        assert!(n >= 25, "only {n} commands found in AGENTS.md's table");

        // The code blocks: every line that starts with `synaptext`, without its comment.
        let mut in_block = false;
        let mut m = 0;
        for l in doc.lines() {
            if l.starts_with("```") {
                in_block = !in_block;
            } else if in_block && l.starts_with("synaptext ") {
                parses(l.split(" #").next().unwrap());
                m += 1;
            }
        }
        assert!(m >= 5, "only {m} commands found in AGENTS.md's code blocks");

        // The exit-code table.
        let codes: std::collections::BTreeMap<i32, &str> = doc
            .lines()
            .filter_map(|l| {
                let mut cells = l.strip_prefix("| ")?.split(" | ");
                Some((cells.next()?.parse().ok()?, cells.next()?))
            })
            .collect();
        assert_eq!(codes.keys().copied().collect::<Vec<_>>(), (0..=6).collect::<Vec<_>>(), "{codes:?}");
        assert_eq!(crate::output::OK, 0);
        assert_eq!(crate::output::ERROR, 1);
        let usage = <super::Cli as clap::Parser>::try_parse_from(["synaptext", "--no-such-flag"]).err().unwrap();
        assert_eq!(usage.exit_code(), 2);
        assert!(codes[&2].starts_with("Usage error"), "{}", codes[&2]);
        assert!(codes[&crate::output::CANNOT_RUN_HERE].starts_with("`measure`: this machine cannot run"));
        assert!(codes[&crate::output::NEEDS_CONFIRMATION].starts_with("`measure`: a download needs confirmation"));
        assert!(codes[&5].starts_with("`compare`") && codes[&6].starts_with("`compare`"), "{codes:?}");
        // The other commands that use 3, 5 and 6: `data add` / `data check` (a reader's module is missing) and `audit`
        // (flagged, incomplete).
        assert!(codes[&crate::output::CANNOT_RUN_HERE].contains("`data add` / `data check`"), "{codes:?}");
        assert!(codes[&crate::audit::EXIT_FLAGGED].contains("`audit`: flagged"), "{codes:?}");
        assert!(codes[&crate::audit::EXIT_INCOMPLETE].contains("`audit`: incomplete"), "{codes:?}");

        // The experiments run end to end on a fresh machine.
        let said = doc.split("only ").find_map(|s| s.split_once(" have been run end to end on a fresh machine"));
        let (ids, _) = said.expect("AGENTS.md names the experiments run end to end on a fresh machine");
        let ids: Vec<&str> = ids.split([',', ' ']).filter(|w| w.starts_with('E')).collect();
        let listed: Vec<&str> = crate::measure::recipes::RUN_END_TO_END.iter().map(|(e, _, _)| *e).collect();
        assert_eq!(ids, listed);
    }

    /// The other direction of the check above: every command the CLI shows in its help is named in AGENTS.md, in the
    /// Commands table or a code block, so the stable surface that docs/stability.md points to is the whole CLI.
    #[test]
    fn every_command_the_cli_offers_is_named_in_agents_md() {
        let doc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../AGENTS.md")).unwrap();
        let named = |n: &str| {
            doc.contains(&format!("`synaptext {n} "))
                || doc.contains(&format!("`synaptext {n}`"))
                || doc.lines().any(|l| l.starts_with(&format!("synaptext {n} ")) || l == format!("synaptext {n}"))
        };
        let cmd = super::Cli::command();
        let offered: Vec<&str> =
            cmd.get_subcommands().filter(|c| !c.is_hide_set()).map(|c| c.get_name()).filter(|n| *n != "help").collect();
        assert!(offered.len() >= 25, "{offered:?}");
        let missing: Vec<&&str> = offered.iter().filter(|n| !named(n)).collect();
        assert!(missing.is_empty(), "commands the CLI offers but AGENTS.md does not name: {missing:?}");
    }

    /// The `--json` help names the commands that have no JSON document: every command the CLI shows in its help, less
    /// those whose row in AGENTS.md's Commands table shows `--json`. A command missing from that list, or still on it
    /// after its row gained `--json`, fails here.
    #[test]
    fn the_json_help_names_every_command_without_a_json_row_in_agents_md() {
        let doc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../AGENTS.md")).unwrap();
        let cmd = super::Cli::command();
        let json = cmd.get_arguments().find(|a| a.get_id() == "json").unwrap();
        let help = json.get_help().unwrap().to_string();
        let (list, _) = help.split_once(" have none").expect("the --json help says which commands have no document");
        let tick = regex::Regex::new(r"`([a-z-]+)`").unwrap();
        let named: BTreeSet<&str> = tick.captures_iter(list).map(|c| c.get(1).unwrap().as_str()).collect();

        // Cells split at ` | `, which an escaped `\|` inside a cell never matches.
        let row = regex::Regex::new(r"`synaptext ([a-z-]+)(?: [^`]*)? --json`").unwrap();
        let with_json: BTreeSet<&str> = doc
            .lines()
            .filter(|l| l.starts_with("| `synaptext "))
            .flat_map(|l| row.captures_iter(l.trim_start_matches('|').split(" | ").next().unwrap()))
            .map(|c| c.get(1).unwrap().as_str())
            .collect();
        assert!(with_json.len() >= 20, "{with_json:?}");
        let without: BTreeSet<&str> = cmd
            .get_subcommands()
            .filter(|c| !c.is_hide_set())
            .map(|c| c.get_name())
            .filter(|n| *n != "help" && !with_json.contains(n))
            .collect();
        assert_eq!(named, without, "left: the commands the --json help names; right: those without a --json row");
    }

    /// The top-level help: audit, measure and dev first; the maintainers' commands under their own heading; every
    /// shown command exactly once, no hidden one; then the options and the examples.
    #[test]
    fn the_top_level_help_puts_the_main_uses_first_and_groups_the_maintainers_commands() {
        let help = super::cli_command().render_help().to_string();
        let heading = |h: &str| help.lines().position(|l| l.starts_with(h)).unwrap_or_else(|| panic!("{h}: {help}"));
        let (cmds, maint, opts, examples) =
            (heading("Commands:"), heading("Maintainer commands"), heading("Options:"), heading("Examples:"));
        assert!(cmds < maint && maint < opts && opts < examples, "{help}");
        let lines_of = |n: &str| -> Vec<usize> {
            let p = format!("  {n} ");
            help.lines().enumerate().filter(|(_, l)| l.starts_with(&p)).map(|(i, _)| i).collect()
        };
        let line = |n: &str| match lines_of(n).as_slice() {
            [i] => *i,
            other => panic!("`{n}` is listed {} times: {help}", other.len()),
        };
        assert!(cmds < line("audit") && line("audit") < line("measure") && line("measure") < line("dev"), "{help}");
        for n in super::Cli::command().get_subcommands().filter(|s| !s.is_hide_set()).map(|s| s.get_name()) {
            let i = line(n);
            if super::MAINTAINER.contains(&n) {
                assert!(maint < i && i < opts, "`{n}` is not under the maintainers' heading: {help}");
            } else {
                assert!(cmds < i && i < maint, "`{n}` is not under Commands: {help}");
                assert!(super::MAIN_FIRST.contains(&n) || line("dev") < i, "`{n}` comes before dev: {help}");
            }
        }
        assert!(lines_of("reproduce").is_empty() && lines_of("_supervise").is_empty(), "{help}");
        for ex in ["synaptext audit --example honest", "synaptext measure E1.1", "--from linear_eeg_example"] {
            assert!(help[help.find("Examples:").unwrap()..].contains(ex), "{ex}: {help}");
        }
        assert!(help.contains("--json") && help.contains("--repo") && !help.contains('{'), "{help}");
    }

    #[test]
    fn a_usage_error_names_the_subcommands_given() {
        let path = |a: &[&str]| super::command_path(&a.iter().map(std::ffi::OsString::from).collect::<Vec<_>>());
        assert_eq!(path(&["list", "--no-such-flag", "--json"]), "list");
        assert_eq!(path(&["--json", "dev", "check"]), "dev check");
        assert_eq!(path(&["--repo", "list", "--json", "tune", "run", "x.toml"]), "tune run");
        assert_eq!(path(&["--json", "no-such-command"]), "synaptext");
    }

    /// `reproduce` takes measure's arguments and becomes `measure` (the note on stderr and the exit code are
    /// checked end to end in tests/measure_cli.rs); it is not listed in the help.
    #[test]
    fn reproduce_is_a_hidden_old_name_of_measure() {
        let parse = |args: &[&str]| <super::Cli as clap::Parser>::try_parse_from(args).unwrap().cmd;
        let old = parse(&["bench", "reproduce", "E1.1", "--gpu", "3", "--yes"]);
        assert!(matches!(old, super::Cmd::Reproduce(_)));
        let super::Cmd::Measure(m) = super::renamed(old) else { panic!("not renamed to measure") };
        assert_eq!((m.experiment.as_str(), m.gpus.as_slice(), m.yes), ("E1.1", &[3][..], true));
        assert!(matches!(super::renamed(parse(&["bench", "measure", "E1.1"])), super::Cmd::Measure(_)));
        let help = super::Cli::command().render_help().to_string();
        assert!(help.contains("measure") && !help.contains("reproduce"), "{help}");
    }
}
