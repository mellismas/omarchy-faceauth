//! `faceauth`: the command-line front end. For now the camera subcommands that
//! prove the capture crate on hardware; enrol, test, doctor follow.

use anyhow::{anyhow, bail, Context, Result};
use args::{command_line, finish, number_arg, only_args, opt, seconds_arg, user_arg};
use cam::{cam_graph, cam_probe};
use doctor::doctor;
use enroll::{at_rest_note, enroll_guided};
use models::models_fetch;
use presence::{
    away_flag, away_keys, away_summary, lock_time_edit, obscured_keys, presence_edit,
    write_config_atomically,
};
use std::path::PathBuf;
use std::time::{Duration, Instant};

mod args;
mod cam;
mod doctor;
mod doctor_host;
mod enroll;
mod models;
mod presence;

#[cfg(feature = "dev-tools")]
mod dev;

fn usage() -> ! {
    eprintln!(
        "usage:\n  faceauth cam probe\n  faceauth cam graph\n  faceauth auth [--user NAME] [--socket PATH] [--consent] [--note TEXT]   (asks a running faceauthd; --consent = window + nod; the window shows this command, note included)\n  faceauth probe [--user NAME] [--socket PATH]     (one short look: is a face there, and is it likely you? the reply carries likely and the lock screen's cadence, never a score)
  faceauth enroll [--user NAME] [--label TEXT] [--start distance]   (root; the walk-through window, the same one Setup > Security > Face opens; --guided is accepted)
  faceauth enroll [--user NAME] [--label TEXT] --terminal [--poses up,down]   (root; the five looks from the terminal, no window)
  faceauth enroll [--user NAME] [--label TEXT] --look [--seconds N] [--count N]   (root; one look for 3 to 40 samples, within 4 to 20 s, no walk-through)
  faceauth enrol-control continue|redo|cancel [--user NAME]   (from the enrolment window)\n  faceauth templates delete [--user NAME]\n  faceauth models fetch [--manifest FILE] [--dir DIR]   (development: the omarchy-faceauth-models package ships the files)\n  faceauth doctor [--user NAME] [--json]\n  faceauth consent-answer [--user NAME] [--dismiss|--ack|--rearm|--passwordless MIN]   (from the consent window; stdin: token line, then password line)\n  faceauth calibrate [--user NAME] --guided              (root; the gesture and everyday rounds in the walk-through window, stored with the templates)\n  faceauth presence on|off [--user NAME] [--away-seconds N]   (root; rewrites the config, restarts the service; on keeps the saved away times unless --away-seconds is given)\n  faceauth presence away-time [--default never|SECONDS] [--secure SECONDS]   (root; one or both; saves the away times, the walk-away lock stays as it is)\n  faceauth presence obscured-lock [--default never|MIN] [--secure MIN]   (root; one or both; saves the obscured face lock times, the walk-away lock stays as it is)\n  faceauth presence mode [default|secure] [--user NAME]   (as the watched user; reads or switches the watch's mode until the next restart; prints {{\"presence\":{{\"mode\":..,\"watching\":..}}}})\n  faceauth presence [--user NAME]                  (the watch's mode and, for the watched user, its state)
  --socket PATH goes with every command here that asks the service, except doctor; the presence commands that write the config take --config FILE{}",
        dev_usage()
    );
    std::process::exit(2)
}

/// The development tools' usage lines, in a build that has them.
#[cfg(feature = "dev-tools")]
fn dev_usage() -> &'static str {
    dev::USAGE
}

#[cfg(not(feature = "dev-tools"))]
fn dev_usage() -> &'static str {
    ""
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();
    let args = command_line()?;
    let argv: Vec<&str> = args.iter().map(String::as_str).collect();
    // The bring-up and tuning tools exist only in a development build:
    // the package ships none of them (H2).
    #[cfg(feature = "dev-tools")]
    if let Some(r) = dev::dispatch(&argv) {
        return r;
    }
    match argv.as_slice() {
        ["cam", "probe"] => cam_probe(),
        ["cam", "graph"] => cam_graph(),
        ["enroll", rest @ ..] => {
            // Production path: the daemon owns the camera and the store.
            let (socket, user) = enroll_args(rest)?;
            let label = opt(rest, "--label").unwrap_or("enrol");
            if rest.contains(&"--terminal") {
                return enroll_guided(&socket, &user, label, rest);
            }
            if !rest.contains(&"--look") {
                // The walk-through, and the default: the daemon opens the
                // window Setup > Security > Face uses, the person follows
                // it, and the outcome comes back here. `--guided` still
                // names it for scripts written when it was not the default.
                let start_at = opt(rest, "--start");
                println!(
                    "Enrolling {}: follow the window on your screen. This terminal waits for it.",
                    user
                );
                let o = faceauth_daemon::server::enrol_session(&socket, &user, label, start_at)?;
                if let faceauth_daemon::auth::Outcome::Error { message } = &o {
                    bail!("enrolment failed: {}", message);
                }
                return report_enrolled(&o);
            }
            let seconds = seconds_arg(rest, 12.0)?;
            let count: usize = number_arg(rest, "--count", 10, "a whole number")?;
            println!(
                "Enrolling {}: look at the camera and move your head a little, for up to {} s.",
                user,
                faceauth_daemon::server::look_seconds(seconds)
            );
            let o = faceauth_daemon::server::enroll(&socket, &user, label, seconds, count, None)?;
            report_enrolled(&o)
        }
        ["templates", "delete", rest @ ..] => {
            let (socket, user) = socket_and_user(rest, &[], &[])?;
            let o = faceauth_daemon::server::delete_templates(&socket, &user)?;
            finish(&o)
        }
        ["models", "fetch", rest @ ..] => {
            only_args(rest, &["--manifest", "--dir"], &[]).and_then(|()| models_fetch(rest))
        }
        ["doctor", rest @ ..] => doctor(rest),
        ["enrol-control", rest @ ..] => enrol_control(rest),
        ["probe", rest @ ..] => {
            let (socket, user) = socket_and_user(rest, &[], &[])?;
            let o = faceauth_daemon::server::probe(&socket, &user, Duration::from_secs(5))?;
            finish(&o)
        }
        ["presence", mode @ ("on" | "off"), rest @ ..] => {
            // Root: edit the [presence] keys in the config and restart the service.
            let (cfg_path, user, away) = watch_args(rest)?;
            // A config that does not parse is not replaced by one that only
            // holds [presence]: the administrator's other keys would go with
            // it. A missing file starts empty (F4).
            let text = read_config(cfg_path)?;
            let edited = presence_edit(&text, cfg_path, *mode == "on", &user, away)?;
            write_config_atomically(cfg_path, &edited)
                .with_context(|| format!("write {} (run as root)", cfg_path))?;
            let st = std::process::Command::new("/usr/bin/systemctl")
                .args(["restart", "faceauth.service"])
                .status()
                .context("run /usr/bin/systemctl")?;
            if !st.success() {
                bail!(
                    "presence watch {} written to {}, but the service did not restart ({}); see `systemctl status faceauth.service`",
                    mode,
                    cfg_path,
                    st
                );
            }
            if *mode == "on" {
                // Already validated by the edit; read again only to report
                // the saved away times, without repeating its warnings.
                let presence = toml::from_str::<faceauth_daemon::config::Config>(&edited)?.presence;
                println!(
                    "presence watch on for {} ({}); service restarted",
                    user,
                    away_summary(&presence)
                );
            } else {
                println!("presence watch off; service restarted");
            }
            Ok(())
        }
        ["calibrate", rest @ ..] if rest.contains(&"--guided") => {
            // Root: the gesture and everyday rounds in the walk-through window.
            let (socket, user) = socket_and_user(rest, &[], &["--guided"])?;
            println!("Tuning gestures for {}: follow the window on your screen. This terminal waits for it.", user);
            let o = faceauth_daemon::server::enrol_session(&socket, &user, "tune", Some("bridge"))?;
            match &o {
                faceauth_daemon::auth::Outcome::Enrolled { .. } => {
                    println!("Done. Your nods, shakes and everyday movements are recorded with your templates.");
                    Ok(())
                }
                faceauth_daemon::auth::Outcome::Error { message } => {
                    Err(anyhow!("tuning failed: {}", message))
                }
                other => Err(anyhow!("tuning failed: {}", serde_json::to_string(other)?)),
            }
        }
        ["consent-answer", rest @ ..] => {
            let (socket, user) = answer_args(rest)?;
            // The token came with the window's payload; without it the daemon
            // treats the answer as nobody's. It arrives on stdin, first line,
            // never on the command line (argv is readable and journaled).
            // The token and the password are wiped after the send with the
            // daemon's own helper; a plain drop leaves the bytes in freed
            // memory (J26).
            let mut token = String::new();
            std::io::stdin().read_line(&mut token)?;
            token.truncate(token.trim_end_matches(['\n', '\r']).len());
            let token_ref = if token.is_empty() {
                None
            } else {
                Some(token.as_str())
            };
            let token = token_ref;
            let o = if rest.contains(&"--ack") {
                faceauth_daemon::server::consent_ack(&socket, &user, token)?
            } else if let Some(m) = opt(rest, "--passwordless") {
                faceauth_daemon::server::consent_passwordless(
                    &socket,
                    &user,
                    m.parse().context("--passwordless takes minutes")?,
                    token,
                )?
            } else if rest.contains(&"--dismiss") {
                faceauth_daemon::server::consent_answer(&socket, &user, None, true, token)?
            } else if rest.contains(&"--rearm") {
                faceauth_daemon::server::consent_rearm(&socket, &user, token)?
            } else {
                let mut pw = String::new();
                std::io::stdin().read_line(&mut pw)?;
                pw.truncate(pw.trim_end_matches(['\n', '\r']).len());
                let r = faceauth_daemon::server::consent_answer(
                    &socket,
                    &user,
                    Some(&pw),
                    false,
                    token,
                );
                faceauth_daemon::consent::wipe_string(&mut pw);
                r?
            };
            let mut token = token.map(String::from).unwrap_or_default();
            faceauth_daemon::consent::wipe_string(&mut token);
            finish(&o)
        }
        ["presence", "obscured-lock", rest @ ..] => save_lock_times(
            rest,
            &lock_keys(rest, obscured_keys)?,
            "obscured face lock time",
        ),
        ["presence", "away-time", rest @ ..] => {
            save_lock_times(rest, &lock_keys(rest, away_keys)?, "away time")
        }
        ["presence", "mode", rest @ ..] => {
            // As the watched user, over the socket: no argument reads the
            // mode, "default" or "secure" switches it until the next restart.
            // One JSON line for the shell's toggle; a refusal is one line on
            // stderr and exit 1.
            let (mode, socket, user) = mode_args(rest)?;
            match faceauth_daemon::server::presence_mode(&socket, &user, mode) {
                Ok(faceauth_daemon::auth::Outcome::PresenceMode { mode, watching, .. }) => {
                    println!(
                        "{}",
                        serde_json::json!({ "presence": { "mode": mode, "watching": watching } })
                    );
                    Ok(())
                }
                Ok(faceauth_daemon::auth::Outcome::Error { message }) => {
                    eprintln!("presence mode: {}", message);
                    std::process::exit(1);
                }
                Ok(other) => {
                    eprintln!(
                        "presence mode: unexpected answer {}",
                        serde_json::to_string(&other)?
                    );
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("presence mode: {:#}", e);
                    std::process::exit(1);
                }
            }
        }
        ["presence", rest @ ..] => {
            // The watch's state, from the daemon: the mode, whether this
            // user is watched, and if so what the watch last decided.
            // Root and the watched user get the decision; anyone else
            // only the mode (H16).
            let (socket, user) = socket_and_user(rest, &[], &[])?;
            let o = faceauth_daemon::server::presence_mode(&socket, &user, "query")?;
            finish(&o)
        }
        ["auth", rest @ ..] => {
            // --note is for whoever reads the approval window, which shows
            // this command: nothing here reads it.
            let (socket, user) = socket_and_user(rest, &["--note"], &["--consent"])?;
            let t = Instant::now();
            let o = if rest.contains(&"--consent") {
                faceauth_daemon::server::ask_consent(&socket, &user)?
            } else {
                faceauth_daemon::server::ask(&socket, &user, Duration::from_secs(15))?
            };
            println!(
                "{} ({:.2} s round trip)",
                serde_json::to_string(&o)?,
                t.elapsed().as_secs_f64()
            );
            Ok(())
        }
        _ => usage(),
    }
}

/// `--socket` and `--user`, for a command that takes those, `options` and
/// `switches`.
fn socket_and_user(
    rest: &[&str],
    options: &[&str],
    switches: &[&str],
) -> Result<(PathBuf, String)> {
    only_args(rest, &[&["--socket", "--user"], options].concat(), switches)?;
    let socket = PathBuf::from(opt(rest, "--socket").unwrap_or(faceauth_daemon::config::SOCKET));
    Ok((socket, user_arg(rest)?))
}

/// `enroll` has three forms; an option of another form would be dropped, so
/// it is refused, and so is a `--start` that names no step.
fn enroll_args(rest: &[&str]) -> Result<(PathBuf, String)> {
    let options = ["--label", "--poses", "--start", "--seconds", "--count"];
    let found = socket_and_user(rest, &options, &["--guided", "--terminal", "--look"])?;
    let own: &[&str] = if rest.contains(&"--terminal") {
        &["--poses"]
    } else if rest.contains(&"--look") {
        &["--look", "--seconds", "--count"]
    } else {
        &["--guided", "--start"]
    };
    let all = [
        "--guided",
        "--look",
        "--poses",
        "--start",
        "--seconds",
        "--count",
    ];
    if let Some(other) = all.iter().find(|o| rest.contains(o) && !own.contains(o)) {
        bail!("{} does not go with this form of enroll", other);
    }
    faceauth_daemon::enrol::Step::from_start(opt(rest, "--start"))
        .map(|_| found)
        .map_err(|e| anyhow!(e))
}

/// From the enrolment window: its word, then `--socket` and `--user`.
fn enrol_control(args: &[&str]) -> Result<()> {
    let [word @ ("continue" | "redo" | "cancel"), rest @ ..] = args else {
        bail!("enrol-control takes continue, redo or cancel first");
    };
    let (socket, user) = socket_and_user(rest, &[], &[])?;
    finish(&faceauth_daemon::server::enrol_control(
        &socket, &user, word,
    )?)
}

/// `consent-answer` gives one answer; a second one would be dropped, so it is
/// refused.
fn answer_args(rest: &[&str]) -> Result<(PathBuf, String)> {
    let switches = ["--dismiss", "--ack", "--rearm"];
    let found = socket_and_user(rest, &["--passwordless"], &switches)?;
    let answers: Vec<&str> = ["--ack", "--dismiss", "--rearm", "--passwordless"]
        .into_iter()
        .filter(|a| rest.contains(a))
        .collect();
    if answers.len() > 1 {
        bail!("give one answer, not {}", answers.join(" and "));
    }
    Ok(found)
}

/// Print what an enrolment saved; any other answer is the error, whole.
fn report_enrolled(o: &faceauth_daemon::auth::Outcome) -> Result<()> {
    match o {
        faceauth_daemon::auth::Outcome::Enrolled {
            added,
            total,
            consistency_min,
            consistency_mean,
            path,
        } => {
            println!("Saved {} templates ({} new) to {}", total, added, path);
            println!(
                "Template self-consistency (pairwise cosine): min {:.3} mean {:.3}",
                consistency_min, consistency_mean
            );
            println!("{}", at_rest_note(path));
            Ok(())
        }
        other => bail!("enrolment failed: {}", serde_json::to_string(other)?),
    }
}

/// The config's text to edit; a missing file starts empty (F4).
fn read_config(path: &str) -> Result<String> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e).with_context(|| format!("read {}", path)),
    }
}

/// The mode `presence mode` is given, or "query" for none, with `--socket`
/// and `--user`.
fn mode_args<'a>(rest: &'a [&str]) -> Result<(&'a str, PathBuf, String)> {
    let (mode, rest) = match rest {
        [mode, rest @ ..] if !mode.starts_with('-') => (*mode, rest),
        _ => ("query", rest),
    };
    let (socket, user) = socket_and_user(rest, &[], &[])?;
    if !matches!(mode, "query" | "default" | "secure") {
        bail!("presence mode: \"default\" or \"secure\" (or nothing, to read it)");
    }
    Ok((mode, socket, user))
}

/// The config file, the user and the away time for `presence on` and `off`.
/// Without --away-seconds the saved away times stay, "never" included.
fn watch_args<'a>(rest: &'a [&str]) -> Result<(&'a str, String, Option<f32>)> {
    only_args(rest, &["--config", "--user", "--away-seconds"], &[])?;
    let cfg_path = opt(rest, "--config").unwrap_or("/etc/faceauth/config.toml");
    let away = away_flag(opt(rest, "--away-seconds"))?;
    Ok((cfg_path, user_arg(rest)?, away))
}

type LockKeys = Vec<(&'static str, String)>;

/// The config keys `presence obscured-lock` or `presence away-time` sets, as
/// `keys` makes them from `--default` and `--secure`.
fn lock_keys(
    rest: &[&str],
    keys: fn(Option<&str>, Option<&str>) -> Result<LockKeys>,
) -> Result<LockKeys> {
    only_args(rest, &["--config", "--default", "--secure"], &[])?;
    keys(opt(rest, "--default"), opt(rest, "--secure"))
}

/// Root: save the lock times in `keys` without touching whether the
/// walk-away lock is on; `name` is what the messages call them. The running
/// daemon reads its config at start, so it restarts only when the watch is
/// on.
fn save_lock_times(rest: &[&str], keys: &[(&str, String)], name: &str) -> Result<()> {
    let cfg_path = opt(rest, "--config").unwrap_or("/etc/faceauth/config.toml");
    let text = read_config(cfg_path)?;
    let edited = lock_time_edit(&text, cfg_path, keys)?;
    write_config_atomically(cfg_path, &edited)
        .with_context(|| format!("write {} (run as root)", cfg_path))?;
    let on = faceauth_daemon::config::Config::from_text(&edited, cfg_path)
        .map(|c| c.presence.enabled)
        .unwrap_or(false);
    if on {
        let st = std::process::Command::new("/usr/bin/systemctl")
            .args(["restart", "faceauth.service"])
            .status()
            .context("run /usr/bin/systemctl")?;
        if !st.success() {
            bail!(
                "{} written to {}, but the service did not restart ({}); see `systemctl status faceauth.service`",
                name,
                cfg_path,
                st
            );
        }
        println!("{} saved; service restarted", name);
    } else {
        println!("{} saved; the walk-away lock stays off", name);
    }
    Ok(())
}
