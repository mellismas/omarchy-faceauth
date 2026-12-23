//! The guided enrolment: five short rounds, one per look, so the stored
//! identity covers the poses a person uses at the machine rather than one
//! frontal view. Also the note on how the saved templates rest.

use super::args::opt;
use anyhow::{anyhow, bail, Result};
use faceauth_daemon::auth::{Outcome, POSES, POSE_HINTS};
use std::time::Duration;

/// What the saved path says about how the templates rest.
pub(super) fn at_rest_note(path: &str) -> String {
    if path.ends_with(".cred") {
        "Templates are sealed to this machine's TPM, root-only: a copy is useless anywhere else, and only root can open one here.".into()
    } else {
        "Note: templates are plaintext at rest (root 0600): the daemon could not seal them (its log says why).".into()
    }
}

/// The looks `--poses` names, or none for all five. One that does not exist
/// is refused: no round would read it.
fn poses_arg(rest: &[&str]) -> Result<Vec<String>> {
    let Some(list) = opt(rest, "--poses") else {
        return Ok(Vec::new());
    };
    let named: Vec<&str> = list.split(',').map(str::trim).collect();
    if let Some(unknown) = named.iter().find(|p| !POSES.contains(p)) {
        bail!(
            "unknown pose {:?}: --poses takes any of {}",
            unknown,
            POSES.join(", ")
        );
    }
    Ok(named.into_iter().map(String::from).collect())
}

/// The looks an enrolment will ask for, in words.
fn looks(only: &[String]) -> String {
    if only.is_empty() {
        "five looks".into()
    } else {
        format!("these looks: {}", only.join(", "))
    }
}

/// Whether the person wants another try at `pose`. With the input ended
/// there is nobody to ask, which is an error.
fn try_again(pose: &str) -> Result<bool> {
    use std::io::Write as _;
    print!("Press Enter to try {} again, or s to skip it: ", pose);
    std::io::stdout().flush()?;
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line)? == 0 {
        println!();
        bail!(
            "{} was not read, and the input has ended, so there is nobody to ask for another try",
            pose
        );
    }
    Ok(!line.trim().eq_ignore_ascii_case("s"))
}

/// Five short rounds, one per look, so the identity covers the range of
/// poses a person uses at the machine rather than one frontal view. Each
/// round keeps only frames in its pose; a round that reads nothing in its
/// pose is offered again.
pub(super) fn enroll_guided(
    socket: &std::path::Path,
    user: &str,
    label: &str,
    rest: &[&str],
) -> Result<()> {
    let only = poses_arg(rest)?;
    println!("Enrolling {} in {}. Each takes about five seconds; the camera reads only frames in the look it asked for.", user, looks(&only));
    let mut total = 0usize;
    for (pose, hint) in POSES.iter().zip(POSE_HINTS.iter()) {
        if !only.is_empty() && !only.iter().any(|o| o == pose) {
            continue;
        }
        loop {
            println!("\n{}: {}. Starting in 2 s.", pose.to_uppercase(), hint);
            std::thread::sleep(Duration::from_secs(2));
            println!("Hold it.");
            let round_label = format!("{}-{}", label, pose);
            let o =
                faceauth_daemon::server::enroll(socket, user, &round_label, 6.0, 4, Some(pose))?;
            match &o {
                Outcome::Enrolled {
                    added, total: t, ..
                } => {
                    println!("{} frames kept for {}.", added, pose);
                    total = *t;
                    break;
                }
                Outcome::Error { message } => {
                    println!("Not read: {}", message);
                    if !try_again(pose)? {
                        break;
                    }
                }
                other => {
                    println!("{}", serde_json::to_string(other)?);
                    return Err(anyhow!("enrolment stopped"));
                }
            }
        }
    }
    if total == 0 {
        bail!("no look was read, so nothing was saved");
    }
    println!("\nSaved: {} templates in all.", total);
    Ok(())
}
