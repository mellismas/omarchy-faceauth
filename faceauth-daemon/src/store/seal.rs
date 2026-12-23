//! Sealing a template file to this machine's TPM through `systemd-creds`,
//! scoped to root. A failed unseal is classified, so enrolment sets a blob
//! aside only when the failure says the blob itself is unreadable.

#[cfg(test)]
use super::files::Store;
#[cfg(test)]
use super::templates::UserTemplates;
#[cfg(test)]
use super::test_support::{temp, tmpl, CAM};
use anyhow::{Context, Result};
use std::io::Write;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub(super) const SYSTEMD_CREDS: &str = "/usr/bin/systemd-creds";
const TIMEOUT: &str = "/usr/bin/timeout";

/// How templates rest on disk.
#[derive(Clone, Debug, PartialEq)]
pub enum Sealing {
    /// Sealed to this machine's TPM 2.0 through `systemd-creds`.
    Tpm,
    /// Plaintext, root 0600, for the stated reason.
    Plain(String),
}

impl Sealing {
    /// Can this machine seal? A TPM device, `systemd-creds`, and one sealed
    /// round trip of a probe string through both.
    pub fn detect() -> Sealing {
        if !Path::new("/dev/tpmrm0").exists() {
            return Sealing::Plain("no TPM device (/dev/tpmrm0)".into());
        }
        if !Path::new(SYSTEMD_CREDS).exists() {
            return Sealing::Plain(format!("{} not installed", SYSTEMD_CREDS));
        }
        if !Path::new(TIMEOUT).exists() {
            return Sealing::Plain(format!("{} not installed", TIMEOUT));
        }
        match seal(Path::new(SYSTEMD_CREDS), "faceauth-probe", b"probe")
            .and_then(|blob| unseal(Path::new(SYSTEMD_CREDS), "faceauth-probe", &blob))
        {
            Ok(back) if back == b"probe" => Sealing::Tpm,
            Ok(_) => Sealing::Plain("TPM probe round trip returned different bytes".into()),
            Err(e) => Sealing::Plain(format!("TPM probe failed: {:#}", e)),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Sealing::Tpm => "sealed to the TPM, root-only (systemd-creds host+tpm2, uid 0, name-bound, no PCR policy)".into(),
            Sealing::Plain(why) => format!("plaintext at rest (root 0600): {}", why),
        }
    }
}

fn creds(bin: &Path, args: &[&str], stdin_bytes: &[u8]) -> Result<Vec<u8>> {
    // `-k 5`: a TPM call that ignores SIGTERM is killed five seconds later,
    // so the daemon never hangs on the credential service.
    let mut child = Command::new(TIMEOUT)
        .args(["-k", "5", "30"])
        .arg(bin)
        .args(args)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn {} {}", TIMEOUT, SYSTEMD_CREDS))?;
    // A write error (the child closed its end) is reported after the child is
    // reaped, never instead of it: no zombies against the unit's TasksMax.
    let write = child
        .stdin
        .take()
        .map(|mut si| si.write_all(stdin_bytes))
        .unwrap_or(Ok(()));
    let out = child.wait_with_output()?;
    if let Err(e) = write {
        if !out.status.success() {
            return Err(creds_failure(args, &out));
        }
        return Err(e).context("write to systemd-creds");
    }
    if !out.status.success() {
        return Err(creds_failure(args, &out));
    }
    Ok(out.stdout)
}

/// The error for a credential tool that ran and failed, carrying whether
/// the failure is the tool's verdict on the blob or a passing condition.
fn creds_failure(args: &[&str], out: &std::process::Output) -> anyhow::Error {
    let stderr = String::from_utf8_lossy(&out.stderr);
    let kind = classify_creds_failure(out.status.code(), &stderr);
    anyhow::anyhow!(
        "systemd-creds {}: {} {}",
        args.first().copied().unwrap_or(""),
        out.status,
        stderr.trim()
    )
    .context(kind)
}

/// Whether a failed seal or unseal says anything about the blob or is a
/// passing condition. Enrolment sets a blob aside and starts fresh only on a
/// definitive failure; a passing condition (the TPM busy or unreachable, the
/// tool timed out or could not start, the sandbox refusing the device) must
/// not discard a good set of templates and the calibration in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsealFailure {
    /// The tool ran and refused. On an unseal the blob is corrupt, sealed
    /// under another key, or bound to another name.
    Definitive,
    /// The tool did not get as far as a verdict.
    Transient,
}

impl std::fmt::Display for UnsealFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            UnsealFailure::Definitive => "the credential tool refused",
            UnsealFailure::Transient => "the credential service could not be reached",
        })
    }
}

/// `timeout` exits 124 when it killed the tool and 137 when SIGKILL did;
/// 125 to 127 are its own failures to run the command.
pub fn classify_creds_failure(code: Option<i32>, stderr: &str) -> UnsealFailure {
    match code {
        None | Some(124..=127) | Some(137) => return UnsealFailure::Transient,
        _ => {}
    }
    let s = stderr.to_ascii_lowercase();
    const PASSING: [&str; 17] = [
        "timed out",
        "timer expired",
        "connect",
        "temporarily unavailable",
        "no such file",
        "no such device",
        "not available",
        "resource busy",
        "operation not permitted",
        "input/output error",
        "out of memory",
        "permission denied",
        "not supported",
        // A TPM locked after too many failed tries. It passes by itself.
        "no locks available",
        "lockout mode",
        "lock-out mode",
        // The TPM's own. Alone, a broken pipe is a file that was cut short.
        "using tpm2: broken pipe",
    ];
    if PASSING.iter().any(|m| s.contains(m)) {
        UnsealFailure::Transient
    } else {
        UnsealFailure::Definitive
    }
}

/// Does this load error say the blob itself is unreadable? The credential
/// tool's own verdict and a parse failure of decrypted bytes are; an I/O or
/// service failure is not.
pub fn is_definitive(e: &anyhow::Error) -> bool {
    if let Some(k) = e.downcast_ref::<UnsealFailure>() {
        return *k == UnsealFailure::Definitive;
    }
    if e.downcast_ref::<std::io::Error>().is_some() {
        return false;
    }
    true
}

/// Seal `plain` to the TPM under credential name `name`, scoped to root; the blob is text.
pub(super) fn seal(bin: &Path, name: &str, plain: &[u8]) -> Result<Vec<u8>> {
    creds(
        bin,
        &[
            "encrypt",
            "--with-key=host+tpm2",
            "--tpm2-pcrs=",
            "--uid=0",
            &format!("--name={}", name),
            "-",
            "-",
        ],
        plain,
    )
}

/// Unseal a blob sealed by `seal`: root-scoped and name-bound, nothing else
/// is accepted.
pub(super) fn unseal(bin: &Path, name: &str, blob: &[u8]) -> Result<Vec<u8>> {
    creds(
        bin,
        &["decrypt", "--uid=0", &format!("--name={}", name), "-", "-"],
        blob,
    )
}

pub(super) fn cred_name(user: &str) -> String {
    format!("faceauth-{}", user)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// A store that cannot seal, now or on a second probe, over a sealed
    /// file for alice: its directory, the store and the file.
    fn plain_store_with_a_sealed_set(name: &str) -> (PathBuf, Store, PathBuf) {
        let dir = temp(name);
        let _ = std::fs::remove_dir_all(&dir);
        // The re-probe must stay plain here: on a machine where PID 1 unseals
        // for any user, Sealing::detect() succeeds even in a user's test run.
        let store = Store::open_with_probe(
            &dir,
            Sealing::Plain("TPM probe failed: timeout".into()),
            || Sealing::Plain("still failing".into()),
        )
        .unwrap()
        .without_creds();
        let sealed = store.sealed_path_for("alice").unwrap();
        std::fs::write(&sealed, b"blob").unwrap();
        (dir, store, sealed)
    }

    /// A store that cannot seal must not turn a sealed file into plaintext.
    #[test]
    fn a_plain_store_never_downgrades_a_sealed_file() {
        let (dir, store, sealed) = plain_store_with_a_sealed_set("sticky");
        let mut u = UserTemplates::new("alice", 1000, "glintr100");
        u.templates.push(tmpl(vec![1.0, 0.0], 1, CAM));
        let e = store.save(&u).unwrap_err().to_string();
        assert!(e.contains("refusing to write them in plaintext"), "{}", e);
        assert!(sealed.exists(), "the sealed file must survive");
        assert!(!store.path_for("alice").unwrap().exists());
        // Loading it fails (it is not a blob), and an enrolment does not
        // start over from it either: on a store that cannot seal, that would
        // be the same downgrade by another route (F2).
        assert!(store.load("alice").is_err());
        let e = store.open_for_enrolment("alice").unwrap_err().to_string();
        assert!(e.contains("enrolment refused"), "{}", e);
        assert!(
            sealed.exists(),
            "the sealed file must survive the recovery path too"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A failed unseal sets a blob aside only when the tool refused the
    /// blob itself; a service that could not be reached leaves it be, and a
    /// store that cannot seal never sets a sealed blob aside at all (F2).
    #[test]
    fn only_a_definitive_unseal_failure_sets_a_blob_aside() {
        assert_eq!(
            classify_creds_failure(Some(1), "Failed to decrypt credential: Bad message"),
            UnsealFailure::Definitive
        );
        assert_eq!(
            classify_creds_failure(
                Some(1),
                "Failed to read encrypted credential data: Broken pipe"
            ),
            UnsealFailure::Definitive,
            "the file was cut short"
        );
        assert_eq!(
            classify_creds_failure(
                Some(1),
                "Embedded credential name 'faceauth-bob' does not match filename"
            ),
            UnsealFailure::Definitive
        );
        assert_eq!(
            classify_creds_failure(Some(124), ""),
            UnsealFailure::Transient,
            "timeout killed it"
        );
        assert_eq!(
            classify_creds_failure(None, ""),
            UnsealFailure::Transient,
            "a signal"
        );
        assert_eq!(
            classify_creds_failure(Some(1), "Failed to connect to TPM: Connection refused"),
            UnsealFailure::Transient
        );
        assert_eq!(
            classify_creds_failure(
                Some(1),
                "Failed to open /dev/tpmrm0: Operation not permitted"
            ),
            UnsealFailure::Transient
        );
        for passing in [
            "Failed to unseal secret using TPM2: Timer expired",
            "Failed to unseal secret using TPM2: No locks available",
            "Failed to unseal secret using TPM2: Broken pipe",
            "The TPM is in dictionary lockout mode, cannot operate.",
            "TPM is in dictionary attack lock-out mode.",
        ] {
            let kind = classify_creds_failure(Some(1), passing);
            assert_eq!(kind, UnsealFailure::Transient, "{}", passing);
        }
        let transient = anyhow::anyhow!("systemd-creds decrypt: exit status: 1 busy")
            .context(UnsealFailure::Transient)
            .context("unseal /x/alice.cred");
        let definitive = anyhow::anyhow!("systemd-creds decrypt: exit status: 1 bad")
            .context(UnsealFailure::Definitive)
            .context("unseal /x/alice.cred");
        assert!(!is_definitive(&transient) && is_definitive(&definitive));
        assert!(
            !is_definitive(&anyhow::Error::from(std::io::Error::other("read"))),
            "an I/O failure says nothing about the blob"
        );

        // A store that cannot seal refuses to replace a sealed set, so the
        // recovery cannot downgrade it (the round-3 PoC, inverted).
        let (dir, plain, sealed) = plain_store_with_a_sealed_set("noaside");
        let e = plain.check_can_replace("alice").unwrap_err().to_string();
        assert!(e.contains("enrolment refused"), "{}", e);
        assert!(sealed.exists());
        assert!(
            plain.check_can_replace("bob").is_ok(),
            "a user without sealed templates may enrol plain"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A credential tool that answers with this script's exit code and
    /// stderr, for driving `open_for_enrolment` through a real unseal.
    fn fake_creds(dir: &Path, name: &str, code: i32, stderr: &str) -> PathBuf {
        script(dir, name, &format!("echo '{}' >&2\nexit {}", stderr, code))
    }

    /// Written by a process of its own. A file this process has open for
    /// writing can be inherited by a child another test starts just then, and
    /// a script open for writing does not run ("Text file busy").
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        let wrote = Command::new("/bin/sh")
            .args([
                "-c",
                r#"printf '#!/bin/sh\n%s\n' "$2" >"$1" && chmod 755 "$1""#,
                "sh",
            ])
            .args([p.as_os_str(), body.as_ref()])
            .status();
        assert!(wrote.unwrap().success());
        p
    }

    /// A store that seals, with alice's set still in the clear.
    fn alice_in_the_clear(name: &str) -> (PathBuf, Store, PathBuf) {
        let dir = temp(name);
        let _ = std::fs::remove_dir_all(&dir);
        let mut set = UserTemplates::new("alice", 1000, "glintr100");
        set.templates.push(tmpl(vec![1.0, 0.0], 1, CAM));
        let plain = Store::open_with(&dir, Sealing::Plain("test".into()))
            .unwrap()
            .save(&set)
            .unwrap();
        (
            dir.clone(),
            Store::open_with(&dir, Sealing::Tpm).unwrap(),
            plain,
        )
    }

    /// The plaintext set goes only after the sealed one has been opened and
    /// compared with it. Until then every load still answers, and the next
    /// daemon tries again. A sealed set is only replaced by one that opens, too.
    #[test]
    fn a_plaintext_set_stays_until_its_sealed_copy_opens() {
        let (dir, mut store, plain) = alice_in_the_clear("reseal-bad");
        for (open, sealed) in [
            ("echo 'No locks available' >&2; exit 1", false),
            ("echo something else", false),
            ("cat \"$0.blob\"", true),
        ] {
            let body = format!(
                "[ \"$1\" = encrypt ] && exec tee \"$0.blob\"\ncat >/dev/null\n{}",
                open
            );
            store = Store::open_with(&dir, Sealing::Tpm).unwrap();
            store.creds_bin = script(&dir, "creds.sh", &body);
            assert_eq!(store.load("alice").unwrap().unwrap().templates.len(), 1);
            assert_eq!(store.is_sealed("alice"), sealed, "{}", open);
            assert_ne!(plain.exists(), sealed, "the only good copy: {}", open);
        }
        let set = store.load("alice").unwrap().unwrap();
        let sealed = store.sealed_path_for("alice").unwrap();
        let good = std::fs::read(&sealed).unwrap();
        let garbled = "[ \"$1\" = encrypt ] && exec tr a-z b-za\ncat >/dev/null\nexit 1";
        store.creds_bin = script(&dir, "creds-garbled.sh", garbled);
        assert!(store.save(&set).is_err());
        assert_eq!(std::fs::read(&sealed).unwrap(), good, "the good set went");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A TPM that answers the probe can still fail, or hang, on a set. That
    /// holds up one load, which may be a login, not every one after it. An
    /// enrolment's save is not held back.
    #[test]
    fn a_set_the_tpm_cannot_seal_is_not_tried_at_every_load() {
        let (dir, mut store, plain) = alice_in_the_clear("reseal-fails");
        store.creds_bin = script(&dir, "creds.sh", "echo x >>\"$0.tries\"\nexit 1");
        let tries = || std::fs::read_to_string(dir.join("creds.sh.tries")).unwrap();
        for _ in 0..5 {
            assert_eq!(store.load("alice").unwrap().unwrap().templates.len(), 1);
        }
        assert_eq!(tries().lines().count(), 1, "tried again at once");
        assert!(plain.exists());

        let mut set = store.load("alice").unwrap().unwrap();
        assert!(store.save(&set).is_err());
        assert_eq!(tries().lines().count(), 2, "a save always tries");
        store.creds_bin = script(&dir, "creds-echo.sh", "cat");
        store.save(&set).unwrap();
        assert!(store.is_sealed("alice") && !plain.exists());

        // Whatever was wrong with alice's set, bob's does not wait for it.
        set.user = "bob".into();
        let bob = store.path_for("bob").unwrap();
        std::fs::write(&bob, serde_json::to_string(&set).unwrap()).unwrap();
        assert!(store.load("bob").unwrap().is_some());
        assert!(store.is_sealed("bob") && !bob.exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A crash between putting the sealed set in place and removing the one in
    /// the clear leaves both. The next daemon finishes the job, but only once
    /// the sealed set has opened.
    #[test]
    fn a_copy_left_in_the_clear_beside_a_sealed_set_is_removed() {
        let (dir, mut store, plain) = alice_in_the_clear("leftover");
        std::fs::copy(&plain, store.sealed_path_for("alice").unwrap()).unwrap();
        store.creds_bin = fake_creds(&dir, "creds-refuses.sh", 1, "No locks available");
        assert!(store.load("alice").is_err());
        assert!(plain.exists(), "the sealed set did not open");
        store.creds_bin = script(&dir, "creds-echo.sh", "cat");
        assert!(store.load("alice").unwrap().is_some());
        assert!(!plain.exists(), "a copy in the clear stays for good");

        // Beside a sealed set that never opens, the one in the clear is good.
        let sealed = store.sealed_path_for("alice").unwrap();
        std::fs::rename(&sealed, &plain).unwrap();
        std::fs::write(&sealed, "damaged").unwrap();
        let mut store = Store::open_with_probe(&dir, Sealing::Tpm, || Sealing::Tpm).unwrap();
        let picky = "s=$(cat)\n[ \"$s\" = damaged ] && exit 1\nprintf %s \"$s\"";
        store.creds_bin = script(&dir, "creds-picky.sh", picky);
        let opened = store.open_for_enrolment("alice").unwrap();
        assert_eq!(
            opened.map(|t| t.templates.len()),
            Some(1),
            "starts from nothing"
        );
        assert_eq!(std::fs::read(&sealed).unwrap(), b"damaged", "not yet saved");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A store that seals, holding a sealed blob for alice, and what it hears
    /// when it asks the TPM again.
    fn alice_sealed(name: &str, probe: fn() -> Sealing) -> (PathBuf, Store, PathBuf) {
        let dir = temp(name);
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::open_with_probe(&dir, Sealing::Tpm, probe).unwrap();
        let sealed = store.sealed_path_for("alice").unwrap();
        std::fs::write(&sealed, b"a good sealed blob").unwrap();
        (dir, store, sealed)
    }

    /// The walk-through and the terminal enrolment open the set the same
    /// way: a TPM that timed out keeps the sealed blob and fails the
    /// enrolment; only the tool's verdict on the blob sets it aside (F2,
    /// round-4 C8).
    #[test]
    fn enrolment_keeps_a_sealed_set_the_tpm_could_not_open_in_time() {
        let (dir, mut store, sealed) = alice_sealed("openenrol", || Sealing::Tpm);

        store.creds_bin = fake_creds(&dir, "creds-timeout.sh", 124, "");
        let e = store.open_for_enrolment("alice").unwrap_err();
        assert!(!is_definitive(&e), "{:#}", e);
        assert!(e.to_string().ends_with("; try again later"), "{}", e);
        assert!(sealed.exists(), "a timeout keeps the blob");

        store.creds_bin = fake_creds(
            &dir,
            "creds-busy.sh",
            1,
            "Failed to connect to TPM: Connection refused",
        );
        assert!(store.open_for_enrolment("alice").is_err());
        assert!(sealed.exists(), "an unreachable TPM keeps the blob");

        let locked = "Failed to unseal secret using TPM2: No locks available";
        store.creds_bin = fake_creds(&dir, "creds-locked.sh", 1, locked);
        for e in [
            store.load("alice").unwrap_err(),
            store.open_for_enrolment("alice").unwrap_err(),
        ] {
            assert!(e.to_string().ends_with("; try again later"), "{}", e);
        }
        assert!(sealed.exists(), "a locked TPM keeps the blob");

        store.creds_bin = fake_creds(
            &dir,
            "creds-cut-short.sh",
            1,
            "Failed to read encrypted credential data: Broken pipe",
        );
        let e = store.load("alice").unwrap_err().to_string();
        assert!(
            e.ends_with("; try again, and re-enrol if it still fails"),
            "{}",
            e
        );
        assert!(
            store.open_for_enrolment("alice").unwrap().is_none(),
            "the tool's verdict starts a fresh set"
        );
        assert!(sealed.exists(), "and keeps the old one until it is saved");

        // A store that cannot seal refuses before it touches the blob.
        let (dir2, plain, sealed2) = plain_store_with_a_sealed_set("openenrol-plain");
        let e = plain.open_for_enrolment("alice").unwrap_err().to_string();
        assert!(e.contains("enrolment refused"), "{}", e);
        assert!(sealed2.exists());
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(dir2);
    }

    /// A daemon that started while the TPM was failing is not stuck with that
    /// answer: enrolment asks again, so a sealed set can be added to and a new
    /// one is sealed, without a restart.
    #[test]
    fn enrolment_seals_again_once_the_tpm_works() {
        let (dir, _, plain) = alice_in_the_clear("openenrol-recovered");
        let recovered = || {
            let failed = Sealing::Plain("TPM probe failed: No locks available".into());
            let mut store = Store::open_with_probe(&dir, failed, || Sealing::Tpm).unwrap();
            store.creds_bin = script(&dir, "creds-echo.sh", "cat");
            store
        };
        let store = recovered();
        std::fs::rename(&plain, store.sealed_path_for("alice").unwrap()).unwrap();
        let mut set = store.open_for_enrolment("alice").unwrap().unwrap();
        assert_eq!(set.templates.len(), 1);

        let store = recovered();
        assert!(store.open_for_enrolment("bob").unwrap().is_none());
        set.user = "bob".into();
        let saved = store.save(&set).unwrap();
        assert_eq!(saved, store.sealed_path_for("bob").unwrap());
        assert!(!store.path_for("bob").unwrap().exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A TPM that does not answer holds up an enrolment for a few seconds,
    /// not until the client has given up on it. The load that follows does not
    /// ask a second time.
    #[test]
    fn enrolment_does_not_wait_for_a_tpm_that_hangs() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use std::time::{Duration, Instant};
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        let (dir, _, _) = alice_in_the_clear("openenrol-hangs");
        let store = Store::open_with_probe(&dir, Sealing::Plain("hangs".into()), || {
            ASKED.fetch_add(1, SeqCst);
            std::thread::sleep(Duration::from_secs(20));
            Sealing::Tpm
        })
        .unwrap();
        let started = Instant::now();
        assert!(store.open_for_enrolment("alice").unwrap().is_some());
        assert!(started.elapsed() < Duration::from_secs(12), "waited it out");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(ASKED.load(SeqCst), 1, "asked again meanwhile");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A set saved in the clear while the TPM was failing is sealed once the
    /// TPM works, without an enrolment or a restart. The load that asks does
    /// not wait for the answer, and a TPM that keeps failing is asked once,
    /// however many loads there are.
    #[test]
    fn a_plaintext_set_is_sealed_once_the_tpm_works() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        let (dir, _, plain) = alice_in_the_clear("reseal");
        for (probe, works) in [
            (
                (|| {
                    ASKED.fetch_add(1, SeqCst);
                    Sealing::Plain("still failing".into())
                }) as fn() -> Sealing,
                false,
            ),
            (|| Sealing::Tpm, true),
        ] {
            let failing = Sealing::Plain("failing".into());
            let mut store = Store::open_with_probe(&dir, failing, probe).unwrap();
            store.creds_bin = script(&dir, "creds-echo.sh", "cat");
            let end = std::time::Instant::now()
                + std::time::Duration::from_secs(if works { 10 } else { 1 });
            while plain.exists() && std::time::Instant::now() < end {
                assert_eq!(store.load("alice").unwrap().unwrap().templates.len(), 1);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(store.is_sealed("alice"), works, "sealed");
            assert_eq!(plain.exists(), !works, "in the clear");
            assert_eq!(ASKED.load(SeqCst), 1, "one question, however many loads");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The tool's words alone are not enough: when the TPM fails on a test
    /// value too, the fault is the TPM's and the sealed set stays. The way out
    /// is to wait, whatever was wrong with the set.
    #[test]
    fn enrolment_keeps_a_sealed_set_while_the_tpm_fails_on_a_test_value_too() {
        let (dir, mut store, sealed) = alice_sealed("openenrol-lockout", || {
            Sealing::Plain("TPM probe failed: No locks available".into())
        });
        let mut later = UserTemplates::new("alice", 1000, "glintr100");
        later.version = 2;
        std::fs::write(&sealed, serde_json::to_vec(&later).unwrap()).unwrap();
        let said = "Failed to unseal secret using TPM2: State not recoverable";
        for creds in [
            fake_creds(&dir, "creds-lockout.sh", 1, said),
            script(&dir, "creds-echo.sh", "cat"),
        ] {
            store.creds_bin = creds;
            let opened = store.open_for_enrolment("alice");
            assert!(sealed.exists(), "a locked-out TPM keeps the blob");
            let e = format!("{:#}", opened.unwrap_err());
            assert!(e.contains("templates for alice are kept"), "{}", e);
            assert!(e.contains("No locks available"), "{}", e);
            assert!(e.ends_with("; try again later"), "{}", e);
        }

        let _ = std::fs::remove_dir_all(dir);
    }

    /// The error for a set in the clear that does not parse says to enrol
    /// again, so enrolling has to work: it starts from nothing, and the file
    /// goes only when the new set is saved. A file that could not be read is
    /// no verdict on what it holds.
    #[test]
    fn enrolment_replaces_a_set_in_the_clear_that_does_not_parse() {
        let dir = temp("openenrol-damaged");
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::open_with(&dir, Sealing::Plain("test".into())).unwrap();
        let plain = store.path_for("alice").unwrap();
        let mut set = UserTemplates::new("alice", 1000, "glintr100");
        set.templates.push(tmpl(vec![1.0, 0.0], 1, CAM));
        // One byte wrong in the model's name: not another model's set.
        let mut bad_byte = serde_json::to_vec(&set).unwrap();
        let at = bad_byte.windows(9).position(|w| w == b"glintr100");
        bad_byte[at.unwrap()] = 0xff;
        // The same in a field this build ignores.
        let mut ignored = serde_json::to_vec(&set).unwrap();
        ignored.splice(1..1, *b"\"old\":\"\xff\",");
        for damaged in [
            &b"{"[..],
            br#"{"version":1,"user":"alice"}"#,
            &bad_byte,
            &ignored,
        ] {
            std::fs::write(&plain, damaged).unwrap();
            assert!(store.load("alice").is_err());
            assert!(store.open_for_enrolment("alice").unwrap().is_none());
            assert_eq!(std::fs::read(&plain).unwrap(), damaged, "nothing saved yet");
        }
        store.save(&set).unwrap();
        assert!(store.open_for_enrolment("alice").unwrap().is_some());

        // A good set that is not this account's, or not this format, stays.
        std::fs::copy(&plain, store.path_for("bob").unwrap()).unwrap();
        let refused = |user| store.open_for_enrolment(user).unwrap_err().to_string();
        let e = refused("bob");
        assert!(e.ends_with("move the file away before enrolling"), "{}", e);
        set.version += 1;
        std::fs::write(&plain, serde_json::to_vec(&set).unwrap()).unwrap();
        let e = refused("alice");
        assert!(e.contains("format 2") && e.ends_with("move the file away before enrolling"));

        // The same when the sealed set beside it does not open either.
        let mut store = Store::open_with_probe(&dir, Sealing::Tpm, || Sealing::Tpm).unwrap();
        store.creds_bin = fake_creds(&dir, "creds-bad.sh", 1, "Bad message");
        std::fs::write(&plain, "{").unwrap();
        std::fs::write(store.sealed_path_for("alice").unwrap(), "damaged").unwrap();
        assert!(store.open_for_enrolment("alice").unwrap().is_none());

        std::fs::remove_file(&plain).unwrap();
        std::fs::create_dir(&plain).unwrap();
        assert!(store.open_for_enrolment("alice").is_err(), "not read");
        assert!(store.open_for_enrolment("../alice").is_err(), "no name");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The same set sealed is set aside by the enrolment itself, so its error
    /// asks for nothing else.
    #[test]
    fn a_sealed_set_that_is_not_for_this_store_only_needs_an_enrolment() {
        for (name, user, version) in [("sealed-later", "alice", 2), ("sealed-foreign", "bob", 1)] {
            let (dir, mut store, sealed) = alice_sealed(name, || Sealing::Tpm);
            store.creds_bin = script(&dir, "creds-echo.sh", "cat");
            let mut set = UserTemplates::new(user, 1000, "glintr100");
            set.version = version;
            std::fs::write(&sealed, serde_json::to_vec(&set).unwrap()).unwrap();
            let e = store.load("alice").unwrap_err().to_string();
            assert!(e.ends_with("; re-enrol"), "{}", e);
            assert!(store.open_for_enrolment("alice").unwrap().is_none());
            assert!(sealed.exists(), "kept until the new set is saved");
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// The fault can pass between the failed open and the test value, so the
    /// set gets a second try before it goes aside.
    #[test]
    fn enrolment_tries_a_sealed_set_again_once_a_test_value_opens() {
        let (dir, mut store, sealed) = alice_sealed("openenrol-again", || Sealing::Tpm);
        let set = UserTemplates::new("alice", 1000, "glintr100");
        std::fs::write(dir.join("set"), serde_json::to_string(&set).unwrap()).unwrap();
        store.creds_bin = script(
            &dir,
            "creds-again.sh",
            "cat >/dev/null\ncd \"${0%/*}\" || exit 1\n[ -e tried ] && exec cat set\n: > tried\necho 'State not recoverable' >&2\nexit 1",
        );
        let opened = store.open_for_enrolment("alice").unwrap();
        assert_eq!(opened.expect("the set opens").user, "alice");
        assert!(sealed.exists(), "and stays where it is");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A TPM that fails on the set twice and works in between looks like a set
    /// that is no good. Enrolling must not lose it: it stays in place until
    /// the new set is saved, and is kept beside that one, to be put back.
    #[test]
    fn enrolment_does_not_lose_a_good_sealed_set_the_tpm_fails_on() {
        let (dir, mut store, sealed) = alice_sealed("openenrol-kept", || Sealing::Tpm);
        let mut set = UserTemplates::new("alice", 1000, "glintr100");
        set.templates.push(tmpl(vec![1.0, 0.0], 1, CAM));
        set.templates.push(tmpl(vec![0.0, 1.0], 2, CAM));
        std::fs::write(&sealed, serde_json::to_vec(&set).unwrap()).unwrap();
        let said = "Failed to unseal secret using TPM2: State not recoverable";
        let failing = fake_creds(&dir, "creds-failing.sh", 1, said);
        let working = script(&dir, "creds-echo.sh", "cat");
        let looks = |store: &Store| store.load("alice").unwrap().unwrap().templates.len();
        let aside = || {
            let all = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path());
            let kept = |p: &PathBuf| p.to_string_lossy().contains("alice.cred.unreadable-");
            all.filter(kept).collect::<Vec<_>>()
        };

        // Cancelled, or the window never came up: nothing has changed.
        store.creds_bin = failing;
        assert!(store.open_for_enrolment("alice").unwrap().is_none());
        store.creds_bin = working;
        assert_eq!(looks(&store), 2, "the set opens again");

        // Seen through, with several saves: the first keeps the old set.
        store.creds_bin = dir.join("creds-failing.sh");
        let old = std::fs::read(&sealed).unwrap();
        std::fs::write(&sealed, old).unwrap(); // Not in the cache any more.
        assert!(store.open_for_enrolment("alice").unwrap().is_none());
        store.creds_bin = dir.join("creds-echo.sh");
        set.templates.pop();
        store.save(&set).unwrap();
        store.save(&set).unwrap();
        assert_eq!(looks(&store), 1);
        let kept = aside();
        assert_eq!(kept.len(), 1, "{:?}", kept);

        // The way back, with the daemon running.
        std::fs::rename(&kept[0], &sealed).unwrap();
        assert_eq!(looks(&store), 2, "put back");

        // An enrolment that opened the set replaces it without a copy.
        assert!(store.open_for_enrolment("alice").unwrap().is_some());
        store.save(&set).unwrap();
        assert!(aside().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Runs the real thing when it can (root, TPM). Otherwise it is skipped,
    /// loudly, unless FACEAUTH_REQUIRE_TPM=1 (the release check), which makes
    /// a skip a failure.
    #[test]
    fn sealed_roundtrip_when_this_machine_can() {
        // As a user, the probe makes PID 1 ask polkit, which raises a consent
        // window on the desktop: only root probes.
        let sealing = if nix::unistd::geteuid().is_root() {
            Sealing::detect()
        } else {
            Sealing::Plain("not root".into())
        };
        let Sealing::Tpm = sealing else {
            if std::env::var("FACEAUTH_REQUIRE_TPM").as_deref() == Ok("1") {
                panic!(
                    "FACEAUTH_REQUIRE_TPM=1 and this machine cannot seal: {}",
                    sealing.describe()
                );
            }
            eprintln!("SKIPPED (not a pass): {}", sealing.describe());
            return;
        };
        let dir = temp("sealed");
        let store = Store::open_with(&dir, Sealing::Tpm).unwrap();
        let mut u = UserTemplates::new("alice", 1000, "glintr100");
        u.templates.push(tmpl(vec![1.0, 0.0], 1, "ipu3:x"));
        // Plaintext left by an older build is sealed on first load.
        let plain = store.path_for("alice").unwrap();
        std::fs::write(&plain, serde_json::to_string(&u).unwrap()).unwrap();
        let back = store.load("alice").unwrap().unwrap();
        assert_eq!(back.templates.len(), 1);
        assert!(!plain.exists(), "plaintext should be gone after sealing");
        let sealed = store.sealed_path_for("alice").unwrap();
        assert!(sealed.exists());
        assert_eq!(
            std::fs::metadata(&sealed).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(
            !std::fs::read_to_string(&sealed)
                .unwrap()
                .contains("embedding"),
            "the sealed file must not carry the JSON"
        );
        // Renamed to another user, the blob does not open (name-bound).
        std::fs::copy(&sealed, dir.join("bob.cred")).unwrap();
        assert!(store.load("bob").is_err());
        assert!(store.delete("alice").unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }
}
