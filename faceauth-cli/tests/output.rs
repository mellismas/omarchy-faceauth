//! What `faceauth` prints, and the status it exits with, from the built
//! binary against a daemon stand-in: a socket that answers one request.
//! Nothing here opens a camera, and nothing here gets as far as restarting
//! the service: no config it writes has the walk-away lock on.

use serde_json::{json, Value};
use std::ffi::OsStr;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Run {
    #[track_caller]
    fn is(&self, code: i32, stdout: &str, stderr: &str) {
        assert_eq!(self.stdout, stdout);
        assert_eq!(self.stderr, stderr);
        assert_eq!(self.code, Some(code));
    }
}

/// A directory of this test's own, removed when it is dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Scratch {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let dir = std::env::temp_dir().join(format!(
                "faceauth-cli-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            // A directory that is already there belongs to someone else.
            match std::fs::create_dir(&dir) {
                Ok(()) => return Scratch(dir),
                Err(e) => assert_eq!(e.kind(), ErrorKind::AlreadyExists, "{dir:?}: {e}"),
            }
        }
    }

    fn config(&self, text: &str) -> PathBuf {
        let path = self.0.join("config.toml");
        std::fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn faceauth<A: AsRef<OsStr>>(args: &[A]) -> Run {
    faceauth_from(args, Stdio::null())
}

fn faceauth_from<A: AsRef<OsStr>>(args: &[A], stdin: Stdio) -> Run {
    let out = Command::new(env!("CARGO_BIN_EXE_faceauth"))
        .args(args)
        .env_remove("RUST_LOG")
        .env_remove("RUST_BACKTRACE")
        .env_remove("RUST_LIB_BACKTRACE")
        .env_remove("FACEAUTH_MODELS")
        .stdin(stdin)
        .output()
        .unwrap();
    Run {
        code: out.status.code(),
        stdout: String::from_utf8(out.stdout).unwrap(),
        stderr: String::from_utf8(out.stderr).unwrap(),
    }
}

/// Run `args --user mike --socket S` with a daemon behind S that answers
/// `reply`, and return the request it was sent beside the run.
fn asked(args: &[&str], reply: Value) -> (Value, Run) {
    asked_from(args, reply, Stdio::null())
}

/// `asked`, with `stdin` as the command's input.
fn asked_from(args: &[&str], reply: Value, stdin: Stdio) -> (Value, Run) {
    let dir = Scratch::new();
    let socket = dir.0.join("s");
    let listener = UnixListener::bind(&socket).unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut line = String::new();
        BufReader::new(stream.try_clone().unwrap())
            .read_line(&mut line)
            .unwrap();
        tx.send(line).unwrap();
        writeln!(stream, "{}", reply).unwrap();
    });
    let mut all = args.to_vec();
    all.extend(["--user", "mike", "--socket", socket.to_str().unwrap()]);
    let run = faceauth_from(&all, stdin);
    let request = rx.try_recv().expect("the command asked the daemon");
    (serde_json::from_str(&request).unwrap(), run)
}

const SEALED: &str = "Templates are sealed to this machine's TPM, root-only: a copy is useless anywhere else, and only root can open one here.";
const PLAIN: &str = "Note: templates are plaintext at rest (root 0600): the daemon could not seal them (its log says why).";

fn enrolled(path: &str) -> Value {
    json!({ "result": "enrolled", "added": 5, "total": 12, "consistency_min": 0.7123, "consistency_mean": 0.8456, "path": path })
}

fn saved(path: &str, rest: &str) -> String {
    format!(
        "Saved 12 templates (5 new) to {}\nTemplate self-consistency (pairwise cosine): min 0.712 mean 0.846\n{}\n",
        path, rest
    )
}

#[test]
fn the_walk_through_enrolment_reports_what_it_saved_or_why_not() {
    let cue = "Enrolling mike: follow the window on your screen. This terminal waits for it.\n";
    let (request, run) = asked(&["enroll"], enrolled("/t/mike.cred"));
    assert_eq!(
        request,
        json!({ "user": "mike", "enrol_session": { "label": "enrol", "start_at": null } })
    );
    run.is(0, &format!("{}{}", cue, saved("/t/mike.cred", SEALED)), "");

    // A refusal is told in the daemon's words, any other answer whole.
    let (_, run) = asked(&["enroll"], json!({ "result": "error", "message": "busy" }));
    run.is(1, cue, "Error: enrolment failed: busy\n");
    let (_, run) = asked(&["enroll"], json!({ "result": "no_face", "elapsed_ms": 5 }));
    run.is(
        1,
        cue,
        "Error: enrolment failed: {\"result\":\"no_face\",\"elapsed_ms\":5}\n",
    );
}

#[test]
fn the_one_look_enrolment_reports_what_it_saved_or_the_whole_answer() {
    let args = ["enroll", "--look", "--seconds", "2", "--count", "3"];
    let cue = "Enrolling mike: look at the camera and move your head a little, for up to 4 s.\n";
    let (request, run) = asked(&args, enrolled("/t/mike.json"));
    assert_eq!(
        request,
        json!({ "user": "mike", "enroll": "enrol", "seconds": 2.0, "count": 3, "enroll_pose": null })
    );
    run.is(0, &format!("{}{}", cue, saved("/t/mike.json", PLAIN)), "");

    // The longest look the service allows, too.
    let long = ["enroll", "--look", "--seconds", "60", "--count", "3"];
    let (_, run) = asked(&long, enrolled("/t/mike.json"));
    assert!(run.stdout.contains("for up to 20 s.\n"), "{}", run.stdout);

    // Unlike the walk-through, a refusal here is the daemon's JSON too.
    let (_, run) = asked(&args, json!({ "result": "error", "message": "busy" }));
    run.is(
        1,
        cue,
        "Error: enrolment failed: {\"result\":\"error\",\"message\":\"busy\"}\n",
    );
}

/// The commands that take only `--socket` and `--user`.
#[test]
fn the_scripted_commands_send_one_request_and_print_the_answer() {
    let (request, run) = asked(&["templates", "delete"], json!({ "result": "deleted" }));
    assert_eq!(request, json!({ "user": "mike", "delete_templates": true }));
    run.is(0, "{\"result\":\"deleted\"}\n", "");

    let (request, run) = asked(
        &["enrol-control", "redo"],
        json!({ "result": "error", "message": "no session" }),
    );
    assert_eq!(request, json!({ "user": "mike", "enrol_control": "redo" }));
    run.is(2, "", "{\"result\":\"error\",\"message\":\"no session\"}\n");

    let (request, run) = asked(&["probe"], json!({ "result": "no_face", "elapsed_ms": 5 }));
    assert_eq!(request, json!({ "user": "mike", "probe": true }));
    run.is(1, "", "{\"result\":\"no_face\",\"elapsed_ms\":5}\n");

    let (request, run) = asked(
        &["presence"],
        json!({ "result": "presence_mode", "mode": "default", "watching": false }),
    );
    assert_eq!(request, json!({ "user": "mike", "presence_mode": "query" }));
    run.is(
        0,
        "{\"result\":\"presence_mode\",\"mode\":\"default\",\"watching\":false}\n",
        "",
    );
}

#[test]
fn the_scripted_commands_refuse_bad_arguments_before_they_ask() {
    let dir = Scratch::new();
    let socket = dir.0.join("nobody");
    let socket = socket.to_str().unwrap();
    for command in [
        &["templates", "delete"][..],
        &["enrol-control", "redo"],
        &["probe"],
        &["presence"],
    ] {
        let with = |more: &[&str]| {
            let mut args = command.to_vec();
            args.extend(["--socket", socket]);
            args.extend(more);
            faceauth(&args)
        };
        with(&["--user", "mike", "--usr"]).is(1, "", "Error: unknown flag --usr\n");
        // The unknown flag is told first.
        with(&["--usr", "--user"]).is(1, "", "Error: unknown flag --usr\n");
        with(&["--user"]).is(1, "", "Error: --user needs a value\n");
        with(&["--user", "mike"]).is(
            1,
            "",
            &format!(
                "Error: connect {}\n\nCaused by:\n    No such file or directory (os error 2)\n",
                socket
            ),
        );
    }
}

fn save_times(command: &str, path: &Path, times: &[&str]) -> Run {
    let mut args = vec!["presence", command, "--config", path.to_str().unwrap()];
    args.extend(times);
    faceauth(&args)
}

const OFF: &str = "# kept\n[presence]\nenabled = false\nuser = \"mike\"\n";

/// Command, its arguments, the lines they add, its name in the messages,
/// and what it says when it is given no time.
const TIMES: [(&str, [&str; 4], &str, &str, &str); 2] = [
    (
        "obscured-lock",
        ["--default", "5", "--secure", "3"],
        "obscured_face_lock = 5\nsecure_obscured_face_lock = 3\n",
        "obscured face lock time",
        "Error: give --default never|MINUTES, --secure MINUTES, or both\n",
    ),
    (
        "away-time",
        ["--default", "never", "--secure", "30"],
        "away_seconds = \"never\"\nsecure_away_seconds = 30.0\n",
        "away time",
        "Error: give --default never|SECONDS, --secure SECONDS, or both\n",
    ),
];

#[test]
fn a_lock_time_is_saved_and_the_walk_away_lock_stays_off() {
    for (command, times, added, name, _) in TIMES {
        let dir = Scratch::new();
        let said = format!("{} saved; the walk-away lock stays off\n", name);
        let path = dir.config(OFF);
        save_times(command, &path, &times).is(0, &said, "");
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("{}{}", OFF, added));

        // No config yet: it starts empty, and empty is off.
        let path = dir.0.join("new.toml");
        save_times(command, &path, &times).is(0, &said, "");
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, format!("[presence]\n{}", added));
    }
}

#[test]
fn a_lock_time_that_cannot_be_saved_is_an_error_and_changes_nothing() {
    for (command, times, _, _, no_time) in TIMES {
        let dir = Scratch::new();
        let shown = dir.0.display().to_string();
        // The times are checked before the config is read.
        save_times(command, &dir.0, &[]).is(1, "", no_time);
        save_times(command, &dir.0, &times).is(
            1,
            "",
            &format!(
                "Error: read {}\n\nCaused by:\n    Is a directory (os error 21)\n",
                shown
            ),
        );
        save_times(command, Path::new("/proc/faceauth-absent/config.toml"), &times).is(
            1,
            "",
            "Error: write /proc/faceauth-absent/config.toml (run as root)\n\nCaused by:\n    No such file or directory (os error 2)\n",
        );
        let path = dir.config("[presence\n");
        let run = save_times(command, &path, &times);
        assert_eq!((run.code, run.stdout.as_str()), (Some(1), ""));
        let refused = format!(
            "Error: the change would leave {} unusable by the daemon; nothing was written\n",
            path.display()
        );
        assert!(run.stderr.starts_with(&refused), "{}", run.stderr);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[presence\n");
    }
}

/// An option typed with nothing after it is refused before the command does
/// anything, not replaced by its default. Each command here has a scratch
/// config or socket, so none can reach the live ones.
#[test]
fn an_option_without_its_value_is_refused_and_changes_nothing() {
    let dir = Scratch::new();
    let path = dir.config(OFF);
    for (command, ..) in TIMES {
        for (times, bare) in [
            (&["--default", "30", "--secure"][..], "--secure"),
            (&["--default", "--secure", "30"], "--default"),
        ] {
            let error = format!("Error: {} needs a value\n", bare);
            save_times(command, &path, times).is(1, "", &error);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), OFF);
        }
    }
    let socket = dir.0.join("nobody");
    let socket = socket.to_str().unwrap();
    for (command, bare) in [
        (&["enroll", "--look", "--label"][..], "--label"),
        (&["enroll", "--look", "--seconds"], "--seconds"),
        (&["enroll", "--look", "--count"], "--count"),
        (&["enroll", "--start"], "--start"),
        (&["enroll", "--terminal", "--poses"], "--poses"),
        (&["consent-answer", "--passwordless"], "--passwordless"),
    ] {
        let args = [
            &command[..1],
            &["--socket", socket, "--user", "mike"],
            &command[1..],
        ];
        faceauth(&args.concat()).is(1, "", &format!("Error: {} needs a value\n", bare));
    }
}

/// A word or a flag a command does not take is refused before the command
/// does anything, not dropped: `templates delete bob` is not "delete mine".
/// Each command here has a scratch config or socket, and `on|off` a config
/// that cannot be read, so that it could not restart the service.
#[test]
fn an_argument_a_command_does_not_take_is_refused_and_changes_nothing() {
    let dir = Scratch::new();
    let path = dir.config(OFF);
    let config = path.to_str().unwrap();
    let models = dir.0.join("models");
    let manifest = dir.0.join("models.toml");
    std::fs::write(&manifest, "model = []\n").unwrap();
    let socket = dir.0.join("nobody");
    let on_socket = ["--user", "mike", "--socket", socket.to_str().unwrap()];
    let on_config = ["--config", config];
    let on_no_config = ["--config", dir.0.to_str().unwrap()];
    let on_models = [
        "--manifest",
        manifest.to_str().unwrap(),
        "--dir",
        models.to_str().unwrap(),
    ];
    for (command, own) in [
        (&["enroll"][..], &on_socket[..]),
        (&["templates", "delete"], &on_socket),
        (&["enrol-control", "redo"], &on_socket),
        (&["probe"], &on_socket),
        (&["auth"], &on_socket),
        (&["calibrate", "--guided"], &on_socket),
        (&["consent-answer"], &on_socket),
        (&["presence"], &on_socket),
        (&["presence", "mode"], &on_socket),
        (&["presence", "mode", "secure"], &on_socket),
        (&["presence", "on"], &on_no_config),
        (&["presence", "off"], &on_no_config),
        (&["presence", "away-time", "--default", "never"], &on_config),
        (
            &["presence", "obscured-lock", "--default", "never"],
            &on_config,
        ),
        (&["doctor"], &[]),
        (&["models", "fetch"], &on_models),
    ] {
        for (extra, error) in [
            ("bob", "unexpected argument \"bob\""),
            ("--user=bob", "unknown flag --user=bob"),
            ("-u", "unknown flag -u"),
            ("-\x1b[2J", "unknown flag -\\u{1b}[2J"),
        ] {
            let args = [command, own, &[extra]].concat();
            let run = faceauth(&args);
            assert_eq!(run.stderr, format!("Error: {}\n", error), "{args:?}");
            assert_eq!((run.code, run.stdout.as_str()), (Some(1), ""), "{args:?}");
        }
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), OFF);
    assert!(!models.exists());
}

/// A word the window's control does not know is refused before the service is
/// asked, and a flag is not taken for the word.
#[test]
fn the_window_control_needs_its_word_first() {
    let own = ["--user", "mike", "--socket", "/nonexistent/s"];
    for word in [&[][..], &["again"]] {
        let run = faceauth(&[&["enrol-control"], word, &own].concat());
        let error = "Error: enrol-control takes continue, redo or cancel first\n";
        run.is(1, "", error);
    }
}

/// An option given twice, one that belongs to another form of `enroll`, or a
/// second answer to the approval window is refused too: it would be dropped.
#[test]
fn an_option_that_would_not_be_used_is_refused() {
    let dir = Scratch::new();
    let socket = dir.0.join("nobody");
    let own = ["--user", "mike", "--socket", socket.to_str().unwrap()];
    let form = |option| format!("{} does not go with this form of enroll", option);
    for (args, error) in [
        (
            &["templates", "delete", "--user", "bob"][..],
            "--user is given twice".to_string(),
        ),
        (&["enroll", "--count", "3"], form("--count")),
        (&["enroll", "--guided", "--seconds", "3"], form("--seconds")),
        (&["enroll", "--poses", "up"], form("--poses")),
        (&["enroll", "--look", "--poses", "up"], form("--poses")),
        (
            &["enroll", "--look", "--start", "distance"],
            form("--start"),
        ),
        (&["enroll", "--terminal", "--count", "3"], form("--count")),
        (&["enroll", "--terminal", "--look"], form("--look")),
        (&["enroll", "--guided", "--look"], form("--guided")),
        (&["enroll", "--terminal", "--guided"], form("--guided")),
        (
            &["consent-answer", "--dismiss", "--passwordless", "15"],
            "give one answer, not --dismiss and --passwordless".to_string(),
        ),
        (
            &["consent-answer", "--rearm", "--ack"],
            "give one answer, not --ack and --rearm".to_string(),
        ),
    ] {
        faceauth(&[args, &own].concat()).is(1, "", &format!("Error: {}\n", error));
    }
}

/// A length of time no clock can hold was a panic, and a pose that is not
/// one of the five ran no round and still said "Saved".
#[test]
fn a_value_enroll_cannot_use_is_refused() {
    let no_daemon = ["--user", "mike", "--socket", "/nonexistent/s"];
    let refused = |command: &[&str], error: &str| {
        let run = faceauth(&[command, &no_daemon].concat());
        run.is(1, "", &format!("Error: {}\n", error));
    };
    let look = ["enroll", "--look", "--seconds"];
    for value in ["NaN", "inf", "-20", "1e30", "ten"] {
        let error = format!("--seconds takes a number of seconds, not {:?}", value);
        refused(&[&look[..], &[value]].concat(), &error);
        #[cfg(feature = "dev-tools")]
        for tool in ["sweep", "pose"] {
            refused(&[tool, "--seconds", value], &error);
        }
    }
    for value in ["abc", "-3", "2.5"] {
        let error = format!("--count takes a whole number, not {:?}", value);
        refused(&["enroll", "--look", "--count", value], &error);
    }
    #[cfg(feature = "dev-tools")]
    {
        let rounds = "--rounds takes a whole number, not \"few\"";
        refused(&["pose", "--rounds", "few"], rounds);
        for value in ["high", "NaN", "1e100", "1.5"] {
            let error = format!("--threshold takes a number from -1 to 1, not {:?}", value);
            refused(&["sweep", "--threshold", value], &error);
        }
        let seconds = "--seconds takes a whole number of seconds, not \"ten\"";
        let dir = concat!(env!("CARGO_TARGET_TMPDIR"), "/number-errors");
        for tool in [
            &["cam", "test"][..],
            &["engine", "live"],
            &["enroll", "--user", "mike", "--store", dir],
            &["verify", "--user", "mike", "--store", dir],
            &["liveness", "capture", "--save", dir],
        ] {
            let run = faceauth(&[tool, &["--seconds", "ten"]].concat());
            run.is(1, "", &format!("Error: {}\n", seconds));
        }
        let exposure = "Error: --exposure takes a whole number of lines, not \"long\"\n";
        faceauth(&["cam", "test", "--exposure", "long"]).is(1, "", exposure);
    }
    // Nobody is told to follow a window that will not open.
    let steps = if cfg!(feature = "dev-tools") {
        "gestures, record"
    } else {
        "gestures"
    };
    let error = format!(
        "unknown start step \"chin\": --start takes any of welcome, distance, range, path, hold, {}",
        steps
    );
    refused(&["enroll", "--start", "chin"], &error);
    for (list, pose) in [("upp", "upp"), ("up,Down", "Down"), ("", "")] {
        let error = format!(
            "unknown pose {:?}: --poses takes any of centre, left, right, up, down",
            pose
        );
        refused(&["enroll", "--terminal", "--poses", list], &error);
    }
}

/// Issue 66: with no more input, a look that was not read was asked for
/// again for ever.
#[test]
fn the_terminal_enrolment_stops_when_its_input_has_ended() {
    let (request, run) = asked(
        &["enroll", "--terminal", "--poses", "up"],
        json!({ "result": "error", "message": "no camera" }),
    );
    assert_eq!(request["enroll_pose"], "up");
    assert!(
        run.stdout.contains("Not read: no camera\n"),
        "{}",
        run.stdout
    );
    assert_eq!(
        run.stderr,
        "Error: up was not read, and the input has ended, so there is nobody to ask for another try\n"
    );
    assert_eq!(run.code, Some(1));
}

/// Skipping every look used to end with "Saved: 0 templates in all" and
/// success, whatever was saved before.
#[test]
fn the_terminal_enrolment_fails_when_every_look_is_skipped() {
    let dir = Scratch::new();
    let input = dir.0.join("input");
    std::fs::write(&input, "s\n").unwrap();
    let (_, run) = asked_from(
        &["enroll", "--terminal", "--poses", "up"],
        json!({ "result": "error", "message": "no face" }),
        std::fs::File::open(&input).unwrap().into(),
    );
    assert!(!run.stdout.contains("Saved"), "{}", run.stdout);
    assert_eq!(
        run.stderr,
        "Error: no look was read, so nothing was saved\n"
    );
    assert_eq!(run.code, Some(1));
}

/// Bytes that are no text are a refusal like any other, not a crash.
#[test]
fn an_argument_that_is_not_text_is_refused() {
    faceauth(&["doctor".as_ref(), OsStr::from_bytes(b"\xff")]).is(
        1,
        "",
        "Error: the argument \"\\xFF\" is not text\n",
    );
}

/// The approval window shows the command that asked, so `--note` is only
/// there to be read: the request is the one without it.
#[test]
fn a_note_changes_nothing_in_the_request() {
    let reply = json!({ "result": "no_face", "elapsed_ms": 5 });
    let (plain, _) = asked(&["auth", "--consent"], reply.clone());
    let (noted, _) = asked(&["auth", "--consent", "--note", "1/9: nod"], reply);
    assert_eq!(plain, noted);
}

/// `presence on|off` restarts the service once it has written the config,
/// so only the failures before that are run here.
#[test]
fn the_watch_is_not_switched_in_a_config_that_cannot_be_read_or_written() {
    let dir = Scratch::new();
    let shown = dir.0.to_str().unwrap();
    for (config, error) in [
        (shown, format!("read {}\n\nCaused by:\n    Is a directory (os error 21)", shown)),
        (
            "/proc/faceauth-absent/config.toml",
            "write /proc/faceauth-absent/config.toml (run as root)\n\nCaused by:\n    No such file or directory (os error 2)".to_string(),
        ),
    ] {
        let args = ["presence", "off", "--user", "mike", "--config", config];
        faceauth(&args).is(1, "", &format!("Error: {}\n", error));
    }
}

/// The tables `faceauth sweep` prints, per yaw, nose pitch and roll bin.
#[cfg(feature = "dev-tools")]
#[test]
fn the_sweep_prints_a_table_per_angle() {
    let frame = |score: f32, yaw: f32, nose_pitch: f32, roll: f32| {
        json!({ "t": 0.0, "score": score, "template": 0, "yaw": yaw, "pitch": 0.0,
                "nose_pitch": nose_pitch, "roll": roll, "face_px": 90.0 })
    };
    let (request, run) = asked(
        &["sweep", "--seconds", "0", "--threshold", "0.4"],
        json!({ "result": "sweep", "templates": 3, "elapsed_ms": 1500, "frames": [
            frame(0.75, 0.0, 0.5, 0.0),
            frame(0.5, 0.02, 0.5, 4.0),
            frame(0.25, -0.3, 0.7, -12.0),
            frame(0.75, -0.3, 0.7, -11.0),
        ] }),
    );
    assert_eq!(request, json!({ "user": "mike", "sweep_seconds": 3.0 }));
    assert_eq!((run.code, run.stderr.as_str()), (Some(0), ""));
    // The service sweeps for 3 to 60 s, whatever was asked for.
    assert!(run.stdout.contains("for mike: 3 s."), "{}", run.stdout);
    // The cues come from a thread of their own, at any point in between.
    let lines: Vec<&str> = run
        .stdout
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with(">>> "))
        .collect();
    assert_eq!(
        lines[1..],
        [
            "4 frames in 1.5 s against 3 templates; threshold 0.40",
            "   yaw frames    min   mean    max  pass",
            "  -0.3      2  0.250  0.500  0.750   50%",
            "   0.0      2  0.500  0.625  0.750  100%",
            "npitch frames    min   mean  pass",
            "   0.5      2  0.500  0.625  100%",
            "   0.7      2  0.250  0.500   50%",
            "  roll frames    min   mean  pass",
            "   -10      2  0.250  0.500   50%",
            "     0      2  0.500  0.625  100%",
        ]
    );
}

/// Without a sweep there is no table, and no success: the service's own words
/// say why.
#[cfg(feature = "dev-tools")]
#[test]
fn a_sweep_or_a_pose_readout_the_service_refuses_fails() {
    for command in ["sweep", "pose"] {
        for (reply, why) in [
            (json!({ "result": "error", "message": "busy" }), "busy"),
            (
                json!({ "result": "not_enrolled" }),
                "{\"result\":\"not_enrolled\"}",
            ),
        ] {
            let (_, run) = asked(&[command], reply);
            assert_eq!(run.stderr, format!("Error: sweep failed: {}\n", why));
            assert_eq!(run.code, Some(1), "{}", command);
        }
    }
}
