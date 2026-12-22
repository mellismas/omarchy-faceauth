//! Looks at a real V4L2 capture node, one after another, as the daemon takes
//! them. Ignored by default because they need a camera that nothing else is
//! using. The kernel's virtual camera (`vivid`) will do:
//!
//! ```text
//! FACEAUTH_TEST_VIDEO=/dev/video0 cargo test -p faceauth-camera --test streaming looks -- --ignored
//! ```

use faceauth_camera::sys::{V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_YUYV};
use faceauth_camera::v4l2::{Controls, VideoDevice};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The node itself, not a link to it: `/proc/self/maps` names the node.
fn node(var: &str) -> PathBuf {
    let path = std::env::var_os(var).unwrap_or_else(|| panic!("set {var} to a capture node"));
    std::fs::canonicalize(path).unwrap_or_else(|e| panic!("{var}: {e}"))
}

fn open(node: &Path) -> VideoDevice {
    let mut dev = VideoDevice::open(node).expect("open the camera");
    let formats = dev.formats().expect("list formats");
    let format = formats
        .iter()
        .map(|(f, _)| *f)
        .find(|f| [V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_YUYV].contains(f))
        .expect("a grey or YUYV format");
    dev.set_format(640, 480, format).expect("set the format");
    dev
}

/// Twice around the queue, so every buffer is filled and queued again.
fn read_frames(dev: &mut VideoDevice) {
    dev.stream_on().expect("stream");
    for frame in 0..12 {
        let f = dev
            .next_frame(Duration::from_secs(5))
            .expect("dequeue")
            .expect("a frame in time");
        let blank = f.data().iter().all(|b| *b == 0);
        assert!(!blank, "frame {frame}: the picture is empty");
    }
}

/// How many of this process's mappings belong to the camera node: one for
/// each buffer the driver allocated.
fn driver_buffers_mapped(node: &Path) -> usize {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("read the mappings");
    let node = node.to_str().expect("a plain path");
    maps.lines().filter(|l| l.ends_with(node)).count()
}

/// This process's locked memory, in kB.
fn locked_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("read the status");
    let line = status.lines().find_map(|l| l.strip_prefix("VmLck:"));
    let kb = line.and_then(|l| l.trim().strip_suffix(" kB"));
    kb.expect("a VmLck line").parse().expect("a number")
}

/// Does this process still hold a picture at `address`? Read through the
/// kernel, because the memory may be unmapped by now, into a buffer that was
/// there before, because a new one could take its place.
fn holds_a_picture(address: u64, bytes: &mut [u8]) -> bool {
    let memory = std::fs::File::open("/proc/self/mem").expect("open the memory");
    match memory.read_exact_at(bytes, address) {
        Ok(()) => bytes.iter().any(|b| *b != 0),
        Err(_) => false,
    }
}

/// Issue #67: a look must not make the driver allocate frame buffers, since
/// that request can make the kernel kill another program. The camera is free
/// for another program between looks, a look that finds it busy fails, and
/// the next look works again.
#[test]
#[ignore = "needs a V4L2 capture node in FACEAUTH_TEST_VIDEO"]
fn looks_use_reserved_memory_and_leave_the_camera_free() {
    let node = node("FACEAUTH_TEST_VIDEO");
    for look in 0..3 {
        let mut dev = open(&node);
        dev.request_buffers(6).expect("buffers");
        assert_eq!(
            driver_buffers_mapped(&node),
            0,
            "look {look}: the driver allocated the frame buffers"
        );
        read_frames(&mut dev);

        let mut other = VideoDevice::open(&node).expect("open a second handle");
        let format = dev.format().expect("a format").pixelformat;
        let busy = other
            .set_format(640, 480, format)
            .and_then(|_| other.request_buffers(6));
        assert!(busy.is_err(), "look {look}: two programs held the camera");
    }
}

/// A driver that can't write to a program's memory still works, through
/// buffers of its own (`vivid` with `allocators=1`).
#[test]
#[ignore = "needs a V4L2 capture node without user memory in FACEAUTH_TEST_VIDEO_OWN_BUFFERS"]
fn a_camera_without_user_memory_uses_its_own_buffers() {
    let node = node("FACEAUTH_TEST_VIDEO_OWN_BUFFERS");
    for _ in 0..3 {
        let mut dev = open(&node);
        dev.request_buffers(6).expect("buffers");
        assert_eq!(driver_buffers_mapped(&node), 6);
        read_frames(&mut dev);
    }
    assert_eq!(driver_buffers_mapped(&node), 0, "buffers left mapped");
}

/// A look leaves no picture behind, also when the camera is unplugged in the
/// middle of it. That look's memory is then given up, not used again.
#[test]
#[ignore = "needs a vivid capture node in FACEAUTH_TEST_VIVID"]
fn an_unplugged_camera_leaves_no_picture_and_no_extra_memory() {
    let node = node("FACEAUTH_TEST_VIVID");
    for unplug in [false, true, true, true, false] {
        let mut dev = open(&node);
        dev.request_buffers(6).expect("buffers");
        read_frames(&mut dev);
        let frame = dev.next_frame(Duration::from_secs(5)).expect("dequeue");
        let frame = frame.expect("a frame in time");
        let address = frame.data().as_ptr() as u64;
        let mut bytes = vec![0; frame.data().len()];
        assert!(
            holds_a_picture(address, &mut bytes),
            "no picture to look for"
        );
        drop(frame);
        let in_use = locked_kb();
        assert_ne!(in_use, 0, "the frame memory is not locked");
        if unplug {
            let controls = Controls::open(&node).expect("open the controls");
            let disconnect = controls.find("disconnect").expect("list the controls");
            let id = disconnect.expect("vivid's Disconnect control").id;
            controls.set(id, 1).expect("unplug the camera");
        }
        drop(dev);
        assert!(
            !holds_a_picture(address, &mut bytes),
            "unplugged {unplug}: the last picture is still in memory"
        );
        let kept = if unplug { 0 } else { in_use };
        assert_eq!(locked_kb(), kept, "unplugged {unplug}: memory kept, in kB");
    }
}

/// A look cut off by the machine going to sleep ends cleanly after it wakes:
/// no picture stays behind, and the next look works in the same memory.
///
/// This really puts the machine to sleep, for about three seconds, and needs
/// root. Run it in an emulator.
#[test]
#[ignore = "sleeps the machine; needs FACEAUTH_TEST_SLEEP (a state in /sys/power/state) and FACEAUTH_TEST_VIDEO"]
fn a_look_interrupted_by_sleep_ends_cleanly() {
    let state = std::env::var("FACEAUTH_TEST_SLEEP").expect("a state in /sys/power/state");
    let node = node("FACEAUTH_TEST_VIDEO");
    for _ in 0..2 {
        let mut dev = open(&node);
        dev.request_buffers(6).expect("buffers");
        read_frames(&mut dev);
        let frame = dev.next_frame(Duration::from_secs(5)).expect("dequeue");
        let frame = frame.expect("a frame in time");
        let address = frame.data().as_ptr() as u64;
        let mut bytes = vec![0; frame.data().len()];
        drop(frame);
        let in_use = locked_kb();
        assert_ne!(in_use, 0, "the frame memory is not locked");

        let alarm = "/sys/class/rtc/rtc0/wakealarm";
        std::fs::write(alarm, "0").expect("clear the alarm");
        std::fs::write(alarm, "+3").expect("set the alarm");
        // Returns once the machine is awake again.
        std::fs::write("/sys/power/state", &state).expect("sleep");

        // The camera may have stopped for good or carried on. Neither may hang.
        let after = dev.next_frame(Duration::from_secs(5));
        println!("first frame after waking: {:?}", after.map(|f| f.is_some()));
        drop(dev);
        assert!(
            !holds_a_picture(address, &mut bytes),
            "the last picture is still in memory"
        );
        assert_eq!(locked_kb(), in_use, "memory kept, in kB");
    }
    read_frames(&mut {
        let mut dev = open(&node);
        dev.request_buffers(6).expect("buffers");
        dev
    });
}
