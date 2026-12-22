//! Looks at a real V4L2 capture node, one after another, as the daemon takes
//! them. Ignored by default because they need a camera that nothing else is
//! using. The kernel's virtual camera (`vivid`) will do:
//!
//! ```text
//! FACEAUTH_TEST_VIDEO=/dev/video0 cargo test -p faceauth-camera --test streaming looks -- --ignored
//! ```

use faceauth_camera::sys::{V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_YUYV};
use faceauth_camera::v4l2::VideoDevice;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn node(var: &str) -> PathBuf {
    std::env::var_os(var)
        .unwrap_or_else(|| panic!("set {var} to a capture node"))
        .into()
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
