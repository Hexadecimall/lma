//! Lightweight cross-platform live microphone capture (16 kHz mono PCM16 LE).
//!
//! - macOS: native `AudioToolbox` `AudioQueueNewInput` (zero external binaries/crates)
//! - Linux: `arecord` (ALSA) streaming raw 16 kHz mono PCM16 to stdout
//! - Other platforms: clear actionable error (file/HTTP STT remains available)
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use tokio::sync::mpsc;

pub struct MicCapture {
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl MicCapture {
    /// Start capturing 16 kHz mono signed 16-bit little-endian PCM chunks into `tx`.
    pub fn start(tx: mpsc::Sender<Vec<u8>>) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        start_platform(stop, tx)
    }

    pub fn stop(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MicCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(target_os = "macos")]
fn start_platform(stop: Arc<AtomicBool>, tx: mpsc::Sender<Vec<u8>>) -> Result<MicCapture, String> {
    use std::ffi::c_void;

    const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
    const K_LINEAR_PCM_FORMAT_FLAG_IS_SIGNED_INTEGER: u32 = 1 << 2;
    const K_LINEAR_PCM_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;
    const BUFFER_COUNT: usize = 4;
    // 100ms per buffer @ 16kHz mono 16-bit = 3200 bytes
    const BUFFER_BYTES: u32 = 3200;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AudioStreamBasicDescription {
        sample_rate: f64,
        format_id: u32,
        format_flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels_per_frame: u32,
        bits_per_channel: u32,
        reserved: u32,
    }

    #[repr(C)]
    struct AudioQueueBuffer {
        audio_data_bytes_capacity: u32,
        audio_data: *mut c_void,
        audio_data_byte_size: u32,
        user_data: *mut c_void,
        packet_description_capacity: u32,
        packet_descriptions: *mut c_void,
        packet_description_count: u32,
    }

    type AudioQueueRef = *mut c_void;
    type AudioQueueBufferRef = *mut AudioQueueBuffer;
    type InputCallback = unsafe extern "C" fn(
        *mut c_void,
        AudioQueueRef,
        AudioQueueBufferRef,
        *const c_void,
        u32,
        *const c_void,
    );

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        fn AudioQueueNewInput(
            in_format: *const AudioStreamBasicDescription,
            in_callback_proc: InputCallback,
            in_user_data: *mut c_void,
            in_callback_run_loop: *mut c_void,
            in_callback_run_loop_mode: *const c_void,
            in_flags: u32,
            out_aq: *mut AudioQueueRef,
        ) -> i32;
        fn AudioQueueAllocateBuffer(
            in_aq: AudioQueueRef,
            in_buffer_byte_size: u32,
            out_buffer: *mut AudioQueueBufferRef,
        ) -> i32;
        fn AudioQueueEnqueueBuffer(
            in_aq: AudioQueueRef,
            in_buffer: AudioQueueBufferRef,
            in_num_packet_descs: u32,
            in_packet_descs: *const c_void,
        ) -> i32;
        fn AudioQueueStart(in_aq: AudioQueueRef, in_start_time: *const c_void) -> i32;
        fn AudioQueueStop(in_aq: AudioQueueRef, in_immediate: u8) -> i32;
        fn AudioQueueDispose(in_aq: AudioQueueRef, in_immediate: u8) -> i32;
    }

    struct CallbackCtx {
        tx: mpsc::Sender<Vec<u8>>,
        stop: Arc<AtomicBool>,
    }

    unsafe extern "C" fn on_audio(
        user_data: *mut c_void,
        aq: AudioQueueRef,
        buf: AudioQueueBufferRef,
        _start_time: *const c_void,
        _num_packets: u32,
        _packet_descs: *const c_void,
    ) {
        if user_data.is_null() || buf.is_null() {
            return;
        }
        let ctx = unsafe { &*(user_data as *const CallbackCtx) };
        if ctx.stop.load(Ordering::Relaxed) {
            return;
        }
        let size = unsafe { (*buf).audio_data_byte_size } as usize;
        let ptr = unsafe { (*buf).audio_data } as *const u8;
        if size > 0 && !ptr.is_null() {
            let bytes = unsafe { std::slice::from_raw_parts(ptr, size) }.to_vec();
            let _ = ctx.tx.try_send(bytes);
        }
        if !ctx.stop.load(Ordering::Relaxed) {
            let _ = unsafe { AudioQueueEnqueueBuffer(aq, buf, 0, std::ptr::null()) };
        }
    }

    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let stop_worker = Arc::clone(&stop);

    let join = std::thread::Builder::new()
        .name("lma-mic".into())
        .spawn(move || {
            let fmt = AudioStreamBasicDescription {
                sample_rate: 16_000.0,
                format_id: K_AUDIO_FORMAT_LINEAR_PCM,
                format_flags: K_LINEAR_PCM_FORMAT_FLAG_IS_SIGNED_INTEGER
                    | K_LINEAR_PCM_FORMAT_FLAG_IS_PACKED,
                bytes_per_packet: 2,
                frames_per_packet: 1,
                bytes_per_frame: 2,
                channels_per_frame: 1,
                bits_per_channel: 16,
                reserved: 0,
            };
            let ctx = Box::new(CallbackCtx {
                tx,
                stop: Arc::clone(&stop_worker),
            });
            let ctx_ptr = Box::into_raw(ctx);
            let mut aq: AudioQueueRef = std::ptr::null_mut();
            let st = unsafe {
                AudioQueueNewInput(
                    &fmt,
                    on_audio,
                    ctx_ptr.cast(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    &mut aq,
                )
            };
            if st != 0 || aq.is_null() {
                unsafe { drop(Box::from_raw(ctx_ptr)) };
                let _ = ready_tx.send(Err(format!(
                    "cannot open macOS microphone (AudioQueueNewInput status {st}; grant Microphone access to your terminal in System Settings -> Privacy & Security)"
                )));
                return;
            }
            for _ in 0..BUFFER_COUNT {
                let mut buf: AudioQueueBufferRef = std::ptr::null_mut();
                let s1 = unsafe { AudioQueueAllocateBuffer(aq, BUFFER_BYTES, &mut buf) };
                let s2 = if s1 == 0 {
                    unsafe { AudioQueueEnqueueBuffer(aq, buf, 0, std::ptr::null()) }
                } else {
                    s1
                };
                if s2 != 0 {
                    unsafe {
                        AudioQueueDispose(aq, 1);
                        drop(Box::from_raw(ctx_ptr));
                    }
                    let _ = ready_tx.send(Err(format!(
                        "cannot allocate macOS audio buffer (status {s2})"
                    )));
                    return;
                }
            }
            let st = unsafe { AudioQueueStart(aq, std::ptr::null()) };
            if st != 0 {
                unsafe {
                    AudioQueueDispose(aq, 1);
                    drop(Box::from_raw(ctx_ptr));
                }
                let _ = ready_tx.send(Err(format!(
                    "cannot start macOS microphone capture (status {st}; grant Microphone permission to your terminal)"
                )));
                return;
            }
            let _ = ready_tx.send(Ok(()));
            crate::tui::logs::emit(
                "stt_mic",
                "started macOS AudioToolbox capture (16000 Hz mono PCM16, 100ms buffers)",
            );
            while !stop_worker.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            unsafe {
                AudioQueueStop(aq, 1);
                AudioQueueDispose(aq, 1);
                drop(Box::from_raw(ctx_ptr));
            }
            crate::tui::logs::emit("stt_mic", "stopped macOS AudioToolbox capture");
        })
        .map_err(|e| format!("cannot start microphone thread: {e}"))?;

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(MicCapture {
            stop,
            join: Some(join),
        }),
        Ok(Err(err)) => {
            let _ = join.join();
            Err(err)
        }
        Err(_) => {
            let _ = join.join();
            Err("microphone thread exited unexpectedly".into())
        }
    }
}

#[cfg(target_os = "linux")]
fn start_platform(stop: Arc<AtomicBool>, tx: mpsc::Sender<Vec<u8>>) -> Result<MicCapture, String> {
    use std::{
        io::Read,
        process::{Command, Stdio},
    };
    let mut child = Command::new("arecord")
        .args(["-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("cannot start `arecord` for microphone capture: {e} (install alsa-utils)"))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "arecord stdout unavailable".to_string())?;
    let stop_worker = Arc::clone(&stop);
    let join = std::thread::Builder::new()
        .name("lma-mic".into())
        .spawn(move || {
            let mut buf = [0u8; 3200];
            while !stop_worker.load(Ordering::Relaxed) {
                match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let _ = tx.try_send(buf[..n].to_vec());
                    }
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        })
        .map_err(|e| format!("cannot start microphone reader thread: {e}"))?;
    Ok(MicCapture {
        stop,
        join: Some(join),
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn start_platform(_stop: Arc<AtomicBool>, _tx: mpsc::Sender<Vec<u8>>) -> Result<MicCapture, String> {
    Err("live terminal microphone capture is currently supported on macOS and Linux; use the browser Mic button (`lma s -st auto`) or `lma t` on this platform".into())
}
