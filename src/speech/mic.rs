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
    let backends: &[(&str, &[&str])] = &[
        (
            "pw-record",
            &["--format=s16", "--rate=16000", "--channels=1", "-"],
        ),
        (
            "parec",
            &[
                "--format=s16le",
                "--rate=16000",
                "--channels=1",
                "--raw",
            ],
        ),
        (
            "arecord",
            &["-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"],
        ),
    ];
    let mut spawned = None;
    let mut errors = Vec::new();
    for &(prog, args) in backends {
        match Command::new(prog)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                spawned = Some((prog, child));
                break;
            }
            Err(err) => errors.push(format!("{prog}: {err}")),
        }
    }
    let (backend_name, mut child) = spawned.ok_or_else(|| {
        format!(
            "no Linux microphone capture tool found (tried pw-record, parec, arecord: {}; install pipewire-utils, pulseaudio-utils, or alsa-utils)",
            errors.join("; ")
        )
    })?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("{backend_name} stdout unavailable"))?;
    crate::tui::logs::emit(
        "stt_mic",
        &format!(
            "started Linux {backend_name} capture | format=pcm_s16le | rate=16000Hz | ch=1 | chunk=100ms"
        ),
    );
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
            crate::tui::logs::emit("stt_mic", &format!("stopped Linux {backend_name} capture"));
        })
        .map_err(|e| format!("cannot start microphone reader thread: {e}"))?;
    Ok(MicCapture {
        stop,
        join: Some(join),
    })
}

#[cfg(target_os = "windows")]
fn start_platform(stop: Arc<AtomicBool>, tx: mpsc::Sender<Vec<u8>>) -> Result<MicCapture, String> {
    use std::ffi::c_void;

    const WAVE_MAPPER: u32 = u32::MAX;
    const WAVE_FORMAT_PCM: u16 = 1;
    const CALLBACK_EVENT: u32 = 0x0005_0000;
    const WHDR_DONE: u32 = 0x0000_0001;
    const WAIT_OBJECT_0: u32 = 0;
    const NUM_BUFFERS: usize = 4;
    // 100ms @ 16kHz mono 16-bit PCM = 3200 bytes.
    const BUF_BYTES: usize = 3200;

    #[repr(C)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct WaveHdr {
        lp_data: *mut u8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut WaveHdr,
        reserved: usize,
    }

    #[link(name = "winmm")]
    unsafe extern "system" {
        fn waveInOpen(
            phwi: *mut *mut c_void,
            u_device_id: u32,
            pwfx: *const WaveFormatEx,
            dw_callback: usize,
            dw_instance: usize,
            fdw_open: u32,
        ) -> u32;
        fn waveInPrepareHeader(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInUnprepareHeader(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInAddBuffer(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInStart(hwi: *mut c_void) -> u32;
        fn waveInReset(hwi: *mut c_void) -> u32;
        fn waveInClose(hwi: *mut c_void) -> u32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(
            attrs: *mut c_void,
            manual_reset: i32,
            initial_state: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
    let stop_worker = Arc::clone(&stop);

    let join = std::thread::Builder::new()
        .name("lma-mic".into())
        .spawn(move || unsafe {
            let event = CreateEventW(std::ptr::null_mut(), 0, 0, std::ptr::null());
            if event.is_null() {
                let _ = ready_tx.send(Err("Win32 CreateEventW failed for microphone".into()));
                return;
            }
            let fmt = WaveFormatEx {
                w_format_tag: WAVE_FORMAT_PCM,
                n_channels: 1,
                n_samples_per_sec: 16_000,
                n_avg_bytes_per_sec: 32_000,
                n_block_align: 2,
                w_bits_per_sample: 16,
                cb_size: 0,
            };
            let mut hwi: *mut c_void = std::ptr::null_mut();
            let rc = waveInOpen(
                &mut hwi,
                WAVE_MAPPER,
                &fmt,
                event as usize,
                0,
                CALLBACK_EVENT,
            );
            if rc != 0 || hwi.is_null() {
                let _ = CloseHandle(event);
                let _ = ready_tx.send(Err(format!(
                    "Windows microphone init failed (waveInOpen error {rc}; check microphone privacy settings)"
                )));
                return;
            }

            let mut storage: Vec<Box<[u8; BUF_BYTES]>> = (0..NUM_BUFFERS)
                .map(|_| Box::new([0u8; BUF_BYTES]))
                .collect();
            let mut headers: Vec<Box<WaveHdr>> = storage
                .iter_mut()
                .map(|buf| {
                    Box::new(WaveHdr {
                        lp_data: buf.as_mut_ptr(),
                        dw_buffer_length: BUF_BYTES as u32,
                        dw_bytes_recorded: 0,
                        dw_user: 0,
                        dw_flags: 0,
                        dw_loops: 0,
                        lp_next: std::ptr::null_mut(),
                        reserved: 0,
                    })
                })
                .collect();

            let hdr_size = std::mem::size_of::<WaveHdr>() as u32;
            let mut prepared = 0usize;
            for hdr in &mut headers {
                let rc = waveInPrepareHeader(hwi, hdr.as_mut(), hdr_size);
                if rc != 0 {
                    for h in headers.iter_mut().take(prepared) {
                        let _ = waveInUnprepareHeader(hwi, h.as_mut(), hdr_size);
                    }
                    let _ = waveInClose(hwi);
                    let _ = CloseHandle(event);
                    let _ = ready_tx.send(Err(format!("waveInPrepareHeader failed ({rc})")));
                    return;
                }
                prepared += 1;
                let rc = waveInAddBuffer(hwi, hdr.as_mut(), hdr_size);
                if rc != 0 {
                    let _ = waveInReset(hwi);
                    for h in headers.iter_mut().take(prepared) {
                        let _ = waveInUnprepareHeader(hwi, h.as_mut(), hdr_size);
                    }
                    let _ = waveInClose(hwi);
                    let _ = CloseHandle(event);
                    let _ = ready_tx.send(Err(format!("waveInAddBuffer failed ({rc})")));
                    return;
                }
            }

            let rc = waveInStart(hwi);
            if rc != 0 {
                let _ = waveInReset(hwi);
                for h in &mut headers {
                    let _ = waveInUnprepareHeader(hwi, h.as_mut(), hdr_size);
                }
                let _ = waveInClose(hwi);
                let _ = CloseHandle(event);
                let _ = ready_tx.send(Err(format!("waveInStart failed ({rc})")));
                return;
            }

            crate::tui::logs::emit(
                "stt_mic",
                &format!(
                    "started Windows WinMM capture | format=pcm_s16le | rate=16000Hz | ch=1 | buffers={NUM_BUFFERS}x{BUF_BYTES}B (100ms)"
                ),
            );
            let _ = ready_tx.send(Ok(()));

            while !stop_worker.load(Ordering::Relaxed) {
                let wait = WaitForSingleObject(event, 100);
                if wait != WAIT_OBJECT_0 {
                    continue;
                }
                for (idx, hdr) in headers.iter_mut().enumerate() {
                    if (hdr.dw_flags & WHDR_DONE) != 0 {
                        let n = (hdr.dw_bytes_recorded as usize).min(BUF_BYTES);
                        if n > 0 && !stop_worker.load(Ordering::Relaxed) {
                            let _ = tx.try_send(storage[idx][..n].to_vec());
                        }
                        if !stop_worker.load(Ordering::Relaxed) {
                            hdr.dw_bytes_recorded = 0;
                            let _ = waveInAddBuffer(hwi, hdr.as_mut(), hdr_size);
                        }
                    }
                }
            }

            let _ = waveInReset(hwi);
            for h in &mut headers {
                let _ = waveInUnprepareHeader(hwi, h.as_mut(), hdr_size);
            }
            let _ = waveInClose(hwi);
            let _ = CloseHandle(event);
            crate::tui::logs::emit("stt_mic", "stopped Windows WinMM capture");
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

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn start_platform(_stop: Arc<AtomicBool>, _tx: mpsc::Sender<Vec<u8>>) -> Result<MicCapture, String> {
    Err("live terminal microphone capture is currently supported on macOS, Linux, and Windows; use the browser Mic button (`lma s -st auto`) or `lma t` on this platform".into())
}
