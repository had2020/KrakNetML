//! File I/O and network transport helpers for model persistence.
//!
//! Provides functions for saving/loading neural network layers and sending
//! binary data over TCP. Uses `BufReader` and `BufWriter` with 64KB buffers
//! for efficient serialization.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Result, Write};
use std::mem::{MaybeUninit, size_of};
use std::net::{IpAddr, UdpSocket};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::slice;
use std::sync::OnceLock;

#[inline]
/// Converts a reference to a byte slice for binary serialization.
///
/// Uses `from_raw_parts` to create a byte slice from the raw bytes of any type `T`.
/// This is the reverse of `from_raw_parts_mut` and is safe when `T` is `Sized`.
unsafe fn as_bytes<T>(val: &T) -> &[u8] {
    unsafe { slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

#[inline]
/// Converts a `MaybeUninit<T>` reference to a mutable byte slice for binary serialization.
///
/// Used before writing into uninitialized memory for load operations.
unsafe fn as_bytes_mut<T>(val: &mut MaybeUninit<T>) -> &mut [u8] {
    unsafe { slice::from_raw_parts_mut(val.as_mut_ptr() as *mut u8, size_of::<T>()) }
}

/// Saves a serializable value to a file.
///
/// Serializes `data` via its raw bytes and writes it to the file at `path`.
/// Uses a 64KB buffered writer for performance.
///
/// # Arguments
/// - `path`: file path to write to.
/// - `data`: data to serialize (must be `Sized` and have a stable binary representation).
pub fn save_to_file<P: AsRef<Path>, T>(path: P, data: &T) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    writer.write_all(unsafe { as_bytes(data) })?;
    writer.flush()
}

/// Loads a value from a file by reading its binary representation.
///
/// Reads exactly `size_of::<T>()` bytes from the file at `path` and returns them
/// wrapped in a `Box<T>`. Uses `MaybeUninit` to avoid initializing memory before write.
///
/// # Arguments
/// - `path`: file path to read from.
///
/// # Returns
/// A `Box<T>` containing the loaded value, or an error if the file cannot be read
/// or contains insufficient data.
pub fn load_from_file<P: AsRef<Path>, T>(path: P) -> Result<Box<T>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut uninit = Box::<T>::new_uninit();
    reader.read_exact(unsafe { as_bytes_mut(&mut uninit) })?;
    Ok(unsafe { uninit.assume_init() })
}

/// Sends a binary value over TCP to the given address.
///
/// Connects to `addr`, disables Nagle's algorithm (`set_nodelay`), and writes
/// the raw bytes of `data` to the stream using a 64KB buffer.
///
/// # Arguments
/// - `addr`: TCP address to connect to (e.g., `"127.0.0.1:8080"`).
/// - `data`: data to serialize and send.
pub fn send_over_tcp<T>(addr: &str, data: &T) -> Result<()> {
    let stream = TcpStream::connect(addr)?;
    stream.set_nodelay(true)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, stream);
    writer.write_all(unsafe { as_bytes(data) })?;
    writer.flush()
}

static LISTENER: OnceLock<TcpListener> = OnceLock::new();

/// Receives a binary value over TCP by listening on the given address.
///
/// Uses a `OnceLock` to share a single TCP listener across calls. Accepts a connection,
/// reads exactly `size_of::<T>()` bytes, and returns them wrapped in a `Box<T>`.
///
/// # Arguments
/// - `bind_addr`: address to bind and listen on (e.g., `"0.0.0.0:8080"`).
///
/// # Returns
/// A `Box<T>` containing the received data, or an error if the connection fails.
/// Note that this function reuses the same listener, so only one receive can be active
/// at a time.
pub fn recv_over_tcp<T>(bind_addr: &str) -> Result<Box<T>> {
    let listener = match LISTENER.get() {
        Some(l) => l,
        None => {
            let bound = TcpListener::bind(bind_addr)?;
            LISTENER.get_or_init(|| bound)
        }
    };

    let (mut stream, _peer) = listener.accept()?;
    let mut uninit = Box::<T>::new_uninit();
    let bytes = unsafe { as_bytes_mut(&mut uninit) };
    stream.read_exact(bytes)?;

    Ok(unsafe { uninit.assume_init() })
}

pub fn get_lan_ip() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    socket.local_addr().ok().map(|addr| addr.ip())
}
