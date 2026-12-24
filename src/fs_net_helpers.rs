use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Result, Write};
use std::mem::{MaybeUninit, size_of};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::slice;
use std::sync::OnceLock;

#[inline]
unsafe fn as_bytes<T>(val: &T) -> &[u8] {
    unsafe { slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

#[inline]
unsafe fn as_bytes_mut<T>(val: &mut MaybeUninit<T>) -> &mut [u8] {
    unsafe { slice::from_raw_parts_mut(val.as_mut_ptr() as *mut u8, size_of::<T>()) }
}

pub fn save_to_file<P: AsRef<Path>, T>(path: P, data: &T) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    writer.write_all(unsafe { as_bytes(data) })?;
    writer.flush()
}

pub fn load_from_file<P: AsRef<Path>, T>(path: P) -> Result<Box<T>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut uninit = Box::<T>::new_uninit();
    reader.read_exact(unsafe { as_bytes_mut(&mut uninit) })?;
    Ok(unsafe { uninit.assume_init() })
}

pub fn send_over_tcp<T>(addr: &str, data: &T) -> Result<()> {
    let stream = TcpStream::connect(addr)?;
    stream.set_nodelay(true)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, stream);
    writer.write_all(unsafe { as_bytes(data) })?;
    writer.flush()
}

static LISTENER: OnceLock<TcpListener> = OnceLock::new();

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
