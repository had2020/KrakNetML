#![no_std]
#![no_main]

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr::write_volatile;
use cortex_m_rt::entry;
use krak_net_ml::binary_ml::*;
use krak_net_ml::*;

#[repr(C, align(64))]
pub struct AlignedBytes<const N: usize>(pub [u8; N]);

pub static MODEL_BYTES: AlignedBytes<{ include_bytes!("xor_model_ex.bin").len() }> =
    AlignedBytes(*include_bytes!("xor_model_ex.bin"));

pub static mut LAST_OUTPUT: u64 = 0;

#[repr(C, align(64))]
struct NueralNet {
    l0: BinarizedLayer<2, 256, 4>,
    l1: BinarizedLayer<4, 128, 2>,
    l2: BinarizedLayer<2, 64, 1>,
}

impl NueralNet {
    #[inline(always)]
    fn full_forward(&self, inputs: [u64; 2]) -> u64 {
        let mut hidden0: [u64; 4] = [0; 4];
        let mut hidden1: [u64; 2] = [0; 2];
        let mut output: [u64; 1] = [0; 1];
        self.l0.forward(&inputs, &mut hidden0);
        self.l1.forward(&hidden0, &mut hidden1);
        self.l2.forward(&hidden1, &mut output);
        output[0]
    }
}

#[inline(always)]
unsafe fn load_model_ref(bytes: &[u8]) -> &'static NueralNet {
    assert_eq!(bytes.len(), core::mem::size_of::<NueralNet>());
    assert_eq!(
        (bytes.as_ptr() as usize) % core::mem::align_of::<NueralNet>(),
        0
    );
    unsafe { &*(bytes.as_ptr() as *const NueralNet) }
}

/// ARM semihosting SYS_EXIT (0x18).
fn qemu_exit(success: bool) -> ! {
    // 0x20026 = ADP_Stopped_ApplicationExit (clean exit)
    // 0x20024 = ADP_Stopped_RunTimeErrorUnknown (error exit)
    let reason: u32 = if success { 0x20026 } else { 0x20024 };
    let block: [u32; 2] = [reason, 0];
    unsafe {
        asm!(
            "bkpt #0xab",
            in("r0") 0x18u32, // SYS_EXIT
            in("r1") block.as_ptr(),
            options(nostack)
        );
    }
    loop {}
}

fn qemu_print(s: &str) {
    unsafe {
        asm!(
            "bkpt #0xab",
            in("r0") 0x04u32,// SYS_WRITE0
            in("r1") s.as_ptr(),
            options(nostack)
        );
    }
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    qemu_print("PANIC: model failed or panicked!\n\0");
    qemu_exit(false);
}

fn qemu_print_u64_bin(val: u64) {
    let mut buf = [0u8; 68];
    buf[0] = b'0';
    buf[1] = b'b';
    for i in 0..64 {
        let bit = (val >> (63 - i)) & 1;
        buf[2 + i] = b'0' + (bit as u8);
    }
    buf[66] = b'\n';
    buf[67] = 0;

    unsafe {
        asm!(
            "bkpt #0xab",
            in("r0") 0x04u32,// SYS_WRITE0
            in("r1") buf.as_ptr(),
            options(nostack)
        );
    }
}

#[entry]
fn main() -> ! {
    let model = unsafe { load_model_ref(&MODEL_BYTES.0) };

    let input: [u64; 2] = [0b1010_0101, 0b0000_1111];
    let out: u64 = model.full_forward(input);

    unsafe {
        write_volatile(core::ptr::addr_of_mut!(LAST_OUTPUT), out);
    }

    assert_ne!(out, 0, "output was zero");

    let out: u64 = model.full_forward(input);
    qemu_print("out = \0");
    qemu_print_u64_bin(out);

    qemu_print("OK: no_std model ran!\n\0");
    qemu_exit(true);
}
