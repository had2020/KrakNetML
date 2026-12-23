use crate::shared_prng::{splitmix64, xorshift64};
use std::alloc::{Layout, alloc, handle_alloc_error};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Result, Write};
use std::mem::{MaybeUninit, size_of};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::OnceLock;

pub const FP_SHIFT: u32 = 16;
pub const FP_ONE: i32 = 1 << FP_SHIFT;
pub const CLAMP_MAX: i32 = FP_ONE + (FP_ONE >> 1);
pub const CLAMP_MIN: i32 = -CLAMP_MAX;

#[repr(C, align(64))]
pub struct ForwardLayer<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize> {
    pub weights: [[u64; IN_CHUNKS]; OUT_NEURONS],
    pub thresholds: [u32; OUT_NEURONS],
}

#[repr(C, align(64))]
pub struct TrainState<const IN_CHUNKS: usize, const OUT_NEURONS: usize> {
    pub shadow_weights: [[[i32; 64]; IN_CHUNKS]; OUT_NEURONS],
    pub shadow_thresholds: [i32; OUT_NEURONS],
}

pub struct BinarizedLayer<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
{
    pub fwd: ForwardLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>,
    pub train: Box<TrainState<IN_CHUNKS, OUT_NEURONS>>,
}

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

impl<const IN_CHUNKS: usize, const OUT_NEURONS: usize, const OUT_CHUNKS: usize>
    BinarizedLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>
{
    pub fn new(seed: &mut u64) -> Self {
        const {
            assert!(
                OUT_NEURONS == OUT_CHUNKS * 64,
                "OUT_NEURONS must equal OUT_CHUNKS * 64"
            )
        };

        let mut weights = [[0u64; IN_CHUNKS]; OUT_NEURONS];
        let mut shadow_weights = vec![[[0i32; 64]; IN_CHUNKS]; OUT_NEURONS];

        for n in 0..OUT_NEURONS {
            for c in 0..IN_CHUNKS {
                let mask = splitmix64(seed);
                weights[n][c] = mask;
                for b in 0..64 {
                    let bit = ((mask >> b) & 1) as i32;
                    shadow_weights[n][c][b] = ((bit << 1) - 1) * FP_ONE;
                }
            }
        }

        let init_thresh_int = (IN_CHUNKS * 32) as u32;
        let init_thresh_fp = (init_thresh_int as i32) << FP_SHIFT;

        let boxed_shadows: Box<[[[i32; 64]; IN_CHUNKS]; OUT_NEURONS]> =
            shadow_weights.into_boxed_slice().try_into().unwrap();

        Self {
            fwd: ForwardLayer {
                weights,
                thresholds: [init_thresh_int; OUT_NEURONS],
            },
            train: Box::new(TrainState {
                shadow_weights: *boxed_shadows,
                shadow_thresholds: [init_thresh_fp; OUT_NEURONS],
            }),
        }
    }

    #[inline(always)]
    pub fn forward(&self, inputs: &[u64; IN_CHUNKS], outputs: &mut [u64; OUT_CHUNKS]) {
        for out_c in 0..OUT_CHUNKS {
            let mut packed_out = 0u64;
            let base_n = out_c * 64;

            for bit in 0..64 {
                let n = base_n + bit;
                let w = &self.fwd.weights[n];

                let mut acc0 = 0u32;
                let mut acc1 = 0u32;
                let mut acc2 = 0u32;
                let mut acc3 = 0u32;

                let mut c = 0;
                while c + 4 <= IN_CHUNKS {
                    acc0 += (!(inputs[c] ^ w[c])).count_ones();
                    acc1 += (!(inputs[c + 1] ^ w[c + 1])).count_ones();
                    acc2 += (!(inputs[c + 2] ^ w[c + 2])).count_ones();
                    acc3 += (!(inputs[c + 3] ^ w[c + 3])).count_ones();
                    c += 4;
                }
                while c < IN_CHUNKS {
                    acc0 += (!(inputs[c] ^ w[c])).count_ones();
                    c += 1;
                }

                let popcnt = (acc0 + acc1) + (acc2 + acc3);
                let fired = (popcnt >= self.fwd.thresholds[n]) as u64;
                packed_out |= fired << bit;
            }
            outputs[out_c] = packed_out;
        }
    }

    pub fn backward_ste(
        &mut self,
        inputs: &[u64; IN_CHUNKS],
        output_errors: &[i32; OUT_NEURONS],
        mut prev_layer_errors: Option<&mut [i32]>,
        learning_rate_fp: i32,
    ) {
        if let Some(ref mut errs) = prev_layer_errors {
            errs.fill(0);
        }

        let max_thresh_fp = ((IN_CHUNKS * 64) as i32) << FP_SHIFT;

        for n in 0..OUT_NEURONS {
            let error_fp = output_errors[n];
            if error_fp == 0 {
                continue;
            }

            let delta = ((error_fp as i64 * learning_rate_fp as i64) >> FP_SHIFT) as i32;

            let new_t = self.train.shadow_thresholds[n]
                .saturating_sub(delta)
                .clamp(0, max_thresh_fp);
            self.train.shadow_thresholds[n] = new_t;
            self.fwd.thresholds[n] = (new_t >> FP_SHIFT) as u32;

            for c in 0..IN_CHUNKS {
                let in_chunk = inputs[c];
                let fwd_mask = self.fwd.weights[n][c];
                let shadows = &mut self.train.shadow_weights[n][c];
                let mut new_mask = 0u64;

                for b in 0..64 {
                    if let Some(ref mut prev_errs) = prev_layer_errors {
                        let w_dir = (((fwd_mask >> b) & 1) as i32 * 2) - 1;
                        let target_idx = c * 64 + b;
                        prev_errs[target_idx] =
                            prev_errs[target_idx].saturating_add(error_fp.saturating_mul(w_dir));
                    }

                    let in_dir = (((in_chunk >> b) & 1) as i32 * 2) - 1;
                    let updated = shadows[b]
                        .saturating_add(delta.saturating_mul(in_dir))
                        .clamp(CLAMP_MIN, CLAMP_MAX);
                    shadows[b] = updated;

                    let bit_val = ((updated >> 31) + 1) as u64;
                    new_mask |= bit_val << b;
                }
                self.fwd.weights[n][c] = new_mask;
            }
        }
    }

    #[inline(always)]
    pub fn mutate(&mut self, prng: u64, chips_saved: u8, chips_lost: u8) {
        let mutation_rate = chips_saved.saturating_sub(chips_lost);
        if mutation_rate == 0 {
            return;
        }

        let and_passes = (mutation_rate.leading_zeros() + 2).min(10);

        let mut seed = prng | 1;
        let mut s0 = splitmix64(&mut seed) | 1;
        let mut s1 = splitmix64(&mut seed) | 1;
        let mut s2 = splitmix64(&mut seed) | 1;
        let mut s3 = splitmix64(&mut seed) | 1;

        let max_thresh = (IN_CHUNKS * 64) as i32;
        let thresh_prob_mask = (1u64 << and_passes) - 1;

        for n in 0..OUT_NEURONS {
            let w = &mut self.fwd.weights[n];
            let mut c = 0;

            while c + 4 <= IN_CHUNKS {
                let mut m0 = !0u64;
                let mut m1 = !0u64;
                let mut m2 = !0u64;
                let mut m3 = !0u64;

                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    s1 = xorshift64(s1);
                    s2 = xorshift64(s2);
                    s3 = xorshift64(s3);
                    m0 &= s0;
                    m1 &= s1;
                    m2 &= s2;
                    m3 &= s3;
                }

                w[c] ^= m0;
                w[c + 1] ^= m1;
                w[c + 2] ^= m2;
                w[c + 3] ^= m3;
                c += 4;
            }

            // remainder chunks
            while c < IN_CHUNKS {
                let mut m0 = !0u64;
                for _ in 0..and_passes {
                    s0 = xorshift64(s0);
                    m0 &= s0;
                }
                w[c] ^= m0;
                c += 1;
            }

            s0 = xorshift64(s0);
            let do_mut = ((s0 & thresh_prob_mask) == 0) as i32;
            let dir = (((s0 >> 63) as i32) << 1) - 1;
            let delta = dir * do_mut;

            let new_t = (self.fwd.thresholds[n] as i32 + delta).clamp(0, max_thresh);
            self.fwd.thresholds[n] = new_t as u32;
        }
    }

    #[inline]
    pub fn duplicate(&self) -> Self {
        let layout = Layout::new::<TrainState<IN_CHUNKS, OUT_NEURONS>>();
        let raw_train = unsafe { alloc(layout) as *mut TrainState<IN_CHUNKS, OUT_NEURONS> };
        if raw_train.is_null() {
            handle_alloc_error(layout);
        }

        let mut fwd_uninit =
            MaybeUninit::<ForwardLayer<IN_CHUNKS, OUT_NEURONS, OUT_CHUNKS>>::uninit();

        unsafe {
            ptr::copy_nonoverlapping(&self.fwd as *const _, fwd_uninit.as_mut_ptr(), 1);

            ptr::copy_nonoverlapping(&*self.train as *const _, raw_train, 1);

            Self {
                fwd: fwd_uninit.assume_init(),
                train: Box::from_raw(raw_train),
            }
        }
    }
}

/*
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NueralNet {
    // in: [5 chunks 320 bits] -> out: [8 chunks 512 neurons]
    pub l0: BinarizedLayer<5, 512, 8>,
    // in: [8 chunks 512 bits] -> out: [8 chunks 512 neurons]
    pub l1: BinarizedLayer<8, 512, 8>,
    // in: [8 chunks 512 bits] -> out: [4 chunks 256 neurons]
    pub l2: BinarizedLayer<8, 256, 4>,
    // in: [4 chunks 256 bits] -> out: [1 chunk  64 neurons]
    pub l3: BinarizedLayer<4, 64, 1>,
}

impl NueralNet {
    pub fn new(mut seed: u64) -> Self {
        Self {
            l0: BinarizedLayer::new(&mut seed),
            l1: BinarizedLayer::new(&mut seed),
            l2: BinarizedLayer::new(&mut seed),
            l3: BinarizedLayer::new(&mut seed),
        }
    }

    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        save_to_file(path, self)
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Box<Self>> {
        load_from_file(path)
    }

    pub fn send_tcp(&self, addr: &str) -> std::io::Result<()> {
        send_over_tcp(addr, self)
    }

    pub fn recv_tcp(bind_addr: &str) -> std::io::Result<Box<Self>> {
        recv_over_tcp(bind_addr)
    }
}

// https://www.cardplayer.com/rules-of-poker/how-to-play-poker/games/texas-holdem
#[inline(always)]
fn select_winner(player: NueralNet, enemy: NueralNet) -> NueralNet {
    // both should come from the candinate pool
    let mut player_net = player;
    let mut player_rating = 0_u32;
    let mut enemy_net = enemy;
    let mut enemy_rating = 0_u32;

    let mut h0 = [0u64; 8];
    let mut h1 = [0u64; 8];
    let mut h2 = [0u64; 4];
    let mut out = [0u64; 1];

    let training_epochs: usize = 4096;
    for _ in 0..training_epochs {
        let mut prng_state: u64 = random();

        let pre_seed: u64 = splitmix64(&mut prng_state);
        let seed: usize = ((pre_seed & 0b1111_1).saturating_sub(12)) as usize;

        // Other player hole cards
        let enemy_hole0: u16 = DECK[seed ^ 7];
        let enemy_hole1: u16 = DECK[seed ^ 32];
        let mut enemy_chips: u8 = 0b1111_1111;
        let mut enemy_pot: u8 = 0;

        // Game view
        let flop0: u16 = DECK[seed ^ 22];
        let flop1: u16 = DECK[seed ^ 27];
        let flop2: u16 = DECK[seed ^ 12];

        let turn: u16 = DECK[seed ^ 4];
        let river: u16 = DECK[seed ^ 30];

        let hole0: u16 = DECK[seed ^ 17];
        let hole1: u16 = DECK[seed ^ 2];
        let mut player_chips: u8 = 0b1111_1111;
        let mut player_pot: u8 = 0;

        // Deal Stage & Preflop

        // enemy
        let inputs: [u64; 5] = [
            enemy_pot as u64 | ((enemy_chips as u64) << 16),
            player_pot as u64 | ((player_chips as u64) << 16),
            /*
            flop0 as u64
                | ((flop1 as u64) << 16)
                | ((flop2 as u64) << 32)
                | ((RoundStage::Deal as u64) << 48),
            */
            0,
            enemy_hole0 as u64 | ((enemy_hole1 as u64) << 16), //| ((player_rank as u64) << 32),
            //turn as u64 | ((river as u64) << 16),  // attention mask
            0,
        ];

        enemy_net.l0.forward(&inputs, &mut h0);
        enemy_net.l1.forward(&h0, &mut h1);

        // residual skip connection
        for i in 0..8 {
            h1[i] ^= h0[i];
        }

        enemy_net.l2.forward(&h1, &mut h2);
        enemy_net.l3.forward(&h2, &mut out);

        let enmey_output: u64 = out[0];
 */
