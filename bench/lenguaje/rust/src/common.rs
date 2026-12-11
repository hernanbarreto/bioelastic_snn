//! Común: hash por contador, checksum, interfaz y construcción canónica (igual a ref_numpy.py).

pub const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(GOLD);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
#[inline(always)]
pub fn hsh(seed: u64, stream: u64, a: u64, b: u64) -> u64 {
    mix64(mix64(mix64(seed ^ stream.wrapping_mul(GOLD)) ^ a) ^ b)
}
#[inline(always)]
pub fn unif32(x: u64) -> f32 {
    (x >> 40) as f32 * (1.0f32 / 16_777_216.0)
}
#[inline(always)]
pub fn unif64(x: u64) -> f64 {
    (x >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

pub trait Bits: Copy {
    fn bits(self) -> u64;
}
impl Bits for f32 { fn bits(self) -> u64 { self.to_bits() as u64 } }
impl Bits for f64 { fn bits(self) -> u64 { self.to_bits() } }
impl Bits for u32 { fn bits(self) -> u64 { self as u64 } }
impl Bits for i32 { fn bits(self) -> u64 { self as u32 as u64 } }
impl Bits for u8 { fn bits(self) -> u64 { self as u64 } }
impl Bits for i8 { fn bits(self) -> u64 { self as u8 as u64 } }

#[derive(Default)]
pub struct Checksum {
    pub total: u64,
    pub parts: Vec<u64>,
}
impl Checksum {
    pub fn add<T: Bits>(&mut self, v: &[T]) {
        let mut s = 0u64;
        for (i, x) in v.iter().enumerate() {
            let i = i as u64;
            s = s.wrapping_add((x.bits() ^ i.wrapping_mul(GOLD)).wrapping_mul(2 * i + 1));
        }
        self.parts.push(s);
        self.total = mix64(self.total ^ s);
    }
}

pub trait Kernel {
    fn run(&mut self, steps: usize);
    fn state(&self, c: &mut Checksum);
    fn syn(&self) -> u64;
}

pub mod pa {
    pub const DM: f32 = 0.9375;
    pub const DP: f32 = 0.875;
    pub const DA: f32 = 0.875;
    pub const DE: f32 = 0.96875;
    pub const DTH: f32 = 0.984375;
    pub const THR_INC: f32 = 0.0625;
    pub const REFR: i32 = 2;
    pub const ALPHA: f32 = 1.0;
    pub const C: f32 = 2.0;
    pub const PB: f32 = 0.25;
    pub const LAM: f32 = 0.0;
    pub const LPB: f32 = -1.0;
    pub const EMAX: f32 = 0.125;
    pub const RATE_IN: f32 = 0.0625;
    pub const ETA: f32 = 0.00390625;
    pub const ETA_PV: f32 = 0.0078125;
    pub const ETA_IP: f32 = 0.0001220703125;
    pub const ETA_S: f32 = 0.0009765625;
    pub const RHO: f32 = 0.03125;
    pub const PV_GAIN: f32 = 1.0;
    pub const WMAX: f32 = 1.0;
    pub const BIAS0: f32 = 0.015625;
}
pub mod pb {
    pub const DP: f32 = 0.875;
    pub const DE: f32 = 0.9375;
    pub const PPRE: f32 = 0.03125;
    pub const ETA: f32 = 0.0009765625;
    pub const WMAX: f32 = 1.0;
}
pub mod pc {
    pub const KS: usize = 16;
    pub const NE: usize = 256;
    pub const NOBS: usize = 70;
    pub const UNIT: [f64; 6] = [0.08, 0.0, 0.04, 0.0, 0.0, 0.0];
}

pub fn fanin_ptr(seed: u64, stream: u64, n: usize, k: usize) -> Vec<u32> {
    let half = (k / 2) as u64;
    let mut ptr = vec![0u32; n + 1];
    for i in 0..n {
        ptr[i + 1] = ptr[i] + (half + hsh(seed, stream, i as u64, 0) % (half + 1)) as u32;
    }
    ptr
}

pub struct NetA {
    pub n: usize,
    pub nin: usize,
    pub ka: usize,
    pub s: usize,
    pub row_ptr: Vec<u32>,
    pub pre: Vec<u32>,
    pub w: Vec<f32>,
    pub out_ptr: Vec<u32>,
    pub out_post: Vec<u32>,
    pub out_sid: Vec<u32>,
    pub aout_post: Vec<u32>,
    pub ya: Vec<f32>,
    pub pin: Vec<f32>,
}

pub fn build_a(n: usize, k: usize, seed: u64) -> NetA {
    let nin = n;
    let ka = (k / 8).max(1);
    let row_ptr = fanin_ptr(seed, 5, n, k);
    let s = row_ptr[n] as usize;
    let w0 = 8.0f32 / k as f32;
    let pre: Vec<u32> = (0..s).map(|x| (hsh(seed, 6, x as u64, 0) % nin as u64) as u32).collect();
    let w: Vec<f32> = (0..s).map(|x| (unif32(hsh(seed, 3, x as u64, 0)) - 0.25) * w0).collect();
    let mut out_ptr = vec![0u32; nin + 1];
    for &p in &pre {
        out_ptr[p as usize + 1] += 1;
    }
    for j in 0..nin {
        out_ptr[j + 1] += out_ptr[j];
    }
    let mut fill = out_ptr[..nin].to_vec();
    let mut out_post = vec![0u32; s];
    let mut out_sid = vec![0u32; s];
    for i in 0..n {
        for x in row_ptr[i] as usize..row_ptr[i + 1] as usize {
            let p = &mut fill[pre[x] as usize];
            out_post[*p as usize] = i as u32;
            out_sid[*p as usize] = x as u32;
            *p += 1;
        }
    }
    let na = n * ka;
    let mut aout_post: Vec<u32> = (0..na).map(|x| (hsh(seed, 7, x as u64, 0) % n as u64) as u32).collect();
    let mut ya: Vec<f32> = (0..na).map(|x| (unif32(hsh(seed, 8, x as u64, 0)) - 0.5) * 0.5).collect();
    for (p, y) in aout_post.chunks_mut(ka).zip(ya.chunks_mut(ka)) {
        for i in 1..ka {
            let (kp, ky) = (p[i], y[i]);
            let mut j = i;
            while j > 0 && p[j - 1] > kp {
                p[j] = p[j - 1];
                y[j] = y[j - 1];
                j -= 1;
            }
            p[j] = kp;
            y[j] = ky;
        }
    }
    let pin = (0..nin).map(|j| pa::RATE_IN * unif32(hsh(seed, 4, j as u64, 0))).collect();
    NetA { n, nin, ka, s, row_ptr, pre, w, out_ptr, out_post, out_sid, aout_post, ya, pin }
}

pub struct NetB {
    pub n: usize,
    pub s: usize,
    pub row_ptr: Vec<u32>,
    pub col: Vec<u32>,
    pub w: Vec<f32>,
}

pub fn build_b(n: usize, k: usize, seed: u64) -> NetB {
    let row_ptr = fanin_ptr(seed, 15, n, k);
    let s = row_ptr[n] as usize;
    let col = (0..s).map(|x| (hsh(seed, 16, x as u64, 0) % n as u64) as u32).collect();
    let w = (0..s).map(|x| (unif32(hsh(seed, 17, x as u64, 0)) - 0.5) * 0.125).collect();
    NetB { n, s, row_ptr, col, w }
}
