//! The chunked gated delta rule on the CubeCL backend, in CubeCL kernels. From bf16 and f16 inputs
//! with `Dk` and `Dv` of 32, 64 or 128, on devices with the tensor cores' `mma` and `ldmatrix` and
//! what [`tc_requirements`] lists, the kernels of [`tc`] run, their products on tensor cores;
//! on a device without those whose 16 x 16 x 16 product has RDNA4's register layout, with what
//! [`wmma_requirements`] lists, the kernels of [`wmma`] (forward) and [`wmma_bwd`] (backward),
//! which compute what [`tc`]'s do on those products; otherwise, for heads up to
//! [`MAX_KERNEL_HEAD_DIM`] wide (queries and keys wider than 128 in the kernels of [`wide`]), on
//! devices with what [`requirements`] lists, the f32
//! kernels below, all in f32 without tensor cores; elsewhere the reference. The sets share the
//! layout and the per-chunk quantities described here. Notation as in `reference.rs`.
//!
//! The per-chunk kernels run one cube per chunk of each head, `cube = (b H + h) N + c`. Batch
//! element `b` is a sequence of `T` tokens in `N = ceil(T / 64)` chunks. Packed sequences (`B =
//! 1`) are laid out first by [`plan_kernel`]: sequence `s` takes chunks `offsets[s]..offsets[s +
//! 1]`, starting at its first token, and `N` is the most chunks the sequences can need; chunk `c`
//! reads its first token and its count of tokens from the plan (none past the last chunk, whose
//! cubes return at once). The state passes run one cube per sequence, head and block of state
//! columns, over the sequence's chunks.
//!
//! Forward: [`prep_kernel`] per chunk (`G`, `A`, `T = (I + A)^-1`, `W`, `U`, `kt` from the raw
//! inputs, normalising keys when asked); [`state_forward_kernel`] passes the state from chunk to
//! chunk; [`output_kernel`] per chunk. Backward: the first two again, then [`dvlocal_kernel`] per
//! chunk (`P^T dO`, `gamma Q`), [`state_backward_kernel`] (the state's gradient, chunk to chunk),
//! and per chunk [`dvb_kernel`] (`dV_b = T^T dV'` and the values' gradient), [`dstate_kernel`] (the
//! products with the state and its gradient), [`dattn_kernel`] (through `P`), [`dwy_kernel`]
//! (through `A`), [`combine_kernel`] (the sums, the gate's reverse cumulative sum within each
//! chunk, the l2norm's backward).
//!
//! Two identities keep the backward short: `T^T dW = -(T^T dV') S^T`, so `dKbg` comes from `dV_b`
//! and the state like the other products with it; and `T^T dT T^T = dV_b U^T + dKbg W^T`, so
//! `dA` needs no product with `T`.
//!
//! The per-chunk kernels run one cube of 256 threads per chunk of each batch element and head;
//! thread `(ty, tx)` forms rows `ty + 16 a` and columns `tx + 16 b` of each product from operands
//! staged in shared memory, rows padded against bank conflicts. The state passes run one cube per
//! batch element, head and block of 32 state columns.

use super::reference::{self, CHUNK};
use super::{ChunkGatedDeltaBackend, MAX_KERNEL_HEAD_DIM, probe};
use crate::cube::Requirements;
use crate::gated_delta::Sequences;
use burn::backend::TensorMetadata;
use burn::backend::cubecl::{dtype_to_elem_type, dtype_to_storage_type};
use burn::backend::ops::FloatTensorOps;
use burn::backend::tensor::FloatTensor;
use burn::tensor::{DType, Shape, Slice};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use cubecl::client::Client;
use cubecl::ir::features::MmaConfig;
use cubecl::ir::{DeviceProperties, ElemType, FloatKind};
use cubecl::prelude::*;
use std::sync::atomic::Ordering;

mod tc;
mod wide;
mod wmma;
mod wmma_bwd;

/// Launches `$narrow`, or `$wide` when `$is_wide` (heads wider than [`wide::HALF`]), with the
/// same arguments.
macro_rules! launch_either {
    ($is_wide:expr, $narrow:expr, $wide:expr, $($arg:expr),+ $(,)?) => {
        if $is_wide {
            $wide($($arg),+)
        } else {
            $narrow($($arg),+)
        }
    };
}

/// Columns of the state (of `Dv`) one cube carries through the state passing.
const BV: usize = 32;
/// Threads per cube, in every kernel here.
const THREADS: u32 = 256;

type V4 = Vector<f32, Const<4>>;
type V2 = Vector<f32, Const<2>>;

/// The chunks of `S` packed sequences, from their boundaries `cu_seqlens` `[S + 1]` over `T`
/// tokens: sequence `s`, `len` tokens long, takes `ceil(len / 64)` chunks of its own, the last
/// one shorter, numbered in order of the sequences. Writes `offsets[s]`, the number of sequence
/// `s`'s first chunk (`offsets[S]` the count of chunks), and for each chunk `c` up to
/// `max_chunks` its first token `plan[2 c]` and its count of tokens `plan[2 c + 1]`, zero past
/// the last chunk. One cube of 256 units, the sequences 256 at a time with a scan over each
/// group's chunk counts. Every offset is clamped to `[0, T]` and every chunk number below
/// `max_chunks`, so that malformed boundaries cannot send a later kernel out of its tensors. The
/// offsets are compared in i32, which every device computes with (OpenGL has no i64): `T` is at
/// most `i32::MAX` (`kernels_take`), and a boundary outside it is clamped whatever its cast gives.
#[cube(launch)]
fn plan_kernel<I: Numeric>(
    cu_seqlens: &Tensor<I>,
    offsets: &mut Tensor<u32>,
    plan: &mut Tensor<u32>,
    sequences: u32,
    tokens: u32,
    max_chunks: u32,
    #[define(I)] _dtype: ElemType,
) {
    let tid = UNIT_POS_X as usize;
    let seqs = sequences as usize;
    let t_len = i32::cast_from(tokens);
    let cap = max_chunks as usize;
    let mut scan = Shared::<[u32]>::new_slice(256usize);
    let mut total = 0usize;
    for group in 0..seqs.div_ceil(256usize) {
        let s = group * 256usize + tid;
        let mut start = 0usize;
        let mut len = 0usize;
        if s < seqs {
            let mut a = i32::cast_from(cu_seqlens[s]);
            let mut e = i32::cast_from(cu_seqlens[s + 1usize]);
            a = clamp(a, 0, t_len);
            e = clamp(e, 0, t_len);
            start = usize::cast_from(a);
            if e > a {
                len = usize::cast_from(e - a);
            }
        }
        let n = len.div_ceil(64usize);
        scan[tid] = n as u32;
        sync_cube();
        // Inclusive scan of the group's counts.
        let mut step = 1usize;
        while step < 256usize {
            let mut x = scan[tid];
            if tid >= step {
                x += scan[tid - step];
            }
            sync_cube();
            scan[tid] = x;
            sync_cube();
            step *= 2usize;
        }
        let first = total + scan[tid] as usize - n;
        if s < seqs {
            let mut at = first;
            if at > cap {
                at = cap;
            }
            offsets[s] = at as u32;
            for j in 0..n {
                let c = first + j;
                if c < cap {
                    let mut count = len - 64usize * j;
                    if count > 64usize {
                        count = 64usize;
                    }
                    plan[2usize * c] = (start + 64usize * j) as u32;
                    plan[2usize * c + 1usize] = count as u32;
                }
            }
        }
        total += scan[255usize] as usize;
        sync_cube();
    }
    if tid == 0usize {
        let mut at = total;
        if at > cap {
            at = cap;
        }
        offsets[seqs] = at as u32;
    }
    let mut c = total + tid;
    while c < cap {
        plan[2usize * c] = 0u32;
        plan[2usize * c + 1usize] = 0u32;
        c += 256usize;
    }
}

/// `x` within `[lo, hi]`.
#[cube]
fn clamp(x: i32, lo: i32, hi: i32) -> i32 {
    let mut y = x;
    if y < lo {
        y = lo;
    }
    if y > hi {
        y = hi;
    }
    y
}

/// The first token of chunk `c` of batch element `b` (a row of the `[B T, H, D]` inputs) and its
/// count of tokens: one of the `ceil(T / 64)` chunks of the batch element, or, `packed`, as
/// [`plan_kernel`] laid them out.
#[cube]
fn chunk_tokens(
    plan: &Tensor<u32>,
    b: usize,
    c: usize,
    t_len: usize,
    #[comptime] packed: bool,
) -> (usize, usize) {
    // Unpacked; past the last chunk of `T` tokens (packed) this wraps, and is replaced below.
    let mut first = b * t_len + c * 64usize;
    let mut count = t_len - c * 64usize;
    if count > 64usize {
        count = 64usize;
    }
    if packed {
        first = plan[2usize * c] as usize;
        count = plan[2usize * c + 1usize] as usize;
    }
    (first, count)
}

/// The chunks a state passing cube `y` (`CUBE_POS_Y`) walks: the number of its first chunk and
/// how many. Unpacked, `y = b H + h` walks the batch element's `n` chunks; packed, `y = s H + h`
/// walks sequence `s`'s chunks of head `h`, `n` being the chunks of each head.
#[cube]
fn state_chunks(
    offsets: &Tensor<u32>,
    y: usize,
    heads: usize,
    n: usize,
    #[comptime] packed: bool,
) -> (usize, usize) {
    let mut base = y * n;
    let mut count = n;
    if packed {
        let s = y / heads;
        let h = y % heads;
        let first = offsets[s] as usize;
        base = h * n + first;
        count = offsets[s + 1usize] as usize - first;
    }
    (base, count)
}

/// The state passing, forward. One cube per (sequence and head, block of 32 state columns), 256
/// threads; thread `(ty, tx)` owns the block's columns `2 tx, 2 tx + 1`, rows `4 ty .. 4 ty + 4` of
/// `V'` and rows `8 ty .. 8 ty + 8` of the state (in registers), so that each step of the inner
/// products reads its operands with one or two vector loads from shared memory. For each of the
/// sequence's chunks in turn: store the entering state; stage `W` (transposed) and `kt`, loaded
/// into registers during the previous chunk; form `V' = U - W S`; then
/// `S = exp(G_last) S + kt^T V'`. `Dk <= 128`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn state_forward_kernel(
    kt: &Tensor<f32>,
    w: &Tensor<f32>,
    u: &Tensor<f32>,
    gl: &Tensor<f32>,
    h0: &Tensor<f32>,
    offsets: &Tensor<u32>,
    states: &mut Tensor<f32>,
    v_new: &mut Tensor<f32>,
    last: &mut Tensor<f32>,
    n_chunks: u32,
    heads: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] packed: bool,
) {
    let bh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    let col0 = CUBE_POS_X as usize * 32usize + 2usize * tx;
    let (base, n) = state_chunks(offsets, bh, heads as usize, n_chunks as usize, packed);
    // W^T by vectors of 4 rows: wt[k * 17 + i / 4] (rows padded to 17 vectors).
    let mut wt: Shared<[V4]> = Shared::new_slice(128usize * 17usize);
    // kt by vectors of 4 columns: ks[i * 32 + k / 4].
    let mut ks: Shared<[V4]> = Shared::new_slice(64usize * 32usize);
    // The state block and V' by pairs of columns: ss[k * 16 + tx], vs[i * 16 + tx].
    let mut ss: Shared<[V2]> = Shared::new_slice(128usize * 16usize);
    let mut vs: Shared<[V2]> = Shared::new_slice(64usize * 16usize);
    let mut sreg = Array::<f32>::new(16usize);
    // Prefetched W (8 vectors of 4 rows) and kt (8 vectors of 4 columns) of the next chunk.
    let mut pre_w = Array::<f32>::new(32usize);
    let mut pre_k = Array::<f32>::new(32usize);
    let mut pre_u = Array::<f32>::new(8usize);

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        let mut pair = V2::empty();
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            let mut x = f32::new(0.0f32);
            if col < dv && k < dk {
                x = h0[(bh * dk + k) * dv + col];
            }
            sreg[q * 2usize + cc] = x;
            pair.insert(cc, x);
        }
        ss[k * 16usize + tx] = pair;
    }

    // The first chunk's W and kt into the prefetch registers: W element (4 i4 + r, k) and kt
    // element (i, 4 k4 + r), for this thread's 8 (k, i4) and (i, k4) pairs. A sequence may have
    // no chunk.
    let first = base * 64usize * dk;
    let some = n > 0usize;
    #[unroll]
    for m in 0..8usize {
        let e = tid + 256usize * m;
        let k = e % 128usize;
        let i4 = e / 128usize;
        let i = e / 32usize;
        let k4 = e % 32usize;
        #[unroll]
        for r in 0..4usize {
            let mut wv = f32::new(0.0f32);
            let mut kv = f32::new(0.0f32);
            if some && k < dk {
                wv = w[first + (4usize * i4 + r) * dk + k];
            }
            if some && 4usize * k4 + r < dk {
                kv = kt[first + i * dk + 4usize * k4 + r];
            }
            pre_w[m * 4usize + r] = wv;
            pre_k[m * 4usize + r] = kv;
        }
    }
    #[unroll]
    for p in 0..4usize {
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            let mut x = f32::new(0.0f32);
            if some && col < dv {
                x = u[(base * 64usize + 4usize * ty + p) * dv + col];
            }
            pre_u[p * 2usize + cc] = x;
        }
    }
    let mut pre_gl = f32::new(0.0f32);
    if some {
        pre_gl = gl[base];
    }

    for c in 0..n {
        let chunk = base + c;
        #[unroll]
        for m in 0..8usize {
            let e = tid + 256usize * m;
            let mut wv = V4::empty();
            let mut kv = V4::empty();
            #[unroll]
            for r in 0..4usize {
                wv.insert(r, pre_w[m * 4usize + r]);
                kv.insert(r, pre_k[m * 4usize + r]);
            }
            wt[(e % 128usize) * 17usize + e / 128usize] = wv;
            ks[(e / 32usize) * 32usize + e % 32usize] = kv;
        }
        #[unroll]
        for q in 0..8usize {
            let k = 8usize * ty + q;
            #[unroll]
            for cc in 0..2usize {
                let col = col0 + cc;
                if col < dv && k < dk {
                    states[(chunk * dk + k) * dv + col] = sreg[q * 2usize + cc];
                }
            }
        }
        sync_cube();
        let mut acc = Array::<f32>::new(8usize);
        #[unroll]
        for x in 0..8usize {
            acc[x] = pre_u[x];
        }
        let decay = pre_gl;
        if c + 1usize < n {
            let next = (chunk + 1usize) * 64usize * dk;
            #[unroll]
            for m in 0..8usize {
                let e = tid + 256usize * m;
                let k = e % 128usize;
                let i4 = e / 128usize;
                let i = e / 32usize;
                let k4 = e % 32usize;
                #[unroll]
                for r in 0..4usize {
                    let mut wv = f32::new(0.0f32);
                    let mut kv = f32::new(0.0f32);
                    if k < dk {
                        wv = w[next + (4usize * i4 + r) * dk + k];
                    }
                    if 4usize * k4 + r < dk {
                        kv = kt[next + i * dk + 4usize * k4 + r];
                    }
                    pre_w[m * 4usize + r] = wv;
                    pre_k[m * 4usize + r] = kv;
                }
            }
            #[unroll]
            for p in 0..4usize {
                #[unroll]
                for cc in 0..2usize {
                    let col = col0 + cc;
                    let mut x = f32::new(0.0f32);
                    if col < dv {
                        x = u[((chunk + 1usize) * 64usize + 4usize * ty + p) * dv + col];
                    }
                    pre_u[p * 2usize + cc] = x;
                }
            }
            pre_gl = gl[chunk + 1usize];
        }

        // V' = U - W S.
        #[unroll]
        for k in 0..128usize {
            let wv = wt[k * 17usize + ty];
            let sv = ss[k * 16usize + tx];
            #[unroll]
            for p in 0..4usize {
                #[unroll]
                for cc in 0..2usize {
                    acc[p * 2usize + cc] -= wv.extract(p) * sv.extract(cc);
                }
            }
        }
        #[unroll]
        for p in 0..4usize {
            let i = 4usize * ty + p;
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                pair.insert(cc, acc[p * 2usize + cc]);
                let col = col0 + cc;
                if col < dv {
                    v_new[(chunk * 64usize + i) * dv + col] = acc[p * 2usize + cc];
                }
            }
            vs[i * 16usize + tx] = pair;
        }
        sync_cube();

        // S = exp(G_last) S + kt^T V'.
        let mut acc2 = Array::<f32>::new(16usize);
        #[unroll]
        for x in 0..16usize {
            acc2[x] = decay * sreg[x];
        }
        #[unroll]
        for i in 0..64usize {
            let vv = vs[i * 16usize + tx];
            let k0 = ks[i * 32usize + 2usize * ty];
            let k1 = ks[i * 32usize + 2usize * ty + 1usize];
            #[unroll]
            for r in 0..4usize {
                #[unroll]
                for cc in 0..2usize {
                    acc2[r * 2usize + cc] += k0.extract(r) * vv.extract(cc);
                    acc2[(4usize + r) * 2usize + cc] += k1.extract(r) * vv.extract(cc);
                }
            }
        }
        #[unroll]
        for q in 0..8usize {
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                sreg[q * 2usize + cc] = acc2[q * 2usize + cc];
                pair.insert(cc, acc2[q * 2usize + cc]);
            }
            ss[(8usize * ty + q) * 16usize + tx] = pair;
        }
        sync_cube();
    }

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            if col < dv && k < dk {
                last[(bh * dk + k) * dv + col] = sreg[q * 2usize + cc];
            }
        }
    }
}

/// [`state_forward_kernel`] in 57 KiB of shared memory rather than 90, for a device with 64 KiB:
/// the same threads, registers and sums in the same order, but `W` staged (transposed) 64 of the
/// state's rows at a time and `kt` 32 tokens at a time, each straight from global memory when its
/// half of the products comes, without reading the next chunk's ahead. `Dk <= 128`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn state_forward_small_kernel(
    kt: &Tensor<f32>,
    w: &Tensor<f32>,
    u: &Tensor<f32>,
    gl: &Tensor<f32>,
    h0: &Tensor<f32>,
    offsets: &Tensor<u32>,
    states: &mut Tensor<f32>,
    v_new: &mut Tensor<f32>,
    last: &mut Tensor<f32>,
    n_chunks: u32,
    heads: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] packed: bool,
) {
    let bh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    let col0 = CUBE_POS_X as usize * 32usize + 2usize * tx;
    let (base, n) = state_chunks(offsets, bh, heads as usize, n_chunks as usize, packed);
    // Half of W^T by vectors of 4 rows: wt[(k - k0) * 17 + i / 4].
    let mut wt: Shared<[V4]> = Shared::new_slice(64usize * 17usize);
    // Half of kt by vectors of 4 columns: ks[(i - i0) * 32 + k / 4].
    let mut ks: Shared<[V4]> = Shared::new_slice(32usize * 32usize);
    // The state block and V' by pairs of columns: ss[k * 16 + tx], vs[i * 16 + tx].
    let mut ss: Shared<[V2]> = Shared::new_slice(128usize * 16usize);
    let mut vs: Shared<[V2]> = Shared::new_slice(64usize * 16usize);
    let mut sreg = Array::<f32>::new(16usize);

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        let mut pair = V2::empty();
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            let mut x = f32::new(0.0f32);
            if col < dv && k < dk {
                x = h0[(bh * dk + k) * dv + col];
            }
            sreg[q * 2usize + cc] = x;
            pair.insert(cc, x);
        }
        ss[k * 16usize + tx] = pair;
    }

    for c in 0..n {
        let chunk = base + c;
        let at = chunk * 64usize * dk;
        #[unroll]
        for q in 0..8usize {
            let k = 8usize * ty + q;
            #[unroll]
            for cc in 0..2usize {
                let col = col0 + cc;
                if col < dv && k < dk {
                    states[(chunk * dk + k) * dv + col] = sreg[q * 2usize + cc];
                }
            }
        }
        let mut acc = Array::<f32>::new(8usize);
        #[unroll]
        for p in 0..4usize {
            #[unroll]
            for cc in 0..2usize {
                let col = col0 + cc;
                let mut x = f32::new(0.0f32);
                if col < dv {
                    x = u[(chunk * 64usize + 4usize * ty + p) * dv + col];
                }
                acc[p * 2usize + cc] = x;
            }
        }
        let decay = gl[chunk];

        // V' = U - W S, the state's rows 64 at a time.
        for half in 0..2usize {
            let k0 = half * 64usize;
            #[unroll]
            for m in 0..4usize {
                let e = tid + 256usize * m;
                let kk = e % 64usize;
                let i4 = e / 64usize;
                let mut wv = V4::empty();
                #[unroll]
                for r in 0..4usize {
                    let mut x = f32::new(0.0f32);
                    if k0 + kk < dk {
                        x = w[at + (4usize * i4 + r) * dk + k0 + kk];
                    }
                    wv.insert(r, x);
                }
                wt[kk * 17usize + i4] = wv;
            }
            sync_cube();
            #[unroll]
            for kk in 0..64usize {
                let wv = wt[kk * 17usize + ty];
                let sv = ss[(k0 + kk) * 16usize + tx];
                #[unroll]
                for p in 0..4usize {
                    #[unroll]
                    for cc in 0..2usize {
                        acc[p * 2usize + cc] -= wv.extract(p) * sv.extract(cc);
                    }
                }
            }
            sync_cube();
        }
        #[unroll]
        for p in 0..4usize {
            let i = 4usize * ty + p;
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                pair.insert(cc, acc[p * 2usize + cc]);
                let col = col0 + cc;
                if col < dv {
                    v_new[(chunk * 64usize + i) * dv + col] = acc[p * 2usize + cc];
                }
            }
            vs[i * 16usize + tx] = pair;
        }

        // S = exp(G_last) S + kt^T V', the chunk's tokens 32 at a time.
        let mut acc2 = Array::<f32>::new(16usize);
        #[unroll]
        for x in 0..16usize {
            acc2[x] = decay * sreg[x];
        }
        for half in 0..2usize {
            let i0 = half * 32usize;
            #[unroll]
            for m in 0..4usize {
                let e = tid + 256usize * m;
                let ii = e / 32usize;
                let k4 = e % 32usize;
                let mut kv = V4::empty();
                #[unroll]
                for r in 0..4usize {
                    let mut x = f32::new(0.0f32);
                    if 4usize * k4 + r < dk {
                        x = kt[at + (i0 + ii) * dk + 4usize * k4 + r];
                    }
                    kv.insert(r, x);
                }
                ks[ii * 32usize + k4] = kv;
            }
            sync_cube();
            #[unroll]
            for ii in 0..32usize {
                let vv = vs[(i0 + ii) * 16usize + tx];
                let k0 = ks[ii * 32usize + 2usize * ty];
                let k1 = ks[ii * 32usize + 2usize * ty + 1usize];
                #[unroll]
                for r in 0..4usize {
                    #[unroll]
                    for cc in 0..2usize {
                        acc2[r * 2usize + cc] += k0.extract(r) * vv.extract(cc);
                        acc2[(4usize + r) * 2usize + cc] += k1.extract(r) * vv.extract(cc);
                    }
                }
            }
            sync_cube();
        }
        #[unroll]
        for q in 0..8usize {
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                sreg[q * 2usize + cc] = acc2[q * 2usize + cc];
                pair.insert(cc, acc2[q * 2usize + cc]);
            }
            ss[(8usize * ty + q) * 16usize + tx] = pair;
        }
        sync_cube();
    }

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            if col < dv && k < dk {
                last[(bh * dk + k) * dv + col] = sreg[q * 2usize + cc];
            }
        }
    }
}

/// The state passing, backward, laid out as [`state_forward_kernel`]. For each of the sequence's
/// chunks from the last: store `dS_{c+1}`; form `dV' = kt dS + dv_local` (`kt` staged
/// transposed); then `dS = exp(G_last) dS + qg^T dO - W^T dV'` (`qg` staged where `kt` was). The
/// next chunk's `kt`, `W`, `qg`, `dv_local`, `dO` are loaded into registers during the current
/// one. `Dk <= 128`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn state_backward_kernel(
    kt: &Tensor<f32>,
    w: &Tensor<f32>,
    qg: &Tensor<f32>,
    d_o: &Tensor<f32>,
    dv_local: &Tensor<f32>,
    gl: &Tensor<f32>,
    d_last: &Tensor<f32>,
    offsets: &Tensor<u32>,
    ds_next: &mut Tensor<f32>,
    dvn: &mut Tensor<f32>,
    d_first: &mut Tensor<f32>,
    n_chunks: u32,
    heads: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] packed: bool,
) {
    let bh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    let col0 = CUBE_POS_X as usize * 32usize + 2usize * tx;
    let (base, n) = state_chunks(offsets, bh, heads as usize, n_chunks as usize, packed);
    // kt^T by vectors of 4 rows (xs[k * 17 + i / 4]) for dV', then qg by vectors of 4 columns
    // (xs[i * 32 + k / 4]) for dS.
    let mut xs: Shared<[V4]> = Shared::new_slice(128usize * 17usize);
    // W by vectors of 4 columns: ys[i * 32 + k / 4].
    let mut ys: Shared<[V4]> = Shared::new_slice(64usize * 32usize);
    let mut dss: Shared<[V2]> = Shared::new_slice(128usize * 16usize);
    let mut dvs: Shared<[V2]> = Shared::new_slice(64usize * 16usize);
    let mut dos: Shared<[V2]> = Shared::new_slice(64usize * 16usize);
    let mut dsreg = Array::<f32>::new(16usize);
    let mut pre_k = Array::<f32>::new(32usize);
    let mut pre_w = Array::<f32>::new(32usize);
    let mut pre_q = Array::<f32>::new(32usize);
    let mut pre_l = Array::<f32>::new(8usize);
    let mut pre_o = Array::<f32>::new(8usize);

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        let mut pair = V2::empty();
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            let mut x = f32::new(0.0f32);
            if col < dv && k < dk {
                x = d_last[(bh * dk + k) * dv + col];
            }
            dsreg[q * 2usize + cc] = x;
            pair.insert(cc, x);
        }
        dss[k * 16usize + tx] = pair;
    }

    // A sequence may have no chunk.
    let some = n > 0usize;
    let mut last_chunk = base;
    if some {
        last_chunk = base + n - 1usize;
    }
    let first = last_chunk * 64usize * dk;
    #[unroll]
    for m in 0..8usize {
        let e = tid + 256usize * m;
        let k = e % 128usize;
        let i4 = e / 128usize;
        let i = e / 32usize;
        let k4 = e % 32usize;
        #[unroll]
        for r in 0..4usize {
            let mut kv = f32::new(0.0f32);
            let mut wv = f32::new(0.0f32);
            let mut qv = f32::new(0.0f32);
            if some && k < dk {
                kv = kt[first + (4usize * i4 + r) * dk + k];
            }
            if some && 4usize * k4 + r < dk {
                wv = w[first + i * dk + 4usize * k4 + r];
                qv = qg[first + i * dk + 4usize * k4 + r];
            }
            pre_k[m * 4usize + r] = kv;
            pre_w[m * 4usize + r] = wv;
            pre_q[m * 4usize + r] = qv;
        }
    }
    #[unroll]
    for p in 0..4usize {
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            let mut x = f32::new(0.0f32);
            let mut y = f32::new(0.0f32);
            if some && col < dv {
                let idx = (last_chunk * 64usize + 4usize * ty + p) * dv + col;
                x = dv_local[idx];
                y = d_o[idx];
            }
            pre_l[p * 2usize + cc] = x;
            pre_o[p * 2usize + cc] = y;
        }
    }
    let mut pre_gl = f32::new(0.0f32);
    if some {
        pre_gl = gl[last_chunk];
    }

    for cr in 0..n {
        let chunk = base + (n - 1usize - cr);
        #[unroll]
        for m in 0..8usize {
            let e = tid + 256usize * m;
            let mut kv = V4::empty();
            let mut wv = V4::empty();
            #[unroll]
            for r in 0..4usize {
                kv.insert(r, pre_k[m * 4usize + r]);
                wv.insert(r, pre_w[m * 4usize + r]);
            }
            xs[(e % 128usize) * 17usize + e / 128usize] = kv;
            ys[(e / 32usize) * 32usize + e % 32usize] = wv;
        }
        #[unroll]
        for q in 0..8usize {
            let k = 8usize * ty + q;
            #[unroll]
            for cc in 0..2usize {
                let col = col0 + cc;
                if col < dv && k < dk {
                    ds_next[(chunk * dk + k) * dv + col] = dsreg[q * 2usize + cc];
                }
            }
        }
        let mut acc = Array::<f32>::new(8usize);
        #[unroll]
        for p in 0..4usize {
            let i = 4usize * ty + p;
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                acc[p * 2usize + cc] = pre_l[p * 2usize + cc];
                pair.insert(cc, pre_o[p * 2usize + cc]);
            }
            dos[i * 16usize + tx] = pair;
        }
        let decay = pre_gl;
        sync_cube();

        // dV' = kt dS + dv_local.
        #[unroll]
        for k in 0..128usize {
            let kv = xs[k * 17usize + ty];
            let sv = dss[k * 16usize + tx];
            #[unroll]
            for p in 0..4usize {
                #[unroll]
                for cc in 0..2usize {
                    acc[p * 2usize + cc] += kv.extract(p) * sv.extract(cc);
                }
            }
        }
        #[unroll]
        for p in 0..4usize {
            let i = 4usize * ty + p;
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                pair.insert(cc, acc[p * 2usize + cc]);
                let col = col0 + cc;
                if col < dv {
                    dvn[(chunk * 64usize + i) * dv + col] = acc[p * 2usize + cc];
                }
            }
            dvs[i * 16usize + tx] = pair;
        }
        sync_cube();
        #[unroll]
        for m in 0..8usize {
            let e = tid + 256usize * m;
            let mut qv = V4::empty();
            #[unroll]
            for r in 0..4usize {
                qv.insert(r, pre_q[m * 4usize + r]);
            }
            xs[(e / 32usize) * 32usize + e % 32usize] = qv;
        }
        sync_cube();
        if cr + 1usize < n {
            let next = (chunk - 1usize) * 64usize * dk;
            #[unroll]
            for m in 0..8usize {
                let e = tid + 256usize * m;
                let k = e % 128usize;
                let i4 = e / 128usize;
                let i = e / 32usize;
                let k4 = e % 32usize;
                #[unroll]
                for r in 0..4usize {
                    let mut kv = f32::new(0.0f32);
                    let mut wv = f32::new(0.0f32);
                    let mut qv = f32::new(0.0f32);
                    if k < dk {
                        kv = kt[next + (4usize * i4 + r) * dk + k];
                    }
                    if 4usize * k4 + r < dk {
                        wv = w[next + i * dk + 4usize * k4 + r];
                        qv = qg[next + i * dk + 4usize * k4 + r];
                    }
                    pre_k[m * 4usize + r] = kv;
                    pre_w[m * 4usize + r] = wv;
                    pre_q[m * 4usize + r] = qv;
                }
            }
            #[unroll]
            for p in 0..4usize {
                #[unroll]
                for cc in 0..2usize {
                    let col = col0 + cc;
                    let mut x = f32::new(0.0f32);
                    let mut y = f32::new(0.0f32);
                    if col < dv {
                        let idx = ((chunk - 1usize) * 64usize + 4usize * ty + p) * dv + col;
                        x = dv_local[idx];
                        y = d_o[idx];
                    }
                    pre_l[p * 2usize + cc] = x;
                    pre_o[p * 2usize + cc] = y;
                }
            }
            pre_gl = gl[chunk - 1usize];
        }

        // dS = exp(G_last) dS + qg^T dO - W^T dV'.
        let mut acc2 = Array::<f32>::new(16usize);
        #[unroll]
        for x in 0..16usize {
            // Rounded on its own, not fused with the first addition: the loop below may run
            // unrolled or not, and the fused operations are written out.
            acc2[x] = fma(decay, dsreg[x], f32::new(0.0f32));
        }
        #[unroll]
        for i in 0..64usize {
            let ov = dos[i * 16usize + tx];
            let dvv = dvs[i * 16usize + tx];
            #[unroll]
            for half in 0..2usize {
                let qv = xs[i * 32usize + 2usize * ty + half];
                let wv = ys[i * 32usize + 2usize * ty + half];
                #[unroll]
                for r in 0..4usize {
                    #[unroll]
                    for cc in 0..2usize {
                        // One fused operation, written out, so that the sum does not depend on how
                        // a compiler contracts it: both forms give the same bits however their
                        // loops run.
                        let at = (half * 4usize + r) * 2usize + cc;
                        acc2[at] += fma(
                            qv.extract(r),
                            ov.extract(cc),
                            -(wv.extract(r) * dvv.extract(cc)),
                        );
                    }
                }
            }
        }
        #[unroll]
        for q in 0..8usize {
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                dsreg[q * 2usize + cc] = acc2[q * 2usize + cc];
                pair.insert(cc, acc2[q * 2usize + cc]);
            }
            dss[(8usize * ty + q) * 16usize + tx] = pair;
        }
        sync_cube();
    }

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            if col < dv && k < dk {
                d_first[(bh * dk + k) * dv + col] = dsreg[q * 2usize + cc];
            }
        }
    }
}

/// [`state_backward_kernel`] in 49 KiB of shared memory, for a device with less than its 98 KiB
/// (a Radeon's 64 KiB): the same sums in the same order, each operand staged a part at a time and
/// read from global memory when its part comes, rather than the next chunk's read ahead. `dV'`
/// takes `kt` (transposed) 64 of the state's rows at a time; `dS` takes `qg` and `W` 16 tokens at
/// a time, both where `kt` was. `Dk <= 128`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn state_backward_small_kernel(
    kt: &Tensor<f32>,
    w: &Tensor<f32>,
    qg: &Tensor<f32>,
    d_o: &Tensor<f32>,
    dv_local: &Tensor<f32>,
    gl: &Tensor<f32>,
    d_last: &Tensor<f32>,
    offsets: &Tensor<u32>,
    ds_next: &mut Tensor<f32>,
    dvn: &mut Tensor<f32>,
    d_first: &mut Tensor<f32>,
    n_chunks: u32,
    heads: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] packed: bool,
) {
    let bh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    let col0 = CUBE_POS_X as usize * 32usize + 2usize * tx;
    let (base, n) = state_chunks(offsets, bh, heads as usize, n_chunks as usize, packed);
    // Half of kt^T by vectors of 4 rows (xs[k * 17 + i / 4], k within the half) for dV'; then a
    // quarter of qg and of W by vectors of 4 columns (xs[i * 32 + k / 4] and
    // xs[512 + i * 32 + k / 4], i within the quarter) for dS.
    let mut xs: Shared<[V4]> = Shared::new_slice(64usize * 17usize);
    let mut dss: Shared<[V2]> = Shared::new_slice(128usize * 16usize);
    let mut dvs: Shared<[V2]> = Shared::new_slice(64usize * 16usize);
    let mut dos: Shared<[V2]> = Shared::new_slice(64usize * 16usize);
    let mut dsreg = Array::<f32>::new(16usize);

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        let mut pair = V2::empty();
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            let mut x = f32::new(0.0f32);
            if col < dv && k < dk {
                x = d_last[(bh * dk + k) * dv + col];
            }
            dsreg[q * 2usize + cc] = x;
            pair.insert(cc, x);
        }
        dss[k * 16usize + tx] = pair;
    }

    for cr in 0..n {
        let chunk = base + (n - 1usize - cr);
        let first = chunk * 64usize * dk;
        #[unroll]
        for q in 0..8usize {
            let k = 8usize * ty + q;
            #[unroll]
            for cc in 0..2usize {
                let col = col0 + cc;
                if col < dv && k < dk {
                    ds_next[(chunk * dk + k) * dv + col] = dsreg[q * 2usize + cc];
                }
            }
        }
        let mut acc = Array::<f32>::new(8usize);
        #[unroll]
        for p in 0..4usize {
            let i = 4usize * ty + p;
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                let col = col0 + cc;
                let mut x = f32::new(0.0f32);
                let mut y = f32::new(0.0f32);
                if col < dv {
                    let idx = (chunk * 64usize + i) * dv + col;
                    x = dv_local[idx];
                    y = d_o[idx];
                }
                acc[p * 2usize + cc] = x;
                pair.insert(cc, y);
            }
            dos[i * 16usize + tx] = pair;
        }
        let decay = gl[chunk];

        // dV' = kt dS + dv_local, the state's rows a half at a time.
        // Not unrolled: unrolled around its barriers, the kernel took HIP's compiler 73-84 s.
        for half in 0..2usize {
            #[unroll]
            for m in 0..4usize {
                let e = tid + 256usize * m;
                let kl = e % 64usize;
                let i4 = e / 64usize;
                let k = 64usize * half + kl;
                let mut kv = V4::empty();
                #[unroll]
                for r in 0..4usize {
                    let mut x = f32::new(0.0f32);
                    if k < dk {
                        x = kt[first + (4usize * i4 + r) * dk + k];
                    }
                    kv.insert(r, x);
                }
                xs[kl * 17usize + i4] = kv;
            }
            sync_cube();
            #[unroll]
            for kl in 0..64usize {
                let kv = xs[kl * 17usize + ty];
                let sv = dss[(64usize * half + kl) * 16usize + tx];
                #[unroll]
                for p in 0..4usize {
                    #[unroll]
                    for cc in 0..2usize {
                        acc[p * 2usize + cc] += kv.extract(p) * sv.extract(cc);
                    }
                }
            }
            sync_cube();
        }
        #[unroll]
        for p in 0..4usize {
            let i = 4usize * ty + p;
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                pair.insert(cc, acc[p * 2usize + cc]);
                let col = col0 + cc;
                if col < dv {
                    dvn[(chunk * 64usize + i) * dv + col] = acc[p * 2usize + cc];
                }
            }
            dvs[i * 16usize + tx] = pair;
        }

        // dS = exp(G_last) dS + qg^T dO - W^T dV', the chunk's tokens 16 at a time.
        let mut acc2 = Array::<f32>::new(16usize);
        #[unroll]
        for x in 0..16usize {
            // Rounded on its own, not fused with the first addition: the loop below may run
            // unrolled or not, and the fused operations are written out.
            acc2[x] = fma(decay, dsreg[x], f32::new(0.0f32));
        }
        for quarter in 0..4usize {
            #[unroll]
            for m in 0..2usize {
                let e = tid + 256usize * m;
                let il = e / 32usize;
                let k4 = e % 32usize;
                let row = first + (16usize * quarter + il) * dk;
                let mut qv = V4::empty();
                let mut wv = V4::empty();
                #[unroll]
                for r in 0..4usize {
                    let mut x = f32::new(0.0f32);
                    let mut y = f32::new(0.0f32);
                    if 4usize * k4 + r < dk {
                        x = qg[row + 4usize * k4 + r];
                        y = w[row + 4usize * k4 + r];
                    }
                    qv.insert(r, x);
                    wv.insert(r, y);
                }
                xs[il * 32usize + k4] = qv;
                xs[512usize + il * 32usize + k4] = wv;
            }
            sync_cube();
            #[unroll]
            for il in 0..16usize {
                let i = 16usize * quarter + il;
                let ov = dos[i * 16usize + tx];
                let dvv = dvs[i * 16usize + tx];
                #[unroll]
                for half in 0..2usize {
                    let qv = xs[il * 32usize + 2usize * ty + half];
                    let wv = xs[512usize + il * 32usize + 2usize * ty + half];
                    #[unroll]
                    for r in 0..4usize {
                        #[unroll]
                        for cc in 0..2usize {
                            // One fused operation, written out, so that the sum does not depend on
                            // how a compiler contracts it: both forms give the same bits however
                            // their loops run.
                            let at = (half * 4usize + r) * 2usize + cc;
                            acc2[at] += fma(
                                qv.extract(r),
                                ov.extract(cc),
                                -(wv.extract(r) * dvv.extract(cc)),
                            );
                        }
                    }
                }
            }
            sync_cube();
        }
        #[unroll]
        for q in 0..8usize {
            let mut pair = V2::empty();
            #[unroll]
            for cc in 0..2usize {
                dsreg[q * 2usize + cc] = acc2[q * 2usize + cc];
                pair.insert(cc, acc2[q * 2usize + cc]);
            }
            dss[(8usize * ty + q) * 16usize + tx] = pair;
        }
    }

    #[unroll]
    for q in 0..8usize {
        let k = 8usize * ty + q;
        #[unroll]
        for cc in 0..2usize {
            let col = col0 + cc;
            if col < dv && k < dk {
                d_first[(bh * dk + k) * dv + col] = dsreg[q * 2usize + cc];
            }
        }
    }
}

/// The factor [`load_rows`] scales each of a chunk's 64 key rows by, into `norm`, computed as it
/// computes it (from the whole row, before any of it is stored): `1 / sqrt(sum k^2 + 1e-6)` with
/// the l2 normalisation, 1 without; for [`load_key_part`].
#[cube]
#[allow(clippy::too_many_arguments)]
fn key_norms<E: Float>(
    k: &Tensor<E>,
    norm: &mut Shared<[f32]>,
    first: usize,
    count: usize,
    h: usize,
    heads: usize,
    #[comptime] depth: usize,
    #[comptime] l2norm: bool,
) {
    let tid = UNIT_POS_X as usize;
    if tid < 64usize {
        let mut factor = f32::new(1.0f32);
        if l2norm {
            let mut ss = f32::new(0.0f32);
            for d in 0..depth {
                let mut x = f32::new(0.0f32);
                if tid < count {
                    x = f32::cast_from(k[((first + tid) * heads + h) * depth + d]);
                }
                ss += x * x;
            }
            factor = f32::new(1.0f32) / (ss + f32::new(1e-6f32)).sqrt();
        }
        norm[tid] = factor;
    }
    sync_cube();
}

/// The factor [`load_rows`] scales each of a chunk's 64 rows of `src` by, into `norm`, computed
/// as it computes it: `scale / sqrt(sum x^2 + 1e-6)` with the l2 normalisation, `scale` without;
/// for [`load_key_part`], which then stores each value `load_rows` would.
#[cube]
#[allow(clippy::too_many_arguments)]
fn row_norms<E: Float>(
    src: &Tensor<E>,
    norm: &mut Shared<[f32]>,
    first: usize,
    count: usize,
    h: usize,
    heads: usize,
    scale: f32,
    #[comptime] depth: usize,
    #[comptime] l2norm: bool,
) {
    let tid = UNIT_POS_X as usize;
    if tid < 64usize {
        let mut factor = scale;
        if l2norm {
            let mut ss = f32::new(0.0f32);
            for d in 0..depth {
                let mut x = f32::new(0.0f32);
                if tid < count {
                    x = f32::cast_from(src[((first + tid) * heads + h) * depth + d]);
                }
                ss += x * x;
            }
            factor = scale / (ss + f32::new(1e-6f32)).sqrt();
        }
        norm[tid] = factor;
    }
    sync_cube();
}

/// Columns `[d0, d0 + part)` of a chunk's keys, scaled by [`key_norms`]' factors, into `dst` as
/// f32, rows padded to `part + 1`; zero past the `count` tokens and past `depth`. The product
/// and the scaling are those of [`load_rows`], so each value is the one it would store.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_key_part<E: Float>(
    k: &Tensor<E>,
    dst: &mut Shared<[f32]>,
    norm: &Shared<[f32]>,
    first: usize,
    count: usize,
    h: usize,
    heads: usize,
    d0: usize,
    #[comptime] part: usize,
    #[comptime] depth: usize,
) {
    let tid = UNIT_POS_X as usize;
    let stride = comptime![part + 1usize];
    #[unroll]
    for m_ in 0..comptime![(64usize * part).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 64usize * part {
            let i = e / part;
            let d = d0 + e % part;
            let mut x = f32::new(0.0f32);
            if i < count && d < depth {
                x = f32::cast_from(k[((first + i) * heads + h) * depth + d]);
            }
            dst[i * stride + e % part] = x * norm[i];
        }
    }
    sync_cube();
}

/// Loads a chunk of head `h` of a `[B T, H, D]` tensor into shared memory as f32, rows padded to
/// `D + 1` (`dst[i * (D + 1) + d]`): its `count` tokens from token `first`, zero past them;
/// optionally normalises each row (transformers' l2norm) and scales it.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_rows<E: Float>(
    src: &Tensor<E>,
    dst: &mut Shared<[f32]>,
    norm: &mut Shared<[f32]>,
    first: usize,
    count: usize,
    h: usize,
    heads: usize,
    scale: f32,
    #[comptime] depth: usize,
    #[comptime] l2norm: bool,
) {
    let tid = UNIT_POS_X as usize;
    let stride = comptime![depth + 1usize];
    #[unroll]
    for m_ in 0..comptime![(64usize * depth).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 64usize * depth {
            let i = e / depth;
            let d = e % depth;
            let mut x = f32::new(0.0f32);
            if i < count {
                x = f32::cast_from(src[((first + i) * heads + h) * depth + d]);
            }
            dst[i * stride + d] = x;
        }
    }
    sync_cube();
    if l2norm {
        if tid < 64usize {
            let mut ss = f32::new(0.0f32);
            for d in 0..depth {
                let x = dst[tid * stride + d];
                ss += x * x;
            }
            norm[tid] = scale / (ss + f32::new(1e-6f32)).sqrt();
        }
    } else if tid < 64usize {
        norm[tid] = scale;
    }
    sync_cube();
    #[unroll]
    for m_ in 0..comptime![(64usize * depth).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 64usize * depth {
            let i = e / depth;
            let d = e % depth;
            dst[i * stride + d] *= norm[i];
        }
    }
    sync_cube();
}

/// Per chunk, everything the state passing needs that does not depend on the state: `G`, `A`,
/// `T = (I + A)^-1`, `W = T (beta gamma K)`, `U = T (beta V)`, `kt = lam K`, from the raw inputs
/// (keys normalised here when asked). One cube per chunk of each batch element and head, 16 x 16
/// threads.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn prep_kernel<E: Float>(
    k: &Tensor<E>,
    v: &Tensor<E>,
    g: &Tensor<f32>,
    beta: &Tensor<f32>,
    w: &mut Tensor<f32>,
    u: &mut Tensor<f32>,
    kt: &mut Tensor<f32>,
    gcum: &mut Tensor<f32>,
    tmat: &mut Tensor<f32>,
    amat: &mut Tensor<f32>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] l2norm: bool,
    #[comptime] store_ta: bool,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    let dmax = comptime![if dk > dv { dk } else { dv }];
    let dks = comptime![dk + 1usize];
    let dvs = comptime![dv + 1usize];
    let nbk = comptime![dk.div_ceil(16usize)];
    let nbv = comptime![dv.div_ceil(16usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;

    // The keys, then `A` (64 x 65) once its products are in registers, then the keys again for
    // `W` and `kt`, then the values: so that no 64 x 65 block of its own holds `A`, and the kernel
    // fits 64 KiB of shared memory at `Dk = Dv = 128`.
    let mut rows =
        Shared::<[f32]>::new_slice(comptime![if 64usize * (dmax + 1usize) > 4160usize {
            64usize * (dmax + 1usize)
        } else {
            4160usize
        }]);
    let mut tm = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut gs = Shared::<[f32]>::new_slice(64usize);
    let mut bs = Shared::<[f32]>::new_slice(64usize);
    let mut norm = Shared::<[f32]>::new_slice(64usize);

    if tid < 64usize {
        let mut gv = f32::new(0.0f32);
        let mut bv = f32::new(0.0f32);
        if tid < count {
            gv = g[(first + tid) * hh + h];
            bv = beta[(first + tid) * hh + h];
        }
        gs[tid] = gv;
        bs[tid] = bv;
    }
    load_rows::<E>(
        k,
        &mut rows,
        &mut norm,
        first,
        count,
        h,
        hh,
        f32::new(1.0f32),
        dk,
        l2norm,
    );
    if tid == 0usize {
        let mut acc = f32::new(0.0f32);
        for i in 0..64usize {
            acc += gs[i];
            gs[i] = acc;
        }
    }
    sync_cube();

    // A[i, j] = beta_i (k_i . k_j) exp(G_i - G_j), i > j.
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for x in 0..16usize {
        acc[x] = f32::new(0.0f32);
    }
    for d in 0..dk {
        let mut ai = Array::<f32>::new(4usize);
        let mut bj = Array::<f32>::new(4usize);
        #[unroll]
        for a in 0..4usize {
            ai[a] = rows[(ty + 16usize * a) * dks + d];
            bj[a] = rows[(tx + 16usize * a) * dks + d];
        }
        #[unroll]
        for a in 0..4usize {
            #[unroll]
            for bb in 0..4usize {
                acc[a * 4usize + bb] += ai[a] * bj[bb];
            }
        }
    }
    // Every thread has read the keys before `A` takes their place.
    sync_cube();
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..4usize {
            let i = ty + 16usize * a;
            let j = tx + 16usize * bb;
            let mut x = f32::new(0.0f32);
            if i > j {
                x = bs[i] * acc[a * 4usize + bb] * (gs[i] - gs[j]).exp();
            }
            rows[i * 65usize + j] = x;
        }
    }
    sync_cube();

    // T = (I + A)^-1 by blocks of 16: the four diagonal blocks by forward substitution, one
    // column per thread (T[i, j] = -A[i, j] - sum_{j<l<i} A[i, l] T[l, j]); then block row r:
    // T[r, c] = -T[r, r] sum_{c<=m<r} A[r, m] T[m, c].
    #[unroll]
    for m_ in 0..comptime![(4160usize).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 4160usize {
            tm[e] = f32::new(0.0f32);
        }
    }
    sync_cube();
    if tid < 64usize {
        let blk0 = (tid / 16usize) * 16usize;
        let j = tid;
        for il in 0..16usize {
            let i = blk0 + il;
            let mut x = f32::new(0.0f32);
            if i == j {
                x = f32::new(1.0f32);
            } else if i > j {
                x = f32::new(0.0f32) - rows[i * 65usize + j];
                let mut l = j + 1usize;
                while l < i {
                    x -= rows[i * 65usize + l] * tm[l * 65usize + j];
                    l += 1usize;
                }
            }
            tm[i * 65usize + j] = x;
        }
    }
    sync_cube();
    let il = tid / 16usize;
    let jl = tid % 16usize;
    for r in 1..4usize {
        // X[c] = sum_{c<=m<r} A[r, m] T[m, c], stashed in the strictly upper part of `A`'s block
        // (rows 0..16, columns 16..64), which A does not use and nothing reads in this phase.
        let i = r * 16usize + il;
        for cc in 0..r {
            let mut x = f32::new(0.0f32);
            let mut l = cc * 16usize;
            while l < r * 16usize {
                x += rows[i * 65usize + l] * tm[l * 65usize + cc * 16usize + jl];
                l += 1usize;
            }
            rows[il * 65usize + 16usize + cc * 16usize + jl] = x;
        }
        sync_cube();
        for cc in 0..r {
            let mut x = f32::new(0.0f32);
            for l in 0..16usize {
                x -= tm[i * 65usize + r * 16usize + l]
                    * rows[l * 65usize + 16usize + cc * 16usize + jl];
            }
            tm[i * 65usize + cc * 16usize + jl] = x;
        }
        sync_cube();
    }

    if store_ta {
        #[unroll]
        for m_ in 0..comptime![(4096usize).div_ceil(256usize)] {
            let e = tid + 256usize * m_;
            if e < 4096usize {
                let x = (e / 64usize) * 65usize + e % 64usize;
                tmat[cube * 4096usize + e] = tm[x];
                amat[cube * 4096usize + e] = rows[x];
            }
        }
    }
    if tid < 64usize {
        gcum[cube * 64usize + tid] = gs[tid];
    }

    // W = T (beta gamma K) and kt = lam K, the keys read again where `A` was.
    sync_cube();
    load_rows::<E>(
        k,
        &mut rows,
        &mut norm,
        first,
        count,
        h,
        hh,
        f32::new(1.0f32),
        dk,
        l2norm,
    );
    let g_last = gs[63usize];
    let mut accw = Array::<f32>::new(4usize * nbk);
    #[unroll]
    for x in 0..4usize * nbk {
        accw[x] = f32::new(0.0f32);
    }
    for j in 0..64usize {
        let sj = bs[j] * gs[j].exp();
        let mut ti = Array::<f32>::new(4usize);
        #[unroll]
        for a in 0..4usize {
            ti[a] = tm[(ty + 16usize * a) * 65usize + j] * sj;
        }
        #[unroll]
        for bb in 0..nbk {
            let d = tx + 16usize * bb;
            let mut kv = f32::new(0.0f32);
            if d < dk {
                kv = rows[j * dks + d];
            }
            #[unroll]
            for a in 0..4usize {
                accw[a * nbk + bb] += ti[a] * kv;
            }
        }
    }
    #[unroll]
    for a in 0..4usize {
        let i = ty + 16usize * a;
        let lam = (g_last - gs[i]).exp();
        #[unroll]
        for bb in 0..nbk {
            let d = tx + 16usize * bb;
            if d < dk {
                w[(cube * 64usize + i) * dk + d] = accw[a * nbk + bb];
                kt[(cube * 64usize + i) * dk + d] = rows[i * dks + d] * lam;
            }
        }
    }
    sync_cube();

    // U = T (beta V).
    load_rows::<E>(
        v,
        &mut rows,
        &mut norm,
        first,
        count,
        h,
        hh,
        f32::new(1.0f32),
        dv,
        false,
    );
    let mut accu = Array::<f32>::new(4usize * nbv);
    #[unroll]
    for x in 0..4usize * nbv {
        accu[x] = f32::new(0.0f32);
    }
    for j in 0..64usize {
        let sj = bs[j];
        let mut ti = Array::<f32>::new(4usize);
        #[unroll]
        for a in 0..4usize {
            ti[a] = tm[(ty + 16usize * a) * 65usize + j] * sj;
        }
        #[unroll]
        for bb in 0..nbv {
            let d = tx + 16usize * bb;
            let mut vv = f32::new(0.0f32);
            if d < dv {
                vv = rows[j * dvs + d];
            }
            #[unroll]
            for a in 0..4usize {
                accu[a * nbv + bb] += ti[a] * vv;
            }
        }
    }
    #[unroll]
    for a in 0..4usize {
        let i = ty + 16usize * a;
        #[unroll]
        for bb in 0..nbv {
            let d = tx + 16usize * bb;
            if d < dv {
                u[(cube * 64usize + i) * dv + d] = accu[a * nbv + bb];
            }
        }
    }
}

/// Per chunk, the output `O = (gamma Q) S + P V'` with `P = (Q K^T) exp(G_i - G_j)` (`i >= j`),
/// from the raw queries and keys (normalised and scaled here), written in the queries' dtype in
/// the `[B, T, H, Dv]` layout. One cube per chunk of each batch element and head.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn output_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    gcum: &Tensor<f32>,
    states: &Tensor<f32>,
    v_new: &Tensor<f32>,
    out: &mut Tensor<E>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    scale: f32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] l2norm: bool,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    let dks = comptime![dk + 1usize];
    let nbv = comptime![dv.div_ceil(16usize)];
    let ndb = comptime![dk.div_ceil(16usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;

    // The keys come in parts of `kh` columns (two parts past 64, so that the queries and the
    // keys are not both held whole); `ks` holds a part of the keys, then `P` (64 x 65) and,
    // after it, 16 rows of the state or of V' at a time. So the kernel fits 64 KiB of shared
    // memory at `Dk = Dv = 128`, and every sum runs in the order it would over whole keys.
    let parts = comptime![if dk > 64usize { 2usize } else { 1usize }];
    let kh = comptime![dk.div_ceil(parts)];
    let khs = comptime![kh + 1usize];
    let ksz = comptime![if 64usize * khs > 4160usize + 16usize * dv {
        64usize * khs
    } else {
        4160usize + 16usize * dv
    }];
    let mut qs = Shared::<[f32]>::new_slice(64usize * dks);
    let mut ks = Shared::<[f32]>::new_slice(ksz);
    let mut gs = Shared::<[f32]>::new_slice(64usize);
    let mut norm = Shared::<[f32]>::new_slice(64usize);

    if tid < 64usize {
        gs[tid] = gcum[cube * 64usize + tid];
    }
    load_rows::<E>(
        q, &mut qs, &mut norm, first, count, h, hh, scale, dk, l2norm,
    );
    key_norms::<E>(k, &mut norm, first, count, h, hh, dk, l2norm);

    // P = (Q K^T) exp(G_i - G_j), i >= j.
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for x in 0..16usize {
        acc[x] = f32::new(0.0f32);
    }
    for part in 0..parts {
        let d0 = part * kh;
        load_key_part::<E>(k, &mut ks, &norm, first, count, h, hh, d0, kh, dk);
        for dl in 0..kh {
            let d = d0 + dl;
            if d < dk {
                let mut ai = Array::<f32>::new(4usize);
                let mut bj = Array::<f32>::new(4usize);
                #[unroll]
                for a in 0..4usize {
                    ai[a] = qs[(ty + 16usize * a) * dks + d];
                    bj[a] = ks[(tx + 16usize * a) * khs + dl];
                }
                #[unroll]
                for a in 0..4usize {
                    #[unroll]
                    for bb in 0..4usize {
                        acc[a * 4usize + bb] += ai[a] * bj[bb];
                    }
                }
            }
        }
        // Every thread is done with this part of the keys before the next, or `P`, replaces it.
        sync_cube();
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..4usize {
            let i = ty + 16usize * a;
            let j = tx + 16usize * bb;
            let mut x = f32::new(0.0f32);
            if i >= j {
                x = acc[a * 4usize + bb] * (gs[i] - gs[j]).exp();
            }
            ks[i * 65usize + j] = x;
        }
    }
    sync_cube();
    // gamma Q, in place.
    #[unroll]
    for m_ in 0..comptime![(64usize * dk).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 64usize * dk {
            let i = e / dk;
            let d = e % dk;
            qs[i * dks + d] *= gs[i].exp();
        }
    }
    sync_cube();

    // O = (gamma Q) S + P V', the thread's rows ty + 16 a and columns tx + 16 b, the state and
    // V' streamed through `ks` after `P`, 16 rows at a time.
    let mut o = Array::<f32>::new(4usize * nbv);
    #[unroll]
    for x in 0..4usize * nbv {
        o[x] = f32::new(0.0f32);
    }
    for d0 in 0..ndb {
        #[unroll]
        for m_ in 0..comptime![(16usize * dv).div_ceil(256usize)] {
            let e = tid + 256usize * m_;
            if e < 16usize * dv {
                let d = d0 * 16usize + e / dv;
                let mut x = f32::new(0.0f32);
                if d < dk {
                    x = states[(cube * dk + d) * dv + e % dv];
                }
                ks[4160usize + e] = x;
            }
        }
        sync_cube();
        for dd in 0..16usize {
            let d = d0 * 16usize + dd;
            let mut qv = Array::<f32>::new(4usize);
            #[unroll]
            for a in 0..4usize {
                let mut x = f32::new(0.0f32);
                if d < dk {
                    x = qs[(ty + 16usize * a) * dks + d];
                }
                qv[a] = x;
            }
            #[unroll]
            for bb in 0..nbv {
                let col = tx + 16usize * bb;
                let mut sv = f32::new(0.0f32);
                if col < dv {
                    sv = ks[4160usize + dd * dv + col];
                }
                #[unroll]
                for a in 0..4usize {
                    o[a * nbv + bb] += qv[a] * sv;
                }
            }
        }
        sync_cube();
    }
    for j0 in 0..4usize {
        #[unroll]
        for m_ in 0..comptime![(16usize * dv).div_ceil(256usize)] {
            let e = tid + 256usize * m_;
            if e < 16usize * dv {
                ks[4160usize + e] = v_new[(cube * 64usize + j0 * 16usize + e / dv) * dv + e % dv];
            }
        }
        sync_cube();
        for jj in 0..16usize {
            let j = j0 * 16usize + jj;
            let mut pv = Array::<f32>::new(4usize);
            #[unroll]
            for a in 0..4usize {
                pv[a] = ks[(ty + 16usize * a) * 65usize + j];
            }
            #[unroll]
            for bb in 0..nbv {
                let col = tx + 16usize * bb;
                let mut vv = f32::new(0.0f32);
                if col < dv {
                    vv = ks[4160usize + jj * dv + col];
                }
                #[unroll]
                for a in 0..4usize {
                    o[a * nbv + bb] += pv[a] * vv;
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for a in 0..4usize {
        let i = ty + 16usize * a;
        #[unroll]
        for bb in 0..nbv {
            let col = tx + 16usize * bb;
            if i < count && col < dv {
                out[((first + i) * hh + h) * dv + col] = E::cast_from(o[a * nbv + bb]);
            }
        }
    }
}

/// Backward, per chunk: `P^T dO` (`dv_local`), `qg = gamma Q`, and `dO` in the chunked f32
/// layout the later kernels read.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dvlocal_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    gcum: &Tensor<f32>,
    d_out: &Tensor<f32>,
    dv_local: &mut Tensor<f32>,
    qg: &mut Tensor<f32>,
    d_o: &mut Tensor<f32>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    scale: f32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] l2norm: bool,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    // Queries and keys a part of at most 64 columns at a time, rows padded to `part + 1`.
    let part = comptime![if dk > 64usize {
        dk.div_ceil(2usize)
    } else {
        dk
    }];
    let parts = comptime![dk.div_ceil(part)];
    let ps = comptime![part + 1usize];
    let nbv = comptime![dv.div_ceil(16usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    // A part of the queries and of the keys; then `ks` holds 16 rows of dO at a time.
    let mut qs = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut ks = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut pm = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut gs = Shared::<[f32]>::new_slice(64usize);
    let mut norm_q = Shared::<[f32]>::new_slice(64usize);
    let mut norm_k = Shared::<[f32]>::new_slice(64usize);

    if tid < 64usize {
        gs[tid] = gcum[cube * 64usize + tid];
    }
    row_norms::<E>(q, &mut norm_q, first, count, h, hh, scale, dk, l2norm);
    row_norms::<E>(
        k,
        &mut norm_k,
        first,
        count,
        h,
        hh,
        f32::new(1.0f32),
        dk,
        l2norm,
    );
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for x in 0..16usize {
        acc[x] = f32::new(0.0f32);
    }
    // Q K^T, the columns a part at a time, in order; `qg = gamma Q` from each part.
    for p in 0..parts {
        let d0 = p * part;
        sync_cube();
        load_key_part::<E>(q, &mut qs, &norm_q, first, count, h, hh, d0, part, dk);
        load_key_part::<E>(k, &mut ks, &norm_k, first, count, h, hh, d0, part, dk);
        for dl in 0..part {
            if d0 + dl < dk {
                let mut ai = Array::<f32>::new(4usize);
                let mut bj = Array::<f32>::new(4usize);
                #[unroll]
                for a in 0..4usize {
                    ai[a] = qs[(ty + 16usize * a) * ps + dl];
                    bj[a] = ks[(tx + 16usize * a) * ps + dl];
                }
                #[unroll]
                for a in 0..4usize {
                    #[unroll]
                    for bb in 0..4usize {
                        acc[a * 4usize + bb] += ai[a] * bj[bb];
                    }
                }
            }
        }
        #[unroll]
        for m_ in 0..comptime![(64usize * part).div_ceil(256usize)] {
            let e = tid + 256usize * m_;
            if e < 64usize * part {
                let i = e / part;
                let dl = e % part;
                if d0 + dl < dk {
                    qg[(cube * 64usize + i) * dk + d0 + dl] = qs[i * ps + dl] * gs[i].exp();
                }
            }
        }
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..4usize {
            let i = ty + 16usize * a;
            let j = tx + 16usize * bb;
            let mut x = f32::new(0.0f32);
            if i >= j {
                x = acc[a * 4usize + bb] * (gs[i] - gs[j]).exp();
            }
            pm[i * 65usize + j] = x;
        }
    }
    sync_cube();

    // dv_local = P^T dO, the thread's rows ty + 16 a and columns tx + 16 b, dO streamed through
    // `ks` 16 rows at a time (and written in the chunked layout on the way).
    let mut o = Array::<f32>::new(4usize * nbv);
    #[unroll]
    for x in 0..4usize * nbv {
        o[x] = f32::new(0.0f32);
    }
    for i0 in 0..4usize {
        #[unroll]
        for m_ in 0..comptime![(16usize * dv).div_ceil(256usize)] {
            let e = tid + 256usize * m_;
            if e < 16usize * dv {
                let i = i0 * 16usize + e / dv;
                let col = e % dv;
                let mut x = f32::new(0.0f32);
                if i < count {
                    x = d_out[((first + i) * hh + h) * dv + col];
                }
                ks[e] = x;
                d_o[(cube * 64usize + i) * dv + col] = x;
            }
        }
        sync_cube();
        for ii in 0..16usize {
            let i = i0 * 16usize + ii;
            let mut pv = Array::<f32>::new(4usize);
            #[unroll]
            for a in 0..4usize {
                pv[a] = pm[i * 65usize + ty + 16usize * a];
            }
            #[unroll]
            for bb in 0..nbv {
                let col = tx + 16usize * bb;
                let mut dd = f32::new(0.0f32);
                if col < dv {
                    dd = ks[ii * dv + col];
                }
                #[unroll]
                for a in 0..4usize {
                    o[a * nbv + bb] += pv[a] * dd;
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for a in 0..4usize {
        let j = ty + 16usize * a;
        #[unroll]
        for bb in 0..nbv {
            let col = tx + 16usize * bb;
            if col < dv {
                dv_local[(cube * 64usize + j) * dv + col] = o[a * nbv + bb];
            }
        }
    }
}

/// Backward, per chunk: `dV_b = T^T dV'`, the values' gradient `dV_b beta` (written in the
/// values' dtype and layout), and `sum_v dV_b V`, a part of `beta`'s gradient.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dvb_kernel<E: Float>(
    tmat: &Tensor<f32>,
    dvn: &Tensor<f32>,
    v: &Tensor<E>,
    beta: &Tensor<f32>,
    dv_out: &mut Tensor<E>,
    dvb: &mut Tensor<f32>,
    dbeta_v: &mut Tensor<f32>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    #[comptime] dv: usize,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    let dvs = comptime![dv + 1usize];
    let nbv = comptime![dv.div_ceil(16usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    let mut tm = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut ds = Shared::<[f32]>::new_slice(64usize * dvs);
    let mut bs = Shared::<[f32]>::new_slice(64usize);
    let mut red = Shared::<[f32]>::new_slice(1024usize);

    #[unroll]
    for m_ in 0..comptime![(4096usize).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 4096usize {
            tm[(e / 64usize) * 65usize + e % 64usize] = tmat[cube * 4096usize + e];
        }
    }
    #[unroll]
    for m_ in 0..comptime![(64usize * dv).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 64usize * dv {
            ds[(e / dv) * dvs + e % dv] = dvn[cube * 64usize * dv + e];
        }
    }
    if tid < 64usize {
        let mut x = f32::new(0.0f32);
        if tid < count {
            x = beta[(first + tid) * hh + h];
        }
        bs[tid] = x;
    }
    sync_cube();

    let mut acc = Array::<f32>::new(4usize * nbv);
    #[unroll]
    for x in 0..4usize * nbv {
        acc[x] = f32::new(0.0f32);
    }
    for i in 0..64usize {
        let mut ti = Array::<f32>::new(4usize);
        #[unroll]
        for a in 0..4usize {
            ti[a] = tm[i * 65usize + ty + 16usize * a];
        }
        #[unroll]
        for bb in 0..nbv {
            let d = tx + 16usize * bb;
            let mut x = f32::new(0.0f32);
            if d < dv {
                x = ds[i * dvs + d];
            }
            #[unroll]
            for a in 0..4usize {
                acc[a * nbv + bb] += ti[a] * x;
            }
        }
    }
    #[unroll]
    for a in 0..4usize {
        let j = ty + 16usize * a;
        let mut part = f32::new(0.0f32);
        #[unroll]
        for bb in 0..nbv {
            let d = tx + 16usize * bb;
            if d < dv {
                let x = acc[a * nbv + bb];
                dvb[(cube * 64usize + j) * dv + d] = x;
                if j < count {
                    let idx = ((first + j) * hh + h) * dv + d;
                    dv_out[idx] = E::cast_from(x * bs[j]);
                    part += x * f32::cast_from(v[idx]);
                }
            }
        }
        red[j * 16usize + tx] = part;
    }
    sync_cube();
    if tid < 64usize {
        let mut x = f32::new(0.0f32);
        for y in 0..16usize {
            x += red[tid * 16usize + y];
        }
        dbeta_v[cube * 64usize + tid] = x;
    }
}

/// Backward, per chunk, the products with the state and its gradient (inner dimension Dv):
/// `dQg = dO S^T`, `dkt = V' dS^T`, `dKbg = -dV_b S^T` (which is `T^T dW`), and `<S, dS>`. The
/// operands are staged 32 columns at a time as vectors of 4 (rows padded to 9 vectors), so that
/// each thread reads 4 steps of the inner products per load.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dstate_kernel(
    d_o: &Tensor<f32>,
    v_new: &Tensor<f32>,
    dvb: &Tensor<f32>,
    states: &Tensor<f32>,
    ds_next: &Tensor<f32>,
    dqg: &mut Tensor<f32>,
    dkt: &mut Tensor<f32>,
    dkbg: &mut Tensor<f32>,
    s_ds: &mut Tensor<f32>,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
) {
    let nbk = comptime![dk.div_ceil(16usize)];
    let dkp = comptime![dk.div_ceil(16usize) * 16usize];
    let nvb = comptime![dv.div_ceil(32usize)];
    let cube = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    let mut so: Shared<[V4]> = Shared::new_slice(64usize * 9usize);
    let mut sv: Shared<[V4]> = Shared::new_slice(64usize * 9usize);
    let mut sd: Shared<[V4]> = Shared::new_slice(64usize * 9usize);
    let mut ss: Shared<[V4]> = Shared::new_slice(dkp * 9usize);
    let mut sz: Shared<[V4]> = Shared::new_slice(dkp * 9usize);
    let mut acc1 = Array::<f32>::new(4usize * nbk);
    let mut acc2 = Array::<f32>::new(4usize * nbk);
    let mut acc3 = Array::<f32>::new(4usize * nbk);
    #[unroll]
    for x in 0..4usize * nbk {
        acc1[x] = f32::new(0.0f32);
        acc2[x] = f32::new(0.0f32);
        acc3[x] = f32::new(0.0f32);
    }
    let mut part = f32::new(0.0f32);
    for vb in 0..nvb {
        // 64 rows x 8 vectors of dO, V', dV_b; dkp rows x 8 vectors of S, dS.
        #[unroll]
        for m in 0..2usize {
            let e = tid + 256usize * m;
            let i = e / 8usize;
            let v4 = e % 8usize;
            let mut x = V4::empty();
            let mut y = V4::empty();
            let mut z = V4::empty();
            #[unroll]
            for r in 0..4usize {
                let col = vb * 32usize + 4usize * v4 + r;
                let mut xv = f32::new(0.0f32);
                let mut yv = f32::new(0.0f32);
                let mut zv = f32::new(0.0f32);
                if col < dv {
                    let idx = (cube * 64usize + i) * dv + col;
                    xv = d_o[idx];
                    yv = v_new[idx];
                    zv = dvb[idx];
                }
                x.insert(r, xv);
                y.insert(r, yv);
                z.insert(r, zv);
            }
            so[i * 9usize + v4] = x;
            sv[i * 9usize + v4] = y;
            sd[i * 9usize + v4] = z;
        }
        #[unroll]
        for m in 0..comptime![(dkp * 8usize).div_ceil(256usize)] {
            let e = tid + 256usize * m;
            if e < dkp * 8usize {
                let kk = e / 8usize;
                let v4 = e % 8usize;
                let mut x = V4::empty();
                let mut y = V4::empty();
                #[unroll]
                for r in 0..4usize {
                    let col = vb * 32usize + 4usize * v4 + r;
                    let mut xv = f32::new(0.0f32);
                    let mut yv = f32::new(0.0f32);
                    if col < dv && kk < dk {
                        let idx = (cube * dk + kk) * dv + col;
                        xv = states[idx];
                        yv = ds_next[idx];
                    }
                    part += xv * yv;
                    x.insert(r, xv);
                    y.insert(r, yv);
                }
                ss[kk * 9usize + v4] = x;
                sz[kk * 9usize + v4] = y;
            }
        }
        sync_cube();
        for v4 in 0..8usize {
            let mut o = Array::<V4>::new(4usize);
            let mut x = Array::<V4>::new(4usize);
            let mut d = Array::<V4>::new(4usize);
            #[unroll]
            for a in 0..4usize {
                let row = (ty + 16usize * a) * 9usize + v4;
                o[a] = so[row];
                x[a] = sv[row];
                d[a] = sd[row];
            }
            #[unroll]
            for bb in 0..nbk {
                let row = (tx + 16usize * bb) * 9usize + v4;
                let s1 = ss[row];
                let s2 = sz[row];
                #[unroll]
                for r in 0..4usize {
                    #[unroll]
                    for a in 0..4usize {
                        acc1[a * nbk + bb] += o[a].extract(r) * s1.extract(r);
                        acc2[a * nbk + bb] += x[a].extract(r) * s2.extract(r);
                        acc3[a * nbk + bb] -= d[a].extract(r) * s1.extract(r);
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..nbk {
            let kk = tx + 16usize * bb;
            if kk < dk {
                let idx = (cube * 64usize + ty + 16usize * a) * dk + kk;
                dqg[idx] = acc1[a * nbk + bb];
                dkt[idx] = acc2[a * nbk + bb];
                dkbg[idx] = acc3[a * nbk + bb];
            }
        }
    }
    // Each unit's part of `<S, dS>`, summed in order where `dO` was (the loop's last barrier is
    // behind every read of it). With a reduction array of its own, at exactly 64 KiB, the kernel
    // did not launch on the R9700, where kernels declaring exactly 64 KiB of arrays do; what
    // refused it was not looked into.
    let mut slot = V4::empty();
    slot.insert(0usize, part);
    so[tid] = slot;
    sync_cube();
    if tid == 0usize {
        let mut x = f32::new(0.0f32);
        for y in 0..256usize {
            x += so[y].extract(0usize);
        }
        s_ds[cube] = x;
    }
}

/// Backward, per chunk, the attention part: `dP = dO V'^T` (`i >= j`), the gate's gradient
/// from `P` (row sums minus column sums of `dP P`), `dQ = dPe K` and `dK = dPe^T Q` with
/// `dPe = dP exp(G_i - G_j)`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dattn_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    gcum: &Tensor<f32>,
    d_o: &Tensor<f32>,
    v_new: &Tensor<f32>,
    dq_attn: &mut Tensor<f32>,
    dk_attn: &mut Tensor<f32>,
    dg_p: &mut Tensor<f32>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    scale: f32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] l2norm: bool,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    // Queries and keys a part of at most 64 columns at a time, rows padded to `part + 1`.
    let part = comptime![if dk > 64usize {
        dk.div_ceil(2usize)
    } else {
        dk
    }];
    let parts = comptime![dk.div_ceil(part)];
    let ps = comptime![part + 1usize];
    let nbk = comptime![dk.div_ceil(16usize)];
    let nvb = comptime![dv.div_ceil(32usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    // A block of dO and of V' (64 x 33 each), then a part of the queries and of the keys; `xa`
    // holds `dP P` between the two passes over the parts.
    let mut xa = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut xb = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut dpm = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut gs = Shared::<[f32]>::new_slice(64usize);
    let mut norm_q = Shared::<[f32]>::new_slice(64usize);
    let mut norm_k = Shared::<[f32]>::new_slice(64usize);

    if tid < 64usize {
        gs[tid] = gcum[cube * 64usize + tid];
    }
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for x in 0..16usize {
        acc[x] = f32::new(0.0f32);
    }
    for vb in 0..nvb {
        #[unroll]
        for m_ in 0..comptime![(2048usize).div_ceil(256usize)] {
            let e = tid + 256usize * m_;
            if e < 2048usize {
                let i = e / 32usize;
                let vv = e % 32usize;
                let col = vb * 32usize + vv;
                let mut x = f32::new(0.0f32);
                let mut y = f32::new(0.0f32);
                if col < dv {
                    let idx = (cube * 64usize + i) * dv + col;
                    x = d_o[idx];
                    y = v_new[idx];
                }
                xa[i * 33usize + vv] = x;
                xb[i * 33usize + vv] = y;
            }
        }
        sync_cube();
        for vv in 0..32usize {
            let mut o = Array::<f32>::new(4usize);
            let mut x = Array::<f32>::new(4usize);
            #[unroll]
            for a in 0..4usize {
                o[a] = xa[(ty + 16usize * a) * 33usize + vv];
                x[a] = xb[(tx + 16usize * a) * 33usize + vv];
            }
            #[unroll]
            for a in 0..4usize {
                #[unroll]
                for bb in 0..4usize {
                    acc[a * 4usize + bb] += o[a] * x[bb];
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..4usize {
            let i = ty + 16usize * a;
            let j = tx + 16usize * bb;
            let mut x = f32::new(0.0f32);
            if i >= j {
                x = acc[a * 4usize + bb];
            }
            dpm[i * 65usize + j] = x;
        }
    }
    row_norms::<E>(q, &mut norm_q, first, count, h, hh, scale, dk, l2norm);
    row_norms::<E>(
        k,
        &mut norm_k,
        first,
        count,
        h,
        hh,
        f32::new(1.0f32),
        dk,
        l2norm,
    );
    #[unroll]
    for x in 0..16usize {
        acc[x] = f32::new(0.0f32);
    }
    // Q K^T, the columns a part at a time, in order.
    for p in 0..parts {
        let d0 = p * part;
        sync_cube();
        load_key_part::<E>(q, &mut xa, &norm_q, first, count, h, hh, d0, part, dk);
        load_key_part::<E>(k, &mut xb, &norm_k, first, count, h, hh, d0, part, dk);
        for dl in 0..part {
            if d0 + dl < dk {
                let mut ai = Array::<f32>::new(4usize);
                let mut bj = Array::<f32>::new(4usize);
                #[unroll]
                for a in 0..4usize {
                    ai[a] = xa[(ty + 16usize * a) * ps + dl];
                    bj[a] = xb[(tx + 16usize * a) * ps + dl];
                }
                #[unroll]
                for a in 0..4usize {
                    #[unroll]
                    for bb in 0..4usize {
                        acc[a * 4usize + bb] += ai[a] * bj[bb];
                    }
                }
            }
        }
    }
    sync_cube();
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..4usize {
            let i = ty + 16usize * a;
            let j = tx + 16usize * bb;
            let mut m = f32::new(0.0f32);
            if i >= j {
                let decay = (gs[i] - gs[j]).exp();
                let dp = dpm[i * 65usize + j];
                m = dp * acc[a * 4usize + bb] * decay;
                dpm[i * 65usize + j] = dp * decay;
            }
            xa[i * 65usize + j] = m;
        }
    }
    sync_cube();
    if tid < 64usize {
        let mut rs = f32::new(0.0f32);
        let mut cs = f32::new(0.0f32);
        for x in 0..64usize {
            rs += xa[tid * 65usize + x];
            cs += xa[x * 65usize + tid];
        }
        dg_p[cube * 64usize + tid] = rs - cs;
    }
    let mut accq = Array::<f32>::new(4usize * nbk);
    let mut acck = Array::<f32>::new(4usize * nbk);
    #[unroll]
    for x in 0..4usize * nbk {
        accq[x] = f32::new(0.0f32);
        acck[x] = f32::new(0.0f32);
    }
    // dQ = dPe K and dK = dPe^T Q, the columns a part at a time: each sum over the tokens in
    // order, as before.
    for p in 0..parts {
        let d0 = p * part;
        sync_cube();
        load_key_part::<E>(q, &mut xa, &norm_q, first, count, h, hh, d0, part, dk);
        load_key_part::<E>(k, &mut xb, &norm_k, first, count, h, hh, d0, part, dk);
        for j in 0..64usize {
            let mut pe = Array::<f32>::new(4usize);
            let mut pt = Array::<f32>::new(4usize);
            #[unroll]
            for a in 0..4usize {
                pe[a] = dpm[(ty + 16usize * a) * 65usize + j];
                pt[a] = dpm[j * 65usize + ty + 16usize * a];
            }
            #[unroll]
            for bb in 0..nbk {
                let kk = tx + 16usize * bb;
                if kk >= d0 && kk < d0 + part && kk < dk {
                    let kv = xb[j * ps + kk - d0];
                    let qv = xa[j * ps + kk - d0];
                    #[unroll]
                    for a in 0..4usize {
                        accq[a * nbk + bb] += pe[a] * kv;
                        acck[a * nbk + bb] += pt[a] * qv;
                    }
                }
            }
        }
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..nbk {
            let kk = tx + 16usize * bb;
            if kk < dk {
                let idx = (cube * 64usize + ty + 16usize * a) * dk + kk;
                dq_attn[idx] = accq[a * nbk + bb];
                dk_attn[idx] = acck[a * nbk + bb];
            }
        }
    }
}

/// `acc += X[:, cols] Y[:, cols]^T` for one block of 32 columns of two chunked `[.., 64, depth]`
/// tensors, the thread's 4 x 4 tile (rows `ty + 16 a`, columns `tx + 16 b`), staged in `blk`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn rows_product(
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    blk: &mut Shared<[f32]>,
    acc: &mut Array<f32>,
    cube: usize,
    vb: usize,
    #[comptime] depth: usize,
) {
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    #[unroll]
    for m_ in 0..comptime![(2048usize).div_ceil(256usize)] {
        let e = tid + 256usize * m_;
        if e < 2048usize {
            let i = e / 32usize;
            let vv = e % 32usize;
            let col = vb * 32usize + vv;
            let mut xv = f32::new(0.0f32);
            let mut yv = f32::new(0.0f32);
            if col < depth {
                let idx = (cube * 64usize + i) * depth + col;
                xv = x[idx];
                yv = y[idx];
            }
            blk[i * 33usize + vv] = xv;
            blk[2112usize + i * 33usize + vv] = yv;
        }
    }
    sync_cube();
    for vv in 0..32usize {
        let mut o = Array::<f32>::new(4usize);
        let mut z = Array::<f32>::new(4usize);
        #[unroll]
        for a in 0..4usize {
            o[a] = blk[(ty + 16usize * a) * 33usize + vv];
            z[a] = blk[2112usize + (tx + 16usize * a) * 33usize + vv];
        }
        #[unroll]
        for a in 0..4usize {
            #[unroll]
            for bb in 0..4usize {
                acc[a * 4usize + bb] += o[a] * z[bb];
            }
        }
    }
    sync_cube();
}

/// Backward, per chunk, the WY part: `dA = -(dV_b U^T + dKbg W^T)` (`i > j`, which is
/// `-(T^T dT T^T)`), the gate's gradient from `A`, and from `A = beta (K K^T) decay` the keys'
/// gradient `dAe K beta + dAe^T (beta K)` and `beta`'s `sum_k (dAe K) K`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dwy_kernel<E: Float>(
    k: &Tensor<E>,
    gcum: &Tensor<f32>,
    beta: &Tensor<f32>,
    amat: &Tensor<f32>,
    dvb: &Tensor<f32>,
    dkbg: &Tensor<f32>,
    u: &Tensor<f32>,
    w: &Tensor<f32>,
    dk_a: &mut Tensor<f32>,
    dbeta_a: &mut Tensor<f32>,
    dg_a: &mut Tensor<f32>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] l2norm: bool,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    let dks = comptime![dk + 1usize];
    let nbk = comptime![dk.div_ceil(16usize)];
    let nvb = comptime![dv.div_ceil(32usize)];
    let nkb = comptime![dk.div_ceil(32usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let tx = tid % 16usize;
    let ty = tid / 16usize;
    // The blocks `rows_product` stages, then `dA A` (64 x 65) for the gate's sums, then the keys.
    let region = comptime![if 64usize * dks > 4224usize {
        64usize * dks
    } else {
        4224usize
    }];
    let mut ks = Shared::<[f32]>::new_slice(region);
    let mut dam = Shared::<[f32]>::new_slice(64usize * 65usize);
    let mut gs = Shared::<[f32]>::new_slice(64usize);
    let mut bs = Shared::<[f32]>::new_slice(64usize);
    let mut norm = Shared::<[f32]>::new_slice(64usize);
    let mut red = Shared::<[f32]>::new_slice(1024usize);

    if tid < 64usize {
        gs[tid] = gcum[cube * 64usize + tid];
        let mut x = f32::new(0.0f32);
        if tid < count {
            x = beta[(first + tid) * hh + h];
        }
        bs[tid] = x;
    }
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for x in 0..16usize {
        acc[x] = f32::new(0.0f32);
    }
    // dV_b U^T over Dv, then dKbg W^T over Dk.
    for vb in 0..nvb {
        rows_product(dvb, u, &mut ks, &mut acc, cube, vb, dv);
    }
    for kb in 0..nkb {
        rows_product(dkbg, w, &mut ks, &mut acc, cube, kb, dk);
    }
    #[unroll]
    for a in 0..4usize {
        #[unroll]
        for bb in 0..4usize {
            let i = ty + 16usize * a;
            let j = tx + 16usize * bb;
            let mut m = f32::new(0.0f32);
            let mut de = f32::new(0.0f32);
            if i > j {
                let da = f32::new(0.0f32) - acc[a * 4usize + bb];
                m = da * amat[cube * 4096usize + i * 64usize + j];
                de = da * (gs[i] - gs[j]).exp();
            }
            ks[i * 65usize + j] = m;
            dam[i * 65usize + j] = de;
        }
    }
    sync_cube();
    if tid < 64usize {
        let mut rs = f32::new(0.0f32);
        let mut cs = f32::new(0.0f32);
        for x in 0..64usize {
            rs += ks[tid * 65usize + x];
            cs += ks[x * 65usize + tid];
        }
        dg_a[cube * 64usize + tid] = rs - cs;
    }
    sync_cube();
    load_rows::<E>(
        k,
        &mut ks,
        &mut norm,
        first,
        count,
        h,
        hh,
        f32::new(1.0f32),
        dk,
        l2norm,
    );
    let mut acc1 = Array::<f32>::new(4usize * nbk);
    let mut acc2 = Array::<f32>::new(4usize * nbk);
    #[unroll]
    for x in 0..4usize * nbk {
        acc1[x] = f32::new(0.0f32);
        acc2[x] = f32::new(0.0f32);
    }
    for j in 0..64usize {
        let mut pe = Array::<f32>::new(4usize);
        let mut pt = Array::<f32>::new(4usize);
        let bj = bs[j];
        #[unroll]
        for a in 0..4usize {
            pe[a] = dam[(ty + 16usize * a) * 65usize + j];
            pt[a] = dam[j * 65usize + ty + 16usize * a] * bj;
        }
        #[unroll]
        for bb in 0..nbk {
            let kk = tx + 16usize * bb;
            let mut kv = f32::new(0.0f32);
            if kk < dk {
                kv = ks[j * dks + kk];
            }
            #[unroll]
            for a in 0..4usize {
                acc1[a * nbk + bb] += pe[a] * kv;
                acc2[a * nbk + bb] += pt[a] * kv;
            }
        }
    }
    #[unroll]
    for a in 0..4usize {
        let r = ty + 16usize * a;
        let mut part = f32::new(0.0f32);
        #[unroll]
        for bb in 0..nbk {
            let kk = tx + 16usize * bb;
            if kk < dk {
                dk_a[(cube * 64usize + r) * dk + kk] =
                    acc1[a * nbk + bb] * bs[r] + acc2[a * nbk + bb];
                part += acc1[a * nbk + bb] * ks[r * dks + kk];
            }
        }
        red[r * 16usize + tx] = part;
    }
    sync_cube();
    if tid < 64usize {
        let mut x = f32::new(0.0f32);
        for y in 0..16usize {
            x += red[tid * 16usize + y];
        }
        dbeta_a[cube * 64usize + tid] = x;
    }
}

/// Backward, per chunk, the sum of the parts: the queries' and keys' gradients (through the
/// l2norm when asked, in their dtype and layout), the gate's (the reverse cumulative sum of
/// `dG` within the chunk) and `beta`'s. One warp per token, eight tokens per warp: written for
/// planes of 32 units, which [`requirements`] asks of the device.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn combine_kernel<E: Float>(
    q: &Tensor<E>,
    k: &Tensor<E>,
    gcum: &Tensor<f32>,
    beta: &Tensor<f32>,
    dqg: &Tensor<f32>,
    dkt: &Tensor<f32>,
    dkbg: &Tensor<f32>,
    dq_attn: &Tensor<f32>,
    dk_attn: &Tensor<f32>,
    dk_a: &Tensor<f32>,
    s_ds: &Tensor<f32>,
    dbeta_v: &Tensor<f32>,
    dbeta_a: &Tensor<f32>,
    dg_p: &Tensor<f32>,
    dg_a: &Tensor<f32>,
    dq: &mut Tensor<E>,
    dk_out: &mut Tensor<E>,
    dg: &mut Tensor<f32>,
    dbeta: &mut Tensor<f32>,
    plan: &Tensor<u32>,
    seq_len: u32,
    n_chunks: u32,
    heads: u32,
    scale: f32,
    #[comptime] dk: usize,
    #[comptime] l2norm: bool,
    #[comptime] packed: bool,
    #[define(E)] _dtype: ElemType,
) {
    let nm = comptime![dk.div_ceil(32usize)];
    let cube = CUBE_POS_X as usize;
    let n = n_chunks as usize;
    let hh = heads as usize;
    let t_len = seq_len as usize;
    let c = cube % n;
    let bh = cube / n;
    let b = bh / hh;
    let h = bh % hh;
    let (first, count) = chunk_tokens(plan, b, c, t_len, packed);
    if packed && count == 0usize {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let lane = tid % 32usize;
    let warp = tid / 32usize;
    let mut rg = Shared::<[f32]>::new_slice(64usize);
    let mut rl = Shared::<[f32]>::new_slice(64usize);
    let mut rb = Shared::<[f32]>::new_slice(64usize);
    let g_last = gcum[cube * 64usize + 63usize];

    for j in 0..8usize {
        let i = warp + 8usize * j;
        let live = i < count;
        let raw = ((first + i) * hh + h) * dk;
        let chunked = (cube * 64usize + i) * dk;
        let mut qv = Array::<f32>::new(nm);
        let mut kv = Array::<f32>::new(nm);
        let mut sq = f32::new(0.0f32);
        let mut sk = f32::new(0.0f32);
        #[unroll]
        for m in 0..nm {
            let d = lane + 32usize * m;
            let mut x = f32::new(0.0f32);
            let mut y = f32::new(0.0f32);
            if live && d < dk {
                x = f32::cast_from(q[raw + d]);
                y = f32::cast_from(k[raw + d]);
            }
            qv[m] = x;
            kv[m] = y;
            sq += x * x;
            sk += y * y;
        }
        let sq = plane_sum(sq);
        let sk = plane_sum(sk);
        let mut invq = f32::new(1.0f32);
        let mut invk = f32::new(1.0f32);
        if l2norm {
            invq = f32::new(1.0f32) / (sq + f32::new(1e-6f32)).sqrt();
            invk = f32::new(1.0f32) / (sk + f32::new(1e-6f32)).sqrt();
        }
        let gi = gcum[cube * 64usize + i];
        let gamma = gi.exp();
        let lam = (g_last - gi).exp();
        let mut bi = f32::new(0.0f32);
        if live {
            bi = beta[(first + i) * hh + h];
        }
        let mut s_qg = f32::new(0.0f32);
        let mut s_bg = f32::new(0.0f32);
        let mut s_kt = f32::new(0.0f32);
        let mut dqh = Array::<f32>::new(nm);
        let mut dkk = Array::<f32>::new(nm);
        #[unroll]
        for m in 0..nm {
            let d = lane + 32usize * m;
            let mut a = f32::new(0.0f32);
            let mut bq = f32::new(0.0f32);
            if live && d < dk {
                let x = chunked + d;
                let qg_x = dqg[x];
                let kbg_x = dkbg[x];
                let kt_x = dkt[x];
                s_qg += qg_x * qv[m] * invq * scale;
                s_bg += kbg_x * kv[m] * invk;
                s_kt += kt_x * kv[m] * invk;
                a = (qg_x * gamma + dq_attn[x]) * scale;
                bq = dk_attn[x] + kt_x * lam + kbg_x * bi * gamma + dk_a[x];
            }
            dqh[m] = a;
            dkk[m] = bq;
        }
        let s_qg = plane_sum(s_qg);
        let s_bg = plane_sum(s_bg);
        let s_kt = plane_sum(s_kt);
        let lam_dlam = lam * s_kt;
        if lane == 0usize {
            let d_gamma = s_qg + bi * s_bg;
            rg[i] =
                dg_p[cube * 64usize + i] + dg_a[cube * 64usize + i] + d_gamma * gamma - lam_dlam;
            rl[i] = lam_dlam;
            rb[i] = dbeta_v[cube * 64usize + i] + gamma * s_bg + dbeta_a[cube * 64usize + i];
        }
        let mut pq = f32::new(0.0f32);
        let mut pk = f32::new(0.0f32);
        #[unroll]
        for m in 0..nm {
            pq += qv[m] * invq * dqh[m];
            pk += kv[m] * invk * dkk[m];
        }
        let pq = plane_sum(pq);
        let pk = plane_sum(pk);
        #[unroll]
        for m in 0..nm {
            let d = lane + 32usize * m;
            if live && d < dk {
                let mut x = dqh[m];
                let mut y = dkk[m];
                if l2norm {
                    x = invq * (x - qv[m] * invq * pq);
                    y = invk * (y - kv[m] * invk * pk);
                }
                dq[raw + d] = E::cast_from(x);
                dk_out[raw + d] = E::cast_from(y);
            }
        }
    }
    sync_cube();
    if tid == 0usize {
        let mut tail = g_last.exp() * s_ds[cube];
        for x in 0..64usize {
            tail += rl[x];
        }
        rg[63usize] += tail;
        let mut acc = f32::new(0.0f32);
        for x in 0..64usize {
            let y = 63usize - x;
            acc += rg[y];
            rg[y] = acc;
        }
    }
    sync_cube();
    if tid < count {
        dg[(first + tid) * hh + h] = rg[tid];
        dbeta[(first + tid) * hh + h] = rb[tid];
    }
}

/// Counts one kernel launch in `probe::kernel_launches`.
fn launched() {
    probe::KERNEL_LAUNCHES.fetch_add(1, Ordering::SeqCst);
}

/// Counts one launch of a kernel on tensor cores, in `probe::kernel_launches` and
/// `probe::tensor_core_launches`.
fn launched_tc() {
    launched();
    probe::TENSOR_CORE_LAUNCHES.fetch_add(1, Ordering::SeqCst);
}

fn empty_like(reference: &CubeTensor, shape: Shape) -> CubeTensor {
    empty_with(reference, shape, DType::F32)
}

fn empty_with(reference: &CubeTensor, shape: Shape, dtype: DType) -> CubeTensor {
    empty_device_contiguous_dtype(
        reference.client.clone(),
        reference.device.clone(),
        shape,
        dtype,
    )
}

/// How one call's tokens fall into chunks.
struct Layout {
    /// The inputs' `[B, T, H, Dk, Dv]`.
    b: usize,
    t: usize,
    h: usize,
    dk: usize,
    dv: usize,
    /// Chunks per batch element and head: `ceil(T / 64)`; packed, the most chunks `S` sequences
    /// over `T` tokens can need, `ceil(T / 64) + S - 1`.
    n: usize,
    /// The sequences, one state each: `B`, or `S` packed.
    seqs: usize,
    /// Packed: the plan of [`plan_kernel`], the chunk offsets `[S + 1]` and each chunk's first
    /// token and count of tokens `[2 n]`; unpacked, one-element placeholders.
    offsets: CubeTensor,
    plan: CubeTensor,
    packed: bool,
}

/// The most chunks `S` sequences over `T` tokens can take, each chunked on its own:
/// `sum ceil(len / 64) <= ceil(T / 64) + S - 1`.
fn max_chunks(t: usize, sequences: usize) -> usize {
    t.div_ceil(CHUNK) + sequences.saturating_sub(1)
}

/// The layout of a call over `q` `[B, T, H, Dk]` and `v`, launching [`plan_kernel`] for packed
/// sequences.
fn layout(q: &CubeTensor, v: &CubeTensor, sequences: Sequences<CubeBackend>) -> Layout {
    let [b, t, h, dk] = q.shape().dims::<4>();
    let dv = v.shape()[3];
    let placeholder = || empty_with(q, Shape::new([1]), DType::U32);
    match sequences {
        Sequences::Batch => Layout {
            b,
            t,
            h,
            dk,
            dv,
            n: t.div_ceil(CHUNK),
            seqs: b,
            offsets: placeholder(),
            plan: placeholder(),
            packed: false,
        },
        Sequences::Packed(cu_seqlens) => {
            let cu_seqlens = into_contiguous(cu_seqlens);
            let seqs = cu_seqlens.shape()[0] - 1;
            let n = max_chunks(t, seqs);
            let offsets = empty_with(q, Shape::new([seqs + 1]), DType::U32);
            let plan = empty_with(q, Shape::new([2 * n]), DType::U32);
            let dtype = dtype_to_storage_type(cu_seqlens.dtype);
            launched();
            plan_kernel::launch(
                &q.client.clone(),
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(THREADS),
                cu_seqlens.into_tensor_arg(),
                offsets.clone().into_tensor_arg(),
                plan.clone().into_tensor_arg(),
                seqs as u32,
                t as u32,
                n as u32,
                dtype,
            );
            Layout {
                b,
                t,
                h,
                dk,
                dv,
                n,
                seqs,
                offsets,
                plan,
                packed: true,
            }
        }
    }
}

impl Layout {
    /// `[B, H, N, C, depth]`, the chunked layout of the intermediates.
    fn chunked(&self, depth: usize) -> Shape {
        Shape::new([self.b, self.h, self.n, CHUNK, depth])
    }

    /// `[B, H, N, C]`.
    fn per_token(&self) -> Shape {
        Shape::new([self.b, self.h, self.n, CHUNK])
    }

    /// One cube per chunk of each batch element and head.
    fn per_chunk(&self) -> (CubeCount, CubeDim) {
        (
            CubeCount::Static((self.b * self.h * self.n) as u32, 1, 1),
            CubeDim::new_1d(THREADS),
        )
    }

    /// One cube per sequence, head and block of `BV` state columns.
    fn per_state(&self) -> (CubeCount, CubeDim) {
        (
            CubeCount::Static(self.dv.div_ceil(BV) as u32, (self.seqs * self.h) as u32, 1),
            CubeDim::new_1d(THREADS),
        )
    }
}

/// The state passing, forward: the state entering each chunk `[B, H, N, Dk, Dv]`, `V'`
/// `[B, H, N, C, Dv]`, and the final states, from `kt`, `W` `[B, H, N, C, Dk]`, `U`
/// `[B, H, N, C, Dv]`, `exp(G_last)` `[B, H, N]` and the initial states.
fn state_forward(
    l: &Layout,
    kt: CubeTensor,
    w: CubeTensor,
    u: CubeTensor,
    gl: CubeTensor,
    initial_state: CubeTensor,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let states = empty_like(&w, Shape::new([l.b, l.h, l.n, l.dk, l.dv]));
    let v_new = empty_like(&w, l.chunked(l.dv));
    let last = empty_like(&w, Shape::new([l.seqs, l.h, l.dk, l.dv]));
    let (count, dim) = l.per_state();
    let client = w.client.clone();
    let small = super::probe::small_state_forced()
        || client.properties().hardware.max_shared_memory_size < STATE_FORWARD_BYTES;
    launched();
    macro_rules! args {
        ($launch:expr) => {
            $launch(
                &client,
                count,
                dim,
                kt.into_tensor_arg(),
                w.into_tensor_arg(),
                u.into_tensor_arg(),
                gl.into_tensor_arg(),
                initial_state.into_tensor_arg(),
                l.offsets.clone().into_tensor_arg(),
                states.clone().into_tensor_arg(),
                v_new.clone().into_tensor_arg(),
                last.clone().into_tensor_arg(),
                l.n as u32,
                l.h as u32,
                l.dk,
                l.dv,
                l.packed,
            )
        };
    }
    if l.dk > wide::HALF {
        args!(wide::state_forward_wide_kernel::launch);
    } else if small {
        args!(state_forward_small_kernel::launch);
    } else {
        args!(state_forward_kernel::launch);
    }
    (states, v_new, last)
}

/// The state passing, backward: the gradient of the state leaving each chunk
/// `[B, H, N, Dk, Dv]`, `dV'` `[B, H, N, C, Dv]`, and the initial states' gradient.
#[allow(clippy::too_many_arguments)]
fn state_backward(
    l: &Layout,
    kt: CubeTensor,
    w: CubeTensor,
    qg: CubeTensor,
    d_o: CubeTensor,
    dv_local: CubeTensor,
    gl: CubeTensor,
    d_final_state: CubeTensor,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let ds_next = empty_like(&w, Shape::new([l.b, l.h, l.n, l.dk, l.dv]));
    let dvn = empty_like(&w, l.chunked(l.dv));
    let d_first = empty_like(&w, Shape::new([l.seqs, l.h, l.dk, l.dv]));
    let (count, dim) = l.per_state();
    let client = w.client.clone();
    let small = super::probe::small_state_forced()
        || client.properties().hardware.max_shared_memory_size < STATE_BACKWARD_BYTES;
    launched();
    macro_rules! args {
        ($launch:expr) => {
            $launch(
                &client,
                count,
                dim,
                kt.into_tensor_arg(),
                w.into_tensor_arg(),
                qg.into_tensor_arg(),
                d_o.into_tensor_arg(),
                dv_local.into_tensor_arg(),
                gl.into_tensor_arg(),
                d_final_state.into_tensor_arg(),
                l.offsets.clone().into_tensor_arg(),
                ds_next.clone().into_tensor_arg(),
                dvn.clone().into_tensor_arg(),
                d_first.clone().into_tensor_arg(),
                l.n as u32,
                l.h as u32,
                l.dk,
                l.dv,
                l.packed,
            )
        };
    }
    if l.dk > wide::HALF {
        args!(wide::state_backward_wide_kernel::launch);
    } else if small {
        args!(state_backward_small_kernel::launch);
    } else {
        args!(state_backward_kernel::launch);
    }
    (ds_next, dvn, d_first)
}

/// `exp(G_last)` per chunk, `[B, H, N, 1]`, contiguous. Past a sequence's last token `g` is
/// zero, so `G` at the chunk's last row is `G` at its last token.
fn state_decay(gcum: &CubeTensor) -> CubeTensor {
    type B = CubeBackend;
    into_contiguous(<B as FloatTensorOps<B>>::float_exp(<B as FloatTensorOps<
        B,
    >>::float_slice(
        gcum.clone(),
        &[
            Slice::from(..),
            Slice::from(..),
            Slice::from(..),
            Slice::from(CHUNK - 1..CHUNK),
        ],
    )))
}

/// The forward pass: the prep kernel, the state passing, the output kernel.
#[allow(clippy::too_many_arguments)]
fn forward_fused(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    initial_state: CubeTensor,
    sequences: Sequences<CubeBackend>,
    use_qk_l2norm: bool,
    scale: f32,
) -> (CubeTensor, CubeTensor) {
    let (q, k, v) = (into_contiguous(q), into_contiguous(k), into_contiguous(v));
    let l = layout(&q, &v, sequences);
    let p = prep(&l, &k, v, g, beta, use_qk_l2norm, false);
    let gl = state_decay(&p.gcum);
    let h0 = into_contiguous(reference::to_f32::<CubeBackend>(initial_state));
    let (states, v_new, last) = state_forward(&l, p.kt, p.w, p.u, gl, h0);
    let out = empty_with(&q, Shape::new([l.b, l.t, l.h, l.dv]), q.dtype);
    let dtype = dtype_to_storage_type(q.dtype);
    let (count, dim) = l.per_chunk();
    launched();
    launch_either!(
        l.dk > wide::HALF,
        output_kernel::launch,
        wide::output_wide_kernel::launch,
        &q.client.clone(),
        count,
        dim,
        q.into_tensor_arg(),
        k.into_tensor_arg(),
        p.gcum.into_tensor_arg(),
        states.into_tensor_arg(),
        v_new.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        l.t as u32,
        l.n as u32,
        l.h as u32,
        scale,
        l.dk,
        l.dv,
        use_qk_l2norm,
        l.packed,
        dtype,
    );
    (out, last)
}

/// What the prep kernel forms, per chunk, all f32: `W`, `U`, `kt` `[B, H, N, C, D]`, `G`
/// `[B, H, N, C]`, and for the backward pass `T` and `A` `[B, H, N, C, C]`.
struct Prep {
    w: CubeTensor,
    u: CubeTensor,
    kt: CubeTensor,
    gcum: CubeTensor,
    t: CubeTensor,
    a: CubeTensor,
}

fn prep(
    l: &Layout,
    k: &CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    use_qk_l2norm: bool,
    store_ta: bool,
) -> Prep {
    let g = into_contiguous(reference::to_f32::<CubeBackend>(g));
    let beta = into_contiguous(reference::to_f32::<CubeBackend>(beta));
    let w = empty_like(k, l.chunked(l.dk));
    let u = empty_like(k, l.chunked(l.dv));
    let kt = empty_like(k, l.chunked(l.dk));
    let gcum = empty_like(k, l.per_token());
    let ta = if store_ta {
        l.chunked(CHUNK)
    } else {
        Shape::new([1])
    };
    let tm = empty_like(k, ta.clone());
    let am = empty_like(k, ta);
    let (count, dim) = l.per_chunk();
    launched();
    prep_kernel::launch(
        &k.client.clone(),
        count,
        dim,
        k.clone().into_tensor_arg(),
        v.into_tensor_arg(),
        g.into_tensor_arg(),
        beta.into_tensor_arg(),
        w.clone().into_tensor_arg(),
        u.clone().into_tensor_arg(),
        kt.clone().into_tensor_arg(),
        gcum.clone().into_tensor_arg(),
        tm.clone().into_tensor_arg(),
        am.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        l.t as u32,
        l.n as u32,
        l.h as u32,
        l.dk,
        l.dv,
        use_qk_l2norm,
        store_ta,
        l.packed,
        dtype_to_storage_type(k.dtype),
    );
    Prep {
        w,
        u,
        kt,
        gcum,
        t: tm,
        a: am,
    }
}

/// The backward pass: the forward's prep and state passing again, then the kernels above.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn backward_fused(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    initial_state: CubeTensor,
    sequences: Sequences<CubeBackend>,
    d_out: CubeTensor,
    d_final_state: CubeTensor,
    use_qk_l2norm: bool,
    scale: f32,
) -> (
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
) {
    type B = CubeBackend;
    let (g_dtype, beta_dtype) = (g.dtype, beta.dtype);
    let (q, k, v) = (into_contiguous(q), into_contiguous(k), into_contiguous(v));
    let l = layout(&q, &v, sequences);
    let (t, h, dk, dv, n) = (l.t, l.h, l.dk, l.dv, l.n);
    let g = into_contiguous(reference::to_f32::<B>(g));
    let beta = into_contiguous(reference::to_f32::<B>(beta));
    let p = prep(&l, &k, v.clone(), g, beta.clone(), use_qk_l2norm, true);
    let gl = state_decay(&p.gcum);
    let h0 = into_contiguous(reference::to_f32::<B>(initial_state));
    let (states, v_new, _) =
        state_forward(&l, p.kt.clone(), p.w.clone(), p.u.clone(), gl.clone(), h0);

    let client = q.client.clone();
    let dtype = dtype_to_storage_type(q.dtype);
    let (count, dim) = l.per_chunk();
    let d_out = into_contiguous(reference::to_f32::<B>(d_out));
    let dv_local = empty_like(&q, l.chunked(dv));
    let qg = empty_like(&q, l.chunked(dk));
    let d_o = empty_like(&q, l.chunked(dv));
    let is_wide = dk > wide::HALF;
    launched();
    launch_either!(
        is_wide,
        dvlocal_kernel::launch,
        wide::dvlocal_wide_kernel::launch,
        &client,
        count.clone(),
        dim,
        q.clone().into_tensor_arg(),
        k.clone().into_tensor_arg(),
        p.gcum.clone().into_tensor_arg(),
        d_out.into_tensor_arg(),
        dv_local.clone().into_tensor_arg(),
        qg.clone().into_tensor_arg(),
        d_o.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        t as u32,
        n as u32,
        h as u32,
        scale,
        dk,
        dv,
        use_qk_l2norm,
        l.packed,
        dtype,
    );
    let (ds_next, dvn, d_initial) = state_backward(
        &l,
        p.kt,
        p.w.clone(),
        qg,
        d_o.clone(),
        dv_local,
        gl,
        into_contiguous(reference::to_f32::<B>(d_final_state)),
    );

    let dv_out = empty_with(&q, Shape::new([l.b, t, h, dv]), q.dtype);
    let dvb = empty_like(&q, l.chunked(dv));
    let dbeta_v = empty_like(&q, l.per_token());
    launched();
    dvb_kernel::launch(
        &client,
        count.clone(),
        dim,
        p.t.into_tensor_arg(),
        dvn.into_tensor_arg(),
        v.into_tensor_arg(),
        beta.clone().into_tensor_arg(),
        dv_out.clone().into_tensor_arg(),
        dvb.clone().into_tensor_arg(),
        dbeta_v.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        t as u32,
        n as u32,
        h as u32,
        dv,
        l.packed,
        dtype,
    );

    let dqg = empty_like(&q, l.chunked(dk));
    let dkt = empty_like(&q, l.chunked(dk));
    let dkbg = empty_like(&q, l.chunked(dk));
    let s_ds = empty_like(&q, Shape::new([l.b, h, n]));
    launched();
    launch_either!(
        is_wide,
        dstate_kernel::launch,
        wide::dstate_wide_kernel::launch,
        &client,
        count.clone(),
        dim,
        d_o.clone().into_tensor_arg(),
        v_new.clone().into_tensor_arg(),
        dvb.clone().into_tensor_arg(),
        states.into_tensor_arg(),
        ds_next.into_tensor_arg(),
        dqg.clone().into_tensor_arg(),
        dkt.clone().into_tensor_arg(),
        dkbg.clone().into_tensor_arg(),
        s_ds.clone().into_tensor_arg(),
        dk,
        dv,
    );

    let dq_attn = empty_like(&q, l.chunked(dk));
    let dk_attn = empty_like(&q, l.chunked(dk));
    let dg_p = empty_like(&q, l.per_token());
    launched();
    launch_either!(
        is_wide,
        dattn_kernel::launch,
        wide::dattn_wide_kernel::launch,
        &client,
        count.clone(),
        dim,
        q.clone().into_tensor_arg(),
        k.clone().into_tensor_arg(),
        p.gcum.clone().into_tensor_arg(),
        d_o.into_tensor_arg(),
        v_new.into_tensor_arg(),
        dq_attn.clone().into_tensor_arg(),
        dk_attn.clone().into_tensor_arg(),
        dg_p.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        t as u32,
        n as u32,
        h as u32,
        scale,
        dk,
        dv,
        use_qk_l2norm,
        l.packed,
        dtype,
    );

    let dk_a = empty_like(&q, l.chunked(dk));
    let dbeta_a = empty_like(&q, l.per_token());
    let dg_a = empty_like(&q, l.per_token());
    launched();
    launch_either!(
        is_wide,
        dwy_kernel::launch,
        wide::dwy_wide_kernel::launch,
        &client,
        count.clone(),
        dim,
        k.clone().into_tensor_arg(),
        p.gcum.clone().into_tensor_arg(),
        beta.clone().into_tensor_arg(),
        p.a.into_tensor_arg(),
        dvb.into_tensor_arg(),
        dkbg.clone().into_tensor_arg(),
        p.u.into_tensor_arg(),
        p.w.into_tensor_arg(),
        dk_a.clone().into_tensor_arg(),
        dbeta_a.clone().into_tensor_arg(),
        dg_a.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        t as u32,
        n as u32,
        h as u32,
        dk,
        dv,
        use_qk_l2norm,
        l.packed,
        dtype,
    );

    let dq = empty_with(&q, Shape::new([l.b, t, h, dk]), q.dtype);
    let dk_out = empty_with(&q, Shape::new([l.b, t, h, dk]), q.dtype);
    let dg = empty_like(&q, Shape::new([l.b, t, h]));
    let dbeta = empty_like(&q, Shape::new([l.b, t, h]));
    launched();
    combine_kernel::launch(
        &client,
        count,
        dim,
        q.into_tensor_arg(),
        k.into_tensor_arg(),
        p.gcum.into_tensor_arg(),
        beta.into_tensor_arg(),
        dqg.into_tensor_arg(),
        dkt.into_tensor_arg(),
        dkbg.into_tensor_arg(),
        dq_attn.into_tensor_arg(),
        dk_attn.into_tensor_arg(),
        dk_a.into_tensor_arg(),
        s_ds.into_tensor_arg(),
        dbeta_v.into_tensor_arg(),
        dbeta_a.into_tensor_arg(),
        dg_p.into_tensor_arg(),
        dg_a.into_tensor_arg(),
        dq.clone().into_tensor_arg(),
        dk_out.clone().into_tensor_arg(),
        dg.clone().into_tensor_arg(),
        dbeta.clone().into_tensor_arg(),
        l.plan.clone().into_tensor_arg(),
        t as u32,
        n as u32,
        h as u32,
        scale,
        dk,
        use_qk_l2norm,
        l.packed,
        dtype,
    );
    (
        dq,
        dk_out,
        dv_out,
        reference::to_dtype::<B>(dg, g_dtype),
        reference::to_dtype::<B>(dbeta, beta_dtype),
        d_initial,
    )
}

/// The backward pass on tensor cores, six kernels: `W`, `U` and the keys again from the `T` the
/// forward pass kept (or the forward's prep again, where it kept none), the forward's state
/// passing again, `dv_local` (and each query row's l2 normalisation factor), the state's gradient
/// passed back, then `tc_dqk_kernel` (all but the WY part, the queries' and the values' gradients
/// whole) and `tc_wy_kernel` (the WY part, the keys', the gate's and `beta`'s gradients). The
/// queries and the output's gradient are read where they are used, in `[B, T, H, D]`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn tc_backward(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    initial_state: CubeTensor,
    sequences: Sequences<CubeBackend>,
    saved: CubeTensor,
    d_out: CubeTensor,
    d_final_state: CubeTensor,
    use_qk_l2norm: bool,
    scale: f32,
) -> (
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
) {
    type B = CubeBackend;
    let (g_dtype, beta_dtype) = (g.dtype, beta.dtype);
    let (q, k, v) = (aligned(q), aligned(k), aligned(v));
    let l = layout(&q, &v, sequences);
    let (t, h, dk, dv, n) = (l.t, l.h, l.dk, l.dv, l.n);
    let g = into_contiguous(reference::to_f32::<B>(g));
    let beta = into_contiguous(reference::to_f32::<B>(beta));
    // The forward pass's T where it kept it; else T and the rest formed again.
    let p = if saved.shape() == l.chunked(CHUNK) && saved.dtype == q.dtype {
        tc_wu(&l, &k, &v, g, beta.clone(), aligned(saved), use_qk_l2norm)
    } else {
        tc_prep(&l, &k, &v, g, beta.clone(), use_qk_l2norm, true)
    };
    let h0 = aligned(reference::to_f32::<B>(initial_state));
    let (states, v_new, _) = tc_state_forward(&l, &p, h0);

    let client = q.client.clone();
    let dtype = q.dtype;
    let elem = dtype_to_storage_type(dtype);
    let (count, dim) = l.per_chunk();
    let d_out = aligned(reference::to_dtype::<B>(d_out, dtype));
    let dv_local = empty_with(&q, l.chunked(dv), dtype);
    // Each query row's factor, for the state passing's `gamma Q`: kept with the l2 norm only.
    let q_factor = if use_qk_l2norm {
        empty_like(&q, l.per_token())
    } else {
        empty_like(&q, Shape::new([1]))
    };
    launched_tc();
    // SAFETY (this and the per-chunk launches below): each cube reads its chunk's rows below the
    // chunk's count of tokens from the `[B, T, H, D]` tensors and its chunk of the chunked ones,
    // all allocated for the layout's chunks, and writes its chunk's rows.
    unsafe {
        tc::tc_dvlocal_kernel::launch_unchecked(
            &client,
            count.clone(),
            CubeDim::new_1d(tc::DVLOCAL_UNITS),
            q.clone().into_tensor_arg(),
            k.clone().into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            d_out.clone().into_tensor_arg(),
            dv_local.clone().into_tensor_arg(),
            q_factor.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            scale,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }

    let d_last = aligned(reference::to_f32::<B>(d_final_state));
    let ds_next = empty_with(&q, Shape::new([l.b, h, n, dk, dv]), dtype);
    let dvn = empty_with(&q, l.chunked(dv), dtype);
    let d_initial = empty_like(&q, Shape::new([l.seqs, h, dk, dv]));
    let state_count = CubeCount::Static(dv.div_ceil(tc::STATE_COLS) as u32, (l.seqs * h) as u32, 1);
    launched_tc();
    // SAFETY: as the forward state passing's; the queries' and the output gradient's rows it reads
    // are those of each chunk below its count of tokens, as the per-chunk kernels read them.
    unsafe {
        tc::tc_state_backward_kernel::launch_unchecked(
            &client,
            state_count,
            CubeDim::new_1d(tc::STATE_UNITS),
            p.kn.clone().into_tensor_arg(),
            p.w.clone().into_tensor_arg(),
            q.clone().into_tensor_arg(),
            q_factor.into_tensor_arg(),
            d_out.clone().into_tensor_arg(),
            dv_local.into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            d_last.into_tensor_arg(),
            l.offsets.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            ds_next.clone().into_tensor_arg(),
            dvn.clone().into_tensor_arg(),
            d_initial.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            scale,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }

    let dq = empty_with(&q, Shape::new([l.b, t, h, dk]), dtype);
    let dv_out = empty_with(&q, Shape::new([l.b, t, h, dv]), dtype);
    let dvb = empty_with(&q, l.chunked(dv), dtype);
    let dkbg = empty_with(&q, l.chunked(dk), dtype);
    let dk_part = empty_like(&q, l.chunked(dk));
    let rg_part = empty_like(&q, l.per_token());
    let rb_part = empty_like(&q, l.per_token());
    let tail = empty_like(&q, Shape::new([l.b, h, n]));
    launched_tc();
    unsafe {
        tc::tc_dqk_kernel::launch_unchecked(
            &client,
            count.clone(),
            dim,
            q.into_tensor_arg(),
            k.clone().into_tensor_arg(),
            v.into_tensor_arg(),
            beta.clone().into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            p.t.into_tensor_arg(),
            dvn.into_tensor_arg(),
            d_out.into_tensor_arg(),
            v_new.into_tensor_arg(),
            states.into_tensor_arg(),
            ds_next.into_tensor_arg(),
            dq.clone().into_tensor_arg(),
            dv_out.clone().into_tensor_arg(),
            dvb.clone().into_tensor_arg(),
            dkbg.clone().into_tensor_arg(),
            dk_part.clone().into_tensor_arg(),
            rg_part.clone().into_tensor_arg(),
            rb_part.clone().into_tensor_arg(),
            tail.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            scale,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }

    let dk_out = empty_with(&k, Shape::new([l.b, t, h, dk]), dtype);
    let dg = empty_like(&k, Shape::new([l.b, t, h]));
    let dbeta = empty_like(&k, Shape::new([l.b, t, h]));
    launched_tc();
    unsafe {
        tc::tc_wy_kernel::launch_unchecked(
            &client,
            count,
            dim,
            k.into_tensor_arg(),
            p.gcum.into_tensor_arg(),
            beta.into_tensor_arg(),
            dvb.into_tensor_arg(),
            p.u.into_tensor_arg(),
            dkbg.into_tensor_arg(),
            p.w.into_tensor_arg(),
            dk_part.into_tensor_arg(),
            rg_part.into_tensor_arg(),
            rb_part.into_tensor_arg(),
            tail.into_tensor_arg(),
            dk_out.clone().into_tensor_arg(),
            dg.clone().into_tensor_arg(),
            dbeta.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }
    (
        dq,
        dk_out,
        dv_out,
        reference::to_dtype::<B>(dg, g_dtype),
        reference::to_dtype::<B>(dbeta, beta_dtype),
        d_initial,
    )
}

/// Bytes of shared memory [`state_forward_kernel`] holds: 90 KiB. A device with less runs
/// [`state_forward_small_kernel`], 57 KiB.
const STATE_FORWARD_BYTES: usize = 16 * (128 * 17 + 64 * 32) + 8 * (128 * 16 + 64 * 16);
/// Bytes of shared memory [`state_forward_small_kernel`] holds.
const STATE_FORWARD_SMALL_BYTES: usize = 16 * (64 * 17 + 32 * 32) + 8 * (128 * 16 + 64 * 16);
/// Bytes of shared memory [`state_backward_kernel`] holds: 98 KiB. A device with less runs
/// [`state_backward_small_kernel`], 49 KiB.
const STATE_BACKWARD_BYTES: usize = 16 * (128 * 17 + 64 * 32) + 8 * (128 * 16 + 2 * 64 * 16);
/// Bytes of shared memory [`state_backward_small_kernel`] holds.
const STATE_BACKWARD_SMALL_BYTES: usize = 16 * (64 * 17) + 8 * (128 * 16 + 2 * 64 * 16);

/// Bytes of shared memory the kernels of a forward (or backward) pass hold at most, summed from
/// each kernel's `Shared` arrays: f32 4 bytes, `V2` 8, `V4` 16; the state passings counted as
/// [`state_forward_small_kernel`] and [`state_backward_small_kernel`], which run where
/// [`state_forward_kernel`] and [`state_backward_kernel`] do not fit. Heads up to 128 wide, the
/// forward holds at most 57 KiB (the output and the state passing), and the backward 63 KiB (the
/// products with the state), so that both run on a device with 64 KiB. Wider, the prep
/// kernel's rows grow with the width, to 97.5 KiB at `Dk = Dv = 256`, while the wide kernels hold
/// at most 86 KiB.
fn shared_bytes(dk: usize, dv: usize, backward: bool) -> usize {
    // A chunk's 64 rows padded to `depth + 1` columns, and its 64 x 64 blocks padded likewise.
    let rows = |depth: usize| 64 * (depth + 1);
    let square = 64 * 65;
    // The prep kernel holds `A` where the keys were.
    let prep = 4 * (rows(dk.max(dv)).max(square) + square + 3 * 64);
    let dvb = 4 * (square + rows(dv) + 64 + 1024);
    let combine = 4 * 3 * 64;
    let kernels = if dk > wide::HALF {
        // The wide kernels: a half of Dk (128 columns) at a time.
        let half = rows(wide::HALF);
        let state_forward = 16 * (128 * 17) + 8 * (256 * 16 + 64 * 16);
        let output = 4 * (half + half.max(16 * dv) + square + 3 * 64);
        let state_backward = 16 * (128 * 17) + 8 * (256 * 16 + 2 * 64 * 16);
        let dstate = 16 * (3 * 64 * 9 + 2 * wide::HALF * 9) + 4 * 256;
        let dattn = 4 * (2 * half + square + 3 * 64);
        let dwy = 4 * (4224 + 2 * square + half + 3 * 64 + 1024);
        if backward {
            vec![
                prep,
                state_forward,
                output,
                state_backward,
                dvb,
                dstate,
                dattn,
                dwy,
                combine,
            ]
        } else {
            vec![prep, state_forward, output]
        }
    } else {
        let state_forward = STATE_FORWARD_SMALL_BYTES;
        // The output kernel holds the keys in parts of at most 64 columns, then `P` and 16 rows
        // of the state or of V' in their place.
        let part = dk.div_ceil(if dk > 64 { 2 } else { 1 });
        let output = 4 * (rows(dk) + rows(part).max(square + 16 * dv) + 2 * 64);
        let state_backward = STATE_BACKWARD_SMALL_BYTES;
        let dstate = 16 * (3 * 64 * 9 + 2 * dk.div_ceil(16) * 16 * 9);
        // Both hold their parts of the queries and keys, and their staged blocks, in shared
        // regions they reuse from phase to phase.
        let dvlocal = 4 * (3 * square + 3 * 64);
        let dattn = 4 * (3 * square + 3 * 64);
        let dwy = 4 * (rows(dk).max(4224) + square + 3 * 64 + 1024);
        if backward {
            vec![
                prep,
                state_forward,
                output,
                dvlocal,
                state_backward,
                dvb,
                dstate,
                dattn,
                dwy,
                combine,
            ]
        } else {
            vec![prep, state_forward, output]
        }
    };
    kernels.into_iter().fold(0, usize::max)
}

/// What the kernels of a forward (or backward) pass over `[B, T, H, Dk, Dv]` ask of the device:
/// 256 units per cube; `B H N` cubes, one per chunk of each batch element and head, and the
/// state passings' `ceil(Dv / 32)` by `B H` (packed: `N` the most chunks the `S` sequences can
/// need, `S H` state rows; and the plan's one cube); the shared memory of [`shared_bytes`]; the
/// tensors of the kernel binding the most (`prep_kernel`'s 11 forward, `combine_kernel`'s 20
/// backward); vectors of four f32; and backward, planes of 32 units, which `combine_kernel` sums
/// over with `plane_sum`, one plane per token, as CUDA's warps.
pub(super) fn requirements(
    [b, t, h, dk, dv]: [usize; 5],
    packed: Option<usize>,
    backward: bool,
) -> Requirements {
    let (n, rows) = match packed {
        None => (t.div_ceil(CHUNK), b),
        Some(seqs) => (max_chunks(t, seqs), seqs),
    };
    let per_chunk = Requirements::new((THREADS, 1), (b * h * n, 1), if backward { 20 } else { 11 });
    let state = Requirements::new((THREADS, 1), (dv.div_ceil(BV), rows * h), 11);
    Requirements {
        shared_bytes: shared_bytes(dk, dv, backward),
        vector_size: 4,
        plane_width: backward.then_some(32),
        ..per_chunk.max(state)
    }
}

/// Whether the f32 kernels take a forward (or backward) pass over inputs of `dtype` and shape
/// `[B, T, H, Dk, Dv]` on the device `client` serves, with `packed` the number of packed
/// sequences and the dtype of their boundaries.
fn f32_kernels_take(
    client: &Client,
    dtype: DType,
    dims: [usize; 5],
    packed: Option<(usize, DType)>,
    backward: bool,
) -> bool {
    let [_, t, _, dk, dv] = dims;
    let mut dtypes = vec![dtype, DType::U32];
    dtypes.extend(packed.map(|(_, int)| int));
    dk <= MAX_KERNEL_HEAD_DIM
        && dv <= MAX_KERNEL_HEAD_DIM
        && (packed.is_none() || t <= i32::MAX as usize)
        && requirements(dims, packed.map(|(seqs, _)| seqs), backward).met_on(client, &dtypes)
}

/// Whether some kernels take a forward (or backward) pass, those on tensor cores or the f32
/// ones; the reference runs otherwise.
pub(super) fn kernels_take(
    client: &Client,
    dtype: DType,
    dims: [usize; 5],
    packed: Option<(usize, DType)>,
    backward: bool,
) -> bool {
    tensor_cores_take(client, dtype, dims, packed, backward)
        || !backward && wmma_take(client, dtype, dims, packed)
        || backward && wmma_backward_take(client, dtype, dims, packed)
        || f32_kernels_take(client, dtype, dims, packed, backward)
}

/// The head widths (`Dk` and `Dv`) the tensor-core kernels take.
fn tc_width(d: usize) -> bool {
    matches!(d, 32 | 64 | 128)
}

/// Whether the device has `mma.sync` m16n8k16 from `dtype` into f32, and `ldmatrix` for it.
fn tensor_cores(properties: &DeviceProperties, dtype: DType) -> bool {
    let elem = dtype_to_elem_type(dtype);
    let mma = MmaConfig {
        a_type: elem,
        b_type: elem,
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 8,
        k: 16,
    };
    properties.features.matmul.mma.contains(&mma)
        && properties.features.matmul.ldmatrix.contains(&elem)
}

/// Bytes of shared memory the tensor-core kernels of a forward (or backward) pass hold at most,
/// from each kernel's `Shared` arrays: tiles of 16-bit values, `64 x 65` f32 blocks.
fn tc_shared_bytes(dk: usize, dv: usize, backward: bool) -> usize {
    let tile = |rows: usize, cols: usize| 2 * rows * cols;
    let square = 4 * 64 * 65;
    let prep = tile(64, dk) + tile(64, dk.max(dv)) + tile(64, 64) + 2 * square + 4 * 3 * 64;
    let state_forward = 2 * tile(64, dk) + tile(dk, tc::STATE_COLS) + tile(64, tc::STATE_COLS);
    let output = 2 * tile(64, dk) + tile(dk, dv) + tile(64, dv) + 4 * 64;
    if !backward {
        return [prep, state_forward, output]
            .into_iter()
            .fold(0, usize::max);
    }
    // The WY kernel stages the products over `Dv` and `Dk` 64 columns at a time, the kernel for
    // all but the WY part those over `Dv` 32 at a time (two blocks of `S` and of `dS` at once).
    // `P^T dO` holds the queries' tile (where the output's gradient goes next) and the keys'.
    let (vb, kb) = (dv.min(64), dk.min(64));
    let small = |count: usize| 4 * 64 * count;
    let wu = tile(64, dk) + tile(64, dk.max(dv)) + tile(64, 64) + small(3);
    let dvlocal = tile(64, dk.max(dv)) + tile(64, dk) + small(1);
    let state_backward =
        2 * tile(64, dk) + tile(dk, tc::STATE_COLS) + 2 * tile(64, tc::STATE_COLS) + small(2);
    let dqk = 2 * tile(64, dk.max(dv))
        + 2 * tile(64, dv.min(32))
        + tile(64, dv)
        + tile(64, 64)
        + small(10)
        + 4 * (128 + 384);
    let wy =
        2 * tile(64, vb.max(kb)) + 2 * tile(64, dk) + tile(64, 64) + small(7) + 4 * (128 + 256);
    [prep, wu, state_forward, dvlocal, state_backward, dqk, wy]
        .into_iter()
        .fold(0, usize::max)
}

/// What the tensor-core kernels of a forward (or backward) pass over `[B, T, H, Dk, Dv]` ask
/// of the device: 256 units per cube for the per-chunk kernels (128 for `P^T dO`) and 128 for the
/// state passings, their cube counts (as [`requirements`] counts them), the shared memory of
/// [`tc_shared_bytes`], the tensors of the kernel binding the most, 16-byte vectors, and planes
/// of exactly 32 units, the warps whose lanes the tensor-core fragments are laid out over.
fn tc_requirements(
    [b, t, h, dk, dv]: [usize; 5],
    packed: Option<usize>,
    backward: bool,
) -> Requirements {
    let (n, rows) = match packed {
        None => (t.div_ceil(CHUNK), b),
        Some(seqs) => (max_chunks(t, seqs), seqs),
    };
    let per_chunk = Requirements::new(
        (tc::CHUNK_UNITS, 1),
        (b * h * n, 1),
        if backward { 20 } else { 10 },
    );
    let state = Requirements::new(
        (tc::STATE_UNITS, 1),
        (dv.div_ceil(tc::STATE_COLS), rows * h),
        if backward { 13 } else { 9 },
    );
    Requirements {
        shared_bytes: tc_shared_bytes(dk, dv, backward),
        vector_size: 8,
        plane_width: Some(32),
        ..per_chunk.max(state)
    }
}

/// Whether the tensor-core kernels take a forward (or backward) pass: bf16 or f16 inputs,
/// `Dk` and `Dv` of 32, 64 or 128, on a device with `mma` and `ldmatrix` for the dtype and what
/// [`tc_requirements`] lists.
pub(super) fn tensor_cores_take(
    client: &Client,
    dtype: DType,
    dims: [usize; 5],
    packed: Option<(usize, DType)>,
    backward: bool,
) -> bool {
    let [_, t, _, dk, dv] = dims;
    let mut dtypes = vec![dtype, DType::F32, DType::U32];
    dtypes.extend(packed.map(|(_, int)| int));
    matches!(dtype, DType::BF16 | DType::F16)
        && tc_width(dk)
        && tc_width(dv)
        && (packed.is_none() || t <= i32::MAX as usize)
        && tensor_cores(client.properties(), dtype)
        && tc_requirements(dims, packed.map(|(seqs, _)| seqs), backward).met_on(client, &dtypes)
}

/// `tensor` contiguous with its first element 16-byte aligned, as the tensor-core kernels read
/// it 16 bytes at a time: itself when it is, else a fresh copy.
fn aligned(tensor: CubeTensor) -> CubeTensor {
    let tensor = into_contiguous(tensor);
    if tensor.handle.offset_start.unwrap_or(0).is_multiple_of(16) {
        return tensor;
    }
    let (client, device, dtype) = (tensor.client.clone(), tensor.device.clone(), tensor.dtype);
    let copy = burn_cubecl::cubecl::std::tensor::into_contiguous(
        &client,
        tensor.binding(),
        dtype_to_storage_type(dtype),
    );
    CubeTensor::new(client, copy.handle, *copy.metadata, device, dtype)
}

/// What the tensor-core prep kernel forms, per chunk: `W`, `U`, the keys `K` `[B, H, N, C, D]`
/// and `T` `[B, H, N, C, C]` (for the backward pass) in the input dtype, `G` `[B, H, N, C]` f32.
struct TcPrep {
    w: CubeTensor,
    u: CubeTensor,
    kn: CubeTensor,
    gcum: CubeTensor,
    t: CubeTensor,
}

fn tc_prep(
    l: &Layout,
    k: &CubeTensor,
    v: &CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    use_qk_l2norm: bool,
    store_t: bool,
) -> TcPrep {
    let g = into_contiguous(reference::to_f32::<CubeBackend>(g));
    let beta = into_contiguous(reference::to_f32::<CubeBackend>(beta));
    let dtype = k.dtype;
    let w = empty_with(k, l.chunked(l.dk), dtype);
    let u = empty_with(k, l.chunked(l.dv), dtype);
    let kn = empty_with(k, l.chunked(l.dk), dtype);
    let gcum = empty_like(k, l.per_token());
    let t = if store_t {
        empty_with(k, l.chunked(CHUNK), dtype)
    } else {
        empty_with(k, Shape::new([8]), dtype)
    };
    let (count, dim) = l.per_chunk();
    launched_tc();
    // SAFETY: the kernel reads chunk rows below each chunk's count of tokens from the inputs and
    // writes the chunk's rows of the chunked tensors, all allocated for the layout's chunks.
    unsafe {
        tc::tc_prep_kernel::launch_unchecked(
            &k.client.clone(),
            count,
            dim,
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            g.into_tensor_arg(),
            beta.into_tensor_arg(),
            w.clone().into_tensor_arg(),
            u.clone().into_tensor_arg(),
            kn.clone().into_tensor_arg(),
            gcum.clone().into_tensor_arg(),
            t.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            l.t as u32,
            l.n as u32,
            l.h as u32,
            l.dk as u32,
            l.dv as u32,
            use_qk_l2norm,
            store_t,
            l.packed,
            dtype_to_storage_type(dtype),
        );
    }
    TcPrep { w, u, kn, gcum, t }
}

/// What [`tc_prep`] forms for the backward pass, from the `T` the forward pass kept.
fn tc_wu(
    l: &Layout,
    k: &CubeTensor,
    v: &CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    t: CubeTensor,
    use_qk_l2norm: bool,
) -> TcPrep {
    let dtype = k.dtype;
    let w = empty_with(k, l.chunked(l.dk), dtype);
    let u = empty_with(k, l.chunked(l.dv), dtype);
    let kn = empty_with(k, l.chunked(l.dk), dtype);
    let gcum = empty_like(k, l.per_token());
    let (count, dim) = l.per_chunk();
    launched_tc();
    // SAFETY: as the prep kernel's; `t` holds the layout's chunks.
    unsafe {
        tc::tc_wu_kernel::launch_unchecked(
            &k.client.clone(),
            count,
            dim,
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            g.into_tensor_arg(),
            beta.into_tensor_arg(),
            t.clone().into_tensor_arg(),
            w.clone().into_tensor_arg(),
            u.clone().into_tensor_arg(),
            kn.clone().into_tensor_arg(),
            gcum.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            l.t as u32,
            l.n as u32,
            l.h as u32,
            l.dk as u32,
            l.dv as u32,
            use_qk_l2norm,
            l.packed,
            dtype_to_storage_type(dtype),
        );
    }
    TcPrep { w, u, kn, gcum, t }
}

/// Bytes of shared memory the kernels of a forward (or backward) pass on RDNA4's matrix products
/// hold at most, from each kernel's `Shared` arrays: tiles of 16-bit values, `64 x 65` f32 blocks,
/// f32 rows. At `Dk = Dv = 128`, 57.25 KiB forward (the prep kernel) and 59.0 KiB backward (the
/// products with the states).
fn wmma_shared_bytes(dk: usize, dv: usize, backward: bool) -> usize {
    let tile = |rows: usize, cols: usize| 2 * rows * cols;
    let wide = dk.max(dv);
    let prep = tile(64, wide) + tile(64, 64) + 2 * 4 * 64 * 65 + 4 * 3 * 64;
    let state_forward = 2 * tile(64, dk) + tile(wmma::STATE_COLS, dk) + tile(32, 64);
    let output = tile(64, wide) + tile(dv, dk) + 4 * 64;
    let kernels = if backward {
        let dvlocal = tile(64, wide) + tile(64, dk) + 4 * 2 * 64;
        let state_backward = 2 * tile(64, dk) + tile(32, dk) + 2 * tile(32, 64) + 4 * 3 * 64;
        // The fourth region holds a block of 16 columns of dO, V', S and dS, or the keys.
        let dqk = 2 * tile(64, wide)
            + tile(64, 64)
            + tile(64, dk).max(tile(128, 16) + 2 * tile(dk, 16))
            + 4 * (10 * 64 + 128 + 8);
        // The third region holds the keys, or dAe and its transpose.
        let wy = 2 * tile(64, wide) + tile(64, dk).max(2 * tile(64, 64)) + 4 * (8 * 64 + 128);
        vec![prep, state_forward, dvlocal, state_backward, dqk, wy]
    } else {
        vec![prep, state_forward, output]
    };
    kernels.into_iter().fold(0, usize::max)
}

/// What the kernels of a forward (or backward) pass on RDNA4's matrix products over
/// `[B, T, H, Dk, Dv]` ask of the device: 256 units per cube for the per-chunk kernels and the
/// state passing backward (128 at `Dk = 32`), 128 for the forward's, their cube counts (as
/// [`requirements`] counts them), the shared memory of [`wmma_shared_bytes`], nine tensors
/// (backward 21 per chunk and 13 for the state passing), 16-byte vectors, and planes of exactly
/// 32 units, the waves the fragments are laid out over.
fn wmma_requirements(
    [b, t, h, dk, dv]: [usize; 5],
    packed: Option<usize>,
    backward: bool,
) -> Requirements {
    let (n, rows) = match packed {
        None => (t.div_ceil(CHUNK), b),
        Some(seqs) => (max_chunks(t, seqs), seqs),
    };
    // The backward's per-chunk kernels bind up to 21 tensors, its state passing 13.
    let per_chunk = Requirements::new(
        (wmma::CHUNK_UNITS, 1),
        (b * h * n, 1),
        if backward { 21 } else { 9 },
    );
    let state_units = if backward {
        wmma_bwd::state_backward_units(dk as u32)
    } else {
        wmma::STATE_UNITS
    };
    let state = Requirements::new(
        (state_units, 1),
        (dv.div_ceil(wmma::STATE_COLS), rows * h),
        if backward { 13 } else { 9 },
    );
    Requirements {
        shared_bytes: wmma_shared_bytes(dk, dv, backward),
        vector_size: 8,
        plane_width: Some(32),
        ..per_chunk.max(state)
    }
}

/// Whether the forward's kernels on RDNA4's matrix products (`cube/wmma.rs`) take a forward
/// pass: where those on tensor cores do not, from bf16 or f16 inputs with `Dk` and `Dv` of 32, 64
/// or 128, on a device whose 16 x 16 x 16 product has RDNA4's register layout and with what
/// [`wmma_requirements`] lists.
pub(super) fn wmma_take(
    client: &Client,
    dtype: DType,
    dims: [usize; 5],
    packed: Option<(usize, DType)>,
) -> bool {
    let [_, t, _, dk, dv] = dims;
    let mut dtypes = vec![dtype, DType::F32, DType::U32];
    dtypes.extend(packed.map(|(_, int)| int));
    matches!(dtype, DType::BF16 | DType::F16)
        && tc_width(dk)
        && tc_width(dv)
        && (packed.is_none() || t <= i32::MAX as usize)
        && !tensor_cores_take(client, dtype, dims, packed, false)
        && wmma_requirements(dims, packed.map(|(seqs, _)| seqs), false).met_on(client, &dtypes)
        && crate::wmma::rdna4_products(client, dtype)
}

/// Whether the kernels on RDNA4's matrix products (`cube/wmma.rs` and `cube/wmma_bwd.rs`) take a
/// backward pass: as [`wmma_take`] for the forward, where the tensor cores' backward does not
/// run, with what [`wmma_requirements`] lists for the backward.
pub(super) fn wmma_backward_take(
    client: &Client,
    dtype: DType,
    dims: [usize; 5],
    packed: Option<(usize, DType)>,
) -> bool {
    let [_, t, _, dk, dv] = dims;
    let mut dtypes = vec![dtype, DType::F32, DType::U32];
    dtypes.extend(packed.map(|(_, int)| int));
    matches!(dtype, DType::BF16 | DType::F16)
        && tc_width(dk)
        && tc_width(dv)
        && (packed.is_none() || t <= i32::MAX as usize)
        && !tensor_cores_take(client, dtype, dims, packed, true)
        && wmma_requirements(dims, packed.map(|(seqs, _)| seqs), true).met_on(client, &dtypes)
        && crate::wmma::rdna4_products(client, dtype)
}

/// Counts one launch of a kernel on RDNA4's matrix products, in `probe::kernel_launches` and
/// `probe::wmma_launches`.
fn launched_wmma() {
    launched();
    probe::WMMA_LAUNCHES.fetch_add(1, Ordering::SeqCst);
}

/// What the prep kernel on RDNA4's matrix products writes: `W` by rows `[B, H, N, C, Dk]`, `U`
/// and the keys transposed `[B, H, N, Dv, C]` and `[B, H, N, Dk, C]`, `G`; for the backward, the
/// keys and `U` by rows, `T^T` by rows `[B, H, N, C, C]` and `W^T` `[B, H, N, Dk, C]` as well.
struct WmmaPrep {
    w: CubeTensor,
    ut: CubeTensor,
    knt: CubeTensor,
    gcum: CubeTensor,
    kn: CubeTensor,
    ttr: CubeTensor,
    w_t: CubeTensor,
    u: CubeTensor,
}

/// The prep kernel of `cube/wmma.rs`, in its backward form where asked.
fn wmma_prep(
    l: &Layout,
    k: &CubeTensor,
    v: &CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    use_qk_l2norm: bool,
    backward: bool,
) -> WmmaPrep {
    let dtype = k.dtype;
    let client = k.client.clone();
    let w = empty_with(k, l.chunked(l.dk), dtype);
    let ut = empty_with(k, Shape::new([l.b, l.h, l.n, l.dv, CHUNK]), dtype);
    let knt = empty_with(k, Shape::new([l.b, l.h, l.n, l.dk, CHUNK]), dtype);
    let gcum = empty_like(k, l.per_token());
    // The outputs only the backward's prep writes: bound and unread in the forward.
    let (kn, ttr, w_t, u) = if backward {
        (
            empty_with(k, l.chunked(l.dk), dtype),
            empty_with(k, l.chunked(CHUNK), dtype),
            empty_with(k, Shape::new([l.b, l.h, l.n, l.dk, CHUNK]), dtype),
            empty_with(k, l.chunked(l.dv), dtype),
        )
    } else {
        let unbound = empty_with(k, Shape::new([8]), dtype);
        (unbound.clone(), unbound.clone(), unbound.clone(), unbound)
    };
    launched_wmma();
    // SAFETY: the kernel reads chunk rows below each chunk's count of tokens from the inputs and
    // writes the chunk's rows of the chunked tensors, all allocated for the layout's chunks (the
    // backward's outputs only in the backward form).
    unsafe {
        wmma::wmma_prep_kernel::launch_unchecked(
            &client,
            CubeCount::Static((l.b * l.h * l.n) as u32, 1, 1),
            CubeDim::new_1d(wmma::CHUNK_UNITS),
            k.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            g.into_tensor_arg(),
            beta.into_tensor_arg(),
            w.clone().into_tensor_arg(),
            ut.clone().into_tensor_arg(),
            knt.clone().into_tensor_arg(),
            gcum.clone().into_tensor_arg(),
            kn.clone().into_tensor_arg(),
            ttr.clone().into_tensor_arg(),
            w_t.clone().into_tensor_arg(),
            u.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            l.t as u32,
            l.n as u32,
            l.h as u32,
            l.dk as u32,
            l.dv as u32,
            use_qk_l2norm,
            l.packed,
            backward,
            dtype_to_storage_type(dtype),
        );
    }
    WmmaPrep {
        w,
        ut,
        knt,
        gcum,
        kn,
        ttr,
        w_t,
        u,
    }
}

/// The state passing of `cube/wmma.rs`: the state entering each chunk, transposed
/// `[B, H, N, Dv, Dk]`, and V' transposed `[B, H, N, Dv, C]`, in the input dtype; the final
/// states f32.
fn wmma_state_forward(
    l: &Layout,
    p: &WmmaPrep,
    initial_state: CubeTensor,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let dtype = p.w.dtype;
    let h0 = into_contiguous(reference::to_f32::<CubeBackend>(initial_state));
    let states = empty_with(&p.w, Shape::new([l.b, l.h, l.n, l.dv, l.dk]), dtype);
    let vnt = empty_with(&p.w, Shape::new([l.b, l.h, l.n, l.dv, CHUNK]), dtype);
    let last = empty_like(&p.w, Shape::new([l.seqs, l.h, l.dk, l.dv]));
    launched_wmma();
    // SAFETY: each cube walks the chunks `state_chunks` gives it, within the layout's chunks, and
    // its block of state columns, within `Dv` (a multiple of 32).
    unsafe {
        wmma::wmma_state_forward_kernel::launch_unchecked(
            &p.w.client.clone(),
            CubeCount::Static(
                l.dv.div_ceil(wmma::STATE_COLS) as u32,
                (l.seqs * l.h) as u32,
                1,
            ),
            CubeDim::new_1d(wmma::STATE_UNITS),
            p.knt.clone().into_tensor_arg(),
            p.w.clone().into_tensor_arg(),
            p.ut.clone().into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            h0.into_tensor_arg(),
            l.offsets.clone().into_tensor_arg(),
            states.clone().into_tensor_arg(),
            vnt.clone().into_tensor_arg(),
            last.clone().into_tensor_arg(),
            l.n as u32,
            l.h as u32,
            l.dk as u32,
            l.dv as u32,
            l.packed,
            dtype_to_storage_type(dtype),
        );
    }
    (states, vnt, last)
}

/// The forward pass on RDNA4's matrix products: the prep kernel, the state passing, the output
/// kernel of `cube/wmma.rs`. Returns the output and the final states.
#[allow(clippy::too_many_arguments)]
fn wmma_forward(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    initial_state: CubeTensor,
    sequences: Sequences<CubeBackend>,
    use_qk_l2norm: bool,
    scale: f32,
) -> (CubeTensor, CubeTensor) {
    let (q, k, v) = (aligned(q), aligned(k), aligned(v));
    let l = layout(&q, &v, sequences);
    let g = into_contiguous(reference::to_f32::<CubeBackend>(g));
    let beta = into_contiguous(reference::to_f32::<CubeBackend>(beta));
    let dtype = q.dtype;
    let client = q.client.clone();
    let p = wmma_prep(&l, &k, &v, g, beta, use_qk_l2norm, false);
    let (states, vnt, last) = wmma_state_forward(&l, &p, initial_state);
    let out = empty_with(&q, Shape::new([l.b, l.t, l.h, l.dv]), dtype);
    launched_wmma();
    // SAFETY: as the prep kernel's; rows of the output at or past a chunk's count are not
    // written.
    unsafe {
        wmma::wmma_output_kernel::launch_unchecked(
            &client,
            CubeCount::Static((l.b * l.h * l.n) as u32, 1, 1),
            CubeDim::new_1d(wmma::CHUNK_UNITS),
            q.into_tensor_arg(),
            k.into_tensor_arg(),
            p.gcum.into_tensor_arg(),
            states.into_tensor_arg(),
            vnt.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            l.t as u32,
            l.n as u32,
            l.h as u32,
            scale,
            l.dk as u32,
            l.dv as u32,
            use_qk_l2norm,
            l.packed,
            dtype_to_storage_type(dtype),
        );
    }
    (out, last)
}

/// The backward pass on RDNA4's matrix products (`cube/wmma_bwd.rs`): the prep kernel (its
/// backward form) and the state passing again, then `dv_local`, the state passing backward, the
/// products with the states and the WY part. Returns the gradients of the queries, keys, values,
/// gate, `beta` and initial state.
#[allow(clippy::too_many_arguments)]
fn wmma_backward(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    initial_state: CubeTensor,
    sequences: Sequences<CubeBackend>,
    d_out: CubeTensor,
    d_final_state: CubeTensor,
    use_qk_l2norm: bool,
    scale: f32,
) -> (
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
) {
    type B = CubeBackend;
    let (g_dtype, beta_dtype) = (g.dtype, beta.dtype);
    let (q, k, v) = (aligned(q), aligned(k), aligned(v));
    let l = layout(&q, &v, sequences);
    let (t, h, dk, dv, n) = (l.t, l.h, l.dk, l.dv, l.n);
    let g = into_contiguous(reference::to_f32::<B>(g));
    let beta = into_contiguous(reference::to_f32::<B>(beta));
    let p = wmma_prep(&l, &k, &v, g, beta.clone(), use_qk_l2norm, true);
    let (states, vnt, _) = wmma_state_forward(&l, &p, initial_state);

    let client = q.client.clone();
    let dtype = q.dtype;
    let elem = dtype_to_storage_type(dtype);
    let count = CubeCount::Static((l.b * h * n) as u32, 1, 1);
    let d_out = aligned(reference::to_dtype::<B>(d_out, dtype));
    let dvl_t = empty_with(&q, Shape::new([l.b, h, n, dv, CHUNK]), dtype);
    // Each query row's factor, for the state passing's `gamma Q`: kept with the l2 norm only.
    let q_factor = if use_qk_l2norm {
        empty_like(&q, l.per_token())
    } else {
        empty_like(&q, Shape::new([1]))
    };
    launched_wmma();
    // SAFETY (this and the per-chunk launches below): each cube reads its chunk's rows below the
    // chunk's count of tokens from the `[B, T, H, D]` tensors and its chunk of the chunked ones,
    // all allocated for the layout's chunks, and writes its chunk's rows.
    unsafe {
        wmma_bwd::wmma_dvlocal_kernel::launch_unchecked(
            &client,
            count.clone(),
            CubeDim::new_1d(wmma_bwd::FOUR_WAVES),
            q.clone().into_tensor_arg(),
            p.kn.clone().into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            d_out.clone().into_tensor_arg(),
            dvl_t.clone().into_tensor_arg(),
            q_factor.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            scale,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }

    let d_last = aligned(reference::to_f32::<B>(d_final_state));
    let dsn_t = empty_with(&q, Shape::new([l.b, h, n, dv, dk]), dtype);
    let dvn_t = empty_with(&q, Shape::new([l.b, h, n, dv, CHUNK]), dtype);
    let d_initial = empty_like(&q, Shape::new([l.seqs, h, dk, dv]));
    launched_wmma();
    // SAFETY: as the forward state passing's; the queries' and the output gradient's rows it reads
    // are those of each chunk below its count of tokens, as the per-chunk kernels read them.
    unsafe {
        wmma_bwd::wmma_state_backward_kernel::launch_unchecked(
            &client,
            CubeCount::Static(dv.div_ceil(wmma::STATE_COLS) as u32, (l.seqs * h) as u32, 1),
            CubeDim::new_1d(wmma_bwd::state_backward_units(dk as u32)),
            p.kn.clone().into_tensor_arg(),
            p.w_t.into_tensor_arg(),
            q.clone().into_tensor_arg(),
            q_factor.into_tensor_arg(),
            d_out.clone().into_tensor_arg(),
            dvl_t.into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            d_last.into_tensor_arg(),
            l.offsets.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            dsn_t.clone().into_tensor_arg(),
            dvn_t.clone().into_tensor_arg(),
            d_initial.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            scale,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }

    let dq = empty_with(&q, Shape::new([l.b, t, h, dk]), dtype);
    let dv_out = empty_with(&q, Shape::new([l.b, t, h, dv]), dtype);
    let dvb = empty_with(&q, l.chunked(dv), dtype);
    let dkbg = empty_with(&q, l.chunked(dk), dtype);
    let dk_part = empty_like(&q, l.chunked(dk));
    let rg_part = empty_like(&q, l.per_token());
    let rb_part = empty_like(&q, l.per_token());
    let tail = empty_like(&q, Shape::new([l.b, h, n]));
    let dim = CubeDim::new_1d(wmma_bwd::EIGHT_WAVES);
    launched_wmma();
    unsafe {
        wmma_bwd::wmma_dqk_kernel::launch_unchecked(
            &client,
            count.clone(),
            dim,
            q.into_tensor_arg(),
            v.into_tensor_arg(),
            beta.clone().into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            p.ttr.into_tensor_arg(),
            dvn_t.into_tensor_arg(),
            d_out.into_tensor_arg(),
            vnt.into_tensor_arg(),
            states.into_tensor_arg(),
            dsn_t.into_tensor_arg(),
            p.kn.into_tensor_arg(),
            p.knt.clone().into_tensor_arg(),
            dq.clone().into_tensor_arg(),
            dv_out.clone().into_tensor_arg(),
            dvb.clone().into_tensor_arg(),
            dkbg.clone().into_tensor_arg(),
            dk_part.clone().into_tensor_arg(),
            rg_part.clone().into_tensor_arg(),
            rb_part.clone().into_tensor_arg(),
            tail.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            scale,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }

    let dk_out = empty_with(&k, Shape::new([l.b, t, h, dk]), dtype);
    let dg = empty_like(&k, Shape::new([l.b, t, h]));
    let dbeta = empty_like(&k, Shape::new([l.b, t, h]));
    launched_wmma();
    unsafe {
        wmma_bwd::wmma_wy_kernel::launch_unchecked(
            &client,
            count,
            dim,
            k.into_tensor_arg(),
            p.knt.into_tensor_arg(),
            p.gcum.into_tensor_arg(),
            beta.into_tensor_arg(),
            dvb.into_tensor_arg(),
            p.u.into_tensor_arg(),
            dkbg.into_tensor_arg(),
            p.w.into_tensor_arg(),
            dk_part.into_tensor_arg(),
            rg_part.into_tensor_arg(),
            rb_part.into_tensor_arg(),
            tail.into_tensor_arg(),
            dk_out.clone().into_tensor_arg(),
            dg.clone().into_tensor_arg(),
            dbeta.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            t as u32,
            n as u32,
            h as u32,
            dk as u32,
            dv as u32,
            use_qk_l2norm,
            l.packed,
            elem,
        );
    }
    (
        dq,
        dk_out,
        dv_out,
        reference::to_dtype::<B>(dg, g_dtype),
        reference::to_dtype::<B>(dbeta, beta_dtype),
        d_initial,
    )
}

/// The tensor-core state passing, forward: the state entering each chunk `[B, H, N, Dk, Dv]`
/// and `V'` `[B, H, N, C, Dv]` in the input dtype, and the final states, f32.
fn tc_state_forward(
    l: &Layout,
    p: &TcPrep,
    h0: CubeTensor,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let dtype = p.w.dtype;
    let states = empty_with(&p.w, Shape::new([l.b, l.h, l.n, l.dk, l.dv]), dtype);
    let v_new = empty_with(&p.w, l.chunked(l.dv), dtype);
    let last = empty_like(&p.w, Shape::new([l.seqs, l.h, l.dk, l.dv]));
    let count = CubeCount::Static(
        l.dv.div_ceil(tc::STATE_COLS) as u32,
        (l.seqs * l.h) as u32,
        1,
    );
    launched_tc();
    // SAFETY: each cube walks the chunks `state_chunks` gives it, within the layout's chunks, and
    // its block of state columns, within `Dv` (a multiple of 32).
    unsafe {
        tc::tc_state_forward_kernel::launch_unchecked(
            &p.w.client.clone(),
            count,
            CubeDim::new_1d(tc::STATE_UNITS),
            p.kn.clone().into_tensor_arg(),
            p.w.clone().into_tensor_arg(),
            p.u.clone().into_tensor_arg(),
            p.gcum.clone().into_tensor_arg(),
            h0.into_tensor_arg(),
            l.offsets.clone().into_tensor_arg(),
            states.clone().into_tensor_arg(),
            v_new.clone().into_tensor_arg(),
            last.clone().into_tensor_arg(),
            l.n as u32,
            l.h as u32,
            l.dk as u32,
            l.dv as u32,
            l.packed,
            dtype_to_storage_type(dtype),
        );
    }
    (states, v_new, last)
}

/// The forward pass on tensor cores: the prep kernel, the state passing, the output kernel.
#[allow(clippy::too_many_arguments)]
fn tc_forward(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    g: CubeTensor,
    beta: CubeTensor,
    initial_state: CubeTensor,
    sequences: Sequences<CubeBackend>,
    use_qk_l2norm: bool,
    scale: f32,
    keep: bool,
) -> (CubeTensor, CubeTensor, Option<CubeTensor>) {
    let (q, k, v) = (aligned(q), aligned(k), aligned(v));
    let l = layout(&q, &v, sequences);
    let p = tc_prep(&l, &k, &v, g, beta, use_qk_l2norm, keep);
    let h0 = aligned(reference::to_f32::<CubeBackend>(initial_state));
    let (states, v_new, last) = tc_state_forward(&l, &p, h0);
    let out = empty_with(&q, Shape::new([l.b, l.t, l.h, l.dv]), q.dtype);
    let (count, dim) = l.per_chunk();
    launched_tc();
    // SAFETY: as the prep kernel's; rows of the output at or past a chunk's count are not
    // written.
    unsafe {
        tc::tc_output_kernel::launch_unchecked(
            &q.client.clone(),
            count,
            dim,
            q.clone().into_tensor_arg(),
            k.into_tensor_arg(),
            p.gcum.into_tensor_arg(),
            states.into_tensor_arg(),
            v_new.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            l.plan.clone().into_tensor_arg(),
            l.t as u32,
            l.n as u32,
            l.h as u32,
            scale,
            l.dk as u32,
            l.dv as u32,
            use_qk_l2norm,
            l.packed,
            dtype_to_storage_type(q.dtype),
        );
    }
    (out, last, keep.then_some(p.t))
}

/// `[B, T, H, Dk, Dv]` of the queries `[B, T, H, Dk]` and the values `[B, T, H, Dv]`, and the
/// packed sequences' count and boundaries' dtype.
fn dims(
    q: &CubeTensor,
    v: &CubeTensor,
    sequences: &Sequences<CubeBackend>,
) -> ([usize; 5], Option<(usize, DType)>) {
    let [b, t, h, dk] = q.shape().dims::<4>();
    let packed = match sequences {
        Sequences::Batch => None,
        Sequences::Packed(cu_seqlens) => Some((cu_seqlens.shape()[0] - 1, cu_seqlens.dtype)),
    };
    ([b, t, h, dk, v.shape()[3]], packed)
}

impl ChunkGatedDeltaBackend for CubeBackend {
    fn chunk_gated_delta_forward(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        g: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        initial_state: FloatTensor<Self>,
        sequences: Sequences<Self>,
        use_qk_l2norm: bool,
        scale: f32,
        _output_final_state: bool,
        save_for_backward: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (shape, packed) = dims(&q, &v, &sequences);
        let keep = super::saved_shape(
            q.dtype,
            shape,
            packed.map(|(seqs, _)| seqs),
            save_for_backward,
        );
        // What the forward keeps, shaped by the rule whichever path runs (Burn's fusion takes
        // the shape from the rule): an unwritten tensor where the tensor cores do not run.
        let unkept = |q: &CubeTensor| match &keep {
            Some(shape) => empty_with(q, shape.clone(), q.dtype),
            None => empty_like(q, Shape::new([1])),
        };
        if tensor_cores_take(&q.client, q.dtype, shape, packed, false) {
            let placeholder = keep.is_none().then(|| unkept(&q));
            let (out, last, t) = tc_forward(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                use_qk_l2norm,
                scale,
                keep.is_some(),
            );
            return (out, last, t.or(placeholder).expect("kept or a placeholder"));
        }
        let placeholder = unkept(&q);
        let (out, last) = if wmma_take(&q.client, q.dtype, shape, packed) {
            wmma_forward(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                use_qk_l2norm,
                scale,
            )
        } else if !f32_kernels_take(&q.client, q.dtype, shape, packed, false) {
            super::reference_forward::<Self>(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                use_qk_l2norm,
                scale,
            )
        } else {
            forward_fused(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                use_qk_l2norm,
                scale,
            )
        };
        (out, last, placeholder)
    }

    fn chunk_gated_delta_backward(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        g: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        initial_state: FloatTensor<Self>,
        sequences: Sequences<Self>,
        saved: FloatTensor<Self>,
        d_out: FloatTensor<Self>,
        d_final_state: FloatTensor<Self>,
        use_qk_l2norm: bool,
        scale: f32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let (shape, packed) = dims(&q, &v, &sequences);
        if tensor_cores_take(&q.client, q.dtype, shape, packed, true) {
            return tc_backward(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                saved,
                d_out,
                d_final_state,
                use_qk_l2norm,
                scale,
            );
        }
        if wmma_backward_take(&q.client, q.dtype, shape, packed) {
            return wmma_backward(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                d_out,
                d_final_state,
                use_qk_l2norm,
                scale,
            );
        }
        if !f32_kernels_take(&q.client, q.dtype, shape, packed, true) {
            return super::reference_backward::<Self>(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                sequences,
                d_out,
                d_final_state,
                use_qk_l2norm,
                scale,
            );
        }
        backward_fused(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            sequences,
            d_out,
            d_final_state,
            use_qk_l2norm,
            scale,
        )
    }
}
