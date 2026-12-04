//! What the models here are built from: batch norm, the linear layer, global average and max
//! pooling, and the walk over a model's tensors, each with the name torch's file gives it, which
//! lists them, replaces them and writes them to safetensors.

use dash_mag::norm::{BatchNormOptions, Running, batch_norm};
use dash_mag::{Error, Result, Tensor};
use safetensors::tensor::{Dtype, TensorView};

use crate::tensors::{Init, Source};

/// How batch norm runs in a forward pass.
pub(crate) enum Mode {
    /// On the running statistics.
    Eval,
    /// On the batch's statistics, the new running statistics collected in the model's order.
    Train(Vec<Running>),
}

impl Mode {
    /// The running statistics collected in training.
    pub(crate) fn into_running(self) -> Vec<Running> {
        match self {
            Mode::Train(running) => running,
            Mode::Eval => Vec::new(),
        }
    }
}

/// What a walk over the model's tensors meets, with the name it has in torch's file.
pub(crate) enum Slot<'a> {
    /// A parameter.
    Parameter(&'a mut Tensor),
    /// A batch norm's running statistics, named by the batch norm's path.
    Running(&'a mut Running),
}

pub(crate) type Visit<'f> = dyn FnMut(String, Slot<'_>) + 'f;

/// A model whose tensors are walked in one fixed order, each with its name in torch's file.
pub(crate) trait Walk: Clone {
    fn walk(&mut self, f: &mut Visit);
}

/// What a forward pass in training gives.
#[derive(Clone, Debug)]
pub struct Training {
    /// One `[N, width]` tensor of logits per head, in the order the heads were given.
    pub logits: Vec<Tensor>,
    /// Each batch norm's new running statistics, in the order of the model's `running`.
    pub running: Vec<Running>,
}

/// Batch norm's parameters and running statistics. The eps and momentum it runs with are its
/// model's, given at each call: MobileNetV3-Small's are not ResNet's.
#[derive(Clone, Debug)]
pub struct BatchNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running: Running,
}

impl BatchNorm {
    pub(crate) fn read(file: &mut impl Source, path: &str, channels: usize) -> Result<Self> {
        let mut take = |name: &str, init| file.take(&format!("{path}.{name}"), &[channels], init);
        Ok(Self {
            weight: take("weight", Init::Ones)?,
            bias: take("bias", Init::Zeros)?,
            running: Running {
                mean: take("running_mean", Init::Zeros)?,
                var: take("running_var", Init::Ones)?,
            },
        })
    }

    pub(crate) fn run(
        &self,
        x: &Tensor,
        mode: &mut Mode,
        options: BatchNormOptions,
    ) -> Result<Tensor> {
        let training = matches!(mode, Mode::Train(_));
        let y = batch_norm(
            x,
            Some(&self.weight),
            Some(&self.bias),
            Some(&self.running),
            training,
            options,
        )?;
        if let Mode::Train(stats) = mode {
            stats.push(
                y.running
                    .ok_or_else(|| Error("batch_norm gave no running statistics".into()))?,
            );
        }
        Ok(y.out)
    }

    pub(crate) fn visit(&mut self, path: &str, f: &mut Visit) {
        f(format!("{path}.weight"), Slot::Parameter(&mut self.weight));
        f(format!("{path}.bias"), Slot::Parameter(&mut self.bias));
        f(path.to_string(), Slot::Running(&mut self.running));
    }
}

/// A linear layer, `x W + b`: torch's `weight` `[out, in]` held transposed, as Burn's `Linear`
/// holds it.
///
/// Transposed once when read, on the host, rather than on each call: on Flex a product against
/// a transposed view sums in another order than against the same values laid out `[in, out]`,
/// and only the latter gave the bits of the Burn module MobileNetV3-Small replaced.
#[derive(Clone, Debug)]
pub struct Linear {
    /// `[in, out]`.
    pub weight_t: Tensor,
    /// `[out]`.
    pub bias: Tensor,
}

/// `values`, `[rows, cols]` row-major, laid out `[cols, rows]`.
pub(crate) fn transposed(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    for (r, row) in values.chunks_exact(cols).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

impl Linear {
    pub(crate) fn read(file: &mut impl Source, path: &str, inp: usize, out: usize) -> Result<Self> {
        let init = Init::Uniform { fan_in: inp };
        let weight = file
            .take(&format!("{path}.weight"), &[out, inp], init)?
            .to_f32()?;
        Ok(Self {
            weight_t: Tensor::from_f32(&transposed(&weight, out, inp), &[inp, out])?,
            bias: file.take(&format!("{path}.bias"), &[out], init)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.weight_t)?.add(&self.bias)
    }

    /// The weight is named as torch names it, and held `[in, out]`.
    pub(crate) fn visit(&mut self, path: &str, f: &mut Visit) {
        f(
            format!("{path}.weight"),
            Slot::Parameter(&mut self.weight_t),
        );
        f(format!("{path}.bias"), Slot::Parameter(&mut self.bias));
    }
}

/// The mean over each channel's `H x W` values, `[N, C, H, W]` to `[N, C]`.
///
/// The values are an axis of their own before an axis of 1, `[N, C, H x W, 1]`, not the last
/// axis: Flex then adds each channel's values one after another and divides by their count, as
/// its `adaptive_avg_pool2d` does (the pool of the Burn module MobileNetV3-Small replaced), where
/// over the last axis it would add them in SIMD lanes, in another order. Other devices reduce as
/// they do either way.
pub(crate) fn global_average_pool(x: &Tensor) -> Result<Tensor> {
    let s = x.shape();
    x.reshape(&[s[0] as isize, s[1] as isize, -1, 1])?
        .mean_axis(2, false)?
        .squeeze(-1)
}

/// Max pooling over `[N, C, H, W]`, a `kernel x kernel` window moved by `stride`, with `padding`
/// on each side of the spatial axes (torch's `MaxPool2d` with `ceil_mode=False` and dilation 1):
/// `H` goes to `(H + 2 padding - kernel) / stride + 1`, rounded down, and `W` likewise.
///
/// Made of the gateway's pad, slice, reshape, comparisons and select. The input is padded with
/// -inf; for each offset `(i, j)` in the window, in row-major order, the elements every window
/// has there are taken as one tensor (along each axis a slice of `stride x out` elements from the
/// offset, reshaped to `[out, stride]`, of which the first column); and each window keeps the
/// first of its greatest values, replaced only by a greater one or by a NaN, as torch's kernel
/// does. So the values are torch's on every side, a maximum being exact, and the gradient goes
/// where torch's goes, all of it to the first of tied maxima in row-major order, but for one
/// window: one that starts in the padding, at the top or left edge, and whose every input is
/// -inf. torch sends that window's gradient to its first input; here its first candidate, the
/// padding, keeps it, and it reaches no input. A ReLU's output is never -inf.
pub(crate) fn max_pool2d(
    x: &Tensor,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Result<Tensor> {
    if x.rank() != 4 || kernel == 0 || stride == 0 || 2 * padding > kernel {
        return Err(Error(format!(
            "max_pool2d: x [N, C, H, W], kernel and stride at least 1 and padding at most half \
             the kernel, got {:?}, kernel {kernel}, stride {stride}, padding {padding}",
            x.shape()
        )));
    }
    let mut padded = x.clone();
    let mut out = [0usize; 2];
    for (k, axis) in [2usize, 3].into_iter().enumerate() {
        let n = padded.shape()[axis];
        if n + 2 * padding < kernel {
            return Err(Error(format!(
                "max_pool2d: {n} with padding {padding} is narrower than the kernel {kernel}"
            )));
        }
        out[k] = (n + 2 * padding - kernel) / stride + 1;
        // The last offset's slice ends at `kernel - 1 + stride x out`: elements past the padding
        // that only the dropped columns of the reshape hold.
        let after = (kernel - 1 + stride * out[k]).saturating_sub(n + padding);
        padded = padded.pad(axis as isize, padding, after, f64::NEG_INFINITY)?;
    }
    // Along `axis`, the elements `d, d + stride, ...`, `out` of them.
    let strided = |t: &Tensor, axis: usize, d: usize, out: usize| -> Result<Tensor> {
        let rows = t.slice(axis as isize, d..d + stride * out)?;
        if stride == 1 {
            return Ok(rows);
        }
        let mut shape: Vec<isize> = rows.shape().iter().map(|&s| s as isize).collect();
        shape[axis] = out as isize;
        shape.insert(axis + 1, stride as isize);
        rows.reshape(&shape)?
            .slice(axis as isize + 1, 0..1)?
            .squeeze(axis as isize + 1)
    };
    let mut best: Option<Tensor> = None;
    for i in 0..kernel {
        let rows = strided(&padded, 2, i, out[0])?;
        for j in 0..kernel {
            let candidate = strided(&rows, 3, j, out[1])?;
            best = Some(match best {
                None => candidate,
                Some(best) => {
                    let nan = candidate.eq(&candidate)?.logical_not()?;
                    let takes = candidate.gt(&best)?.logical_or(&nan)?;
                    takes.select(&candidate, &best)?
                }
            });
        }
    }
    Ok(best.expect("the kernel is at least 1"))
}

/// Every parameter, with the name torch's file gives it, in the model's order. A linear weight is
/// held `[in, out]`, the transpose of the tensor of that name in the file.
pub(crate) fn parameters(model: &impl Walk) -> Vec<(String, Tensor)> {
    let mut out = Vec::new();
    model.clone().walk(&mut |name, slot| {
        if let Slot::Parameter(t) = slot {
            out.push((name, t.clone()));
        }
    });
    out
}

/// The model with each parameter replaced by the tensor at its place in `values`, in the order of
/// [`parameters`]. Refuses another number of tensors or another shape.
pub(crate) fn with_parameters<M: Walk>(model: &M, values: &[Tensor]) -> Result<M> {
    let mut model = model.clone();
    let mut next = values.iter();
    let mut wrong = None;
    model.walk(&mut |name, slot| {
        if let Slot::Parameter(t) = slot {
            match next.next() {
                Some(v) if v.shape() == t.shape() => *t = v.clone(),
                Some(v) => {
                    wrong.get_or_insert(format!(
                        "{name} is {:?}, given {:?}",
                        t.shape(),
                        v.shape()
                    ));
                }
                None => {
                    wrong.get_or_insert(format!("no tensor for {name}"));
                }
            }
        }
    });
    if next.next().is_some() {
        wrong.get_or_insert("more tensors than parameters".to_string());
    }
    match wrong {
        Some(why) => Err(Error(format!("with_parameters: {why}"))),
        None => Ok(model),
    }
}

/// Each batch norm's running statistics, in the model's order.
pub(crate) fn running(model: &impl Walk) -> Vec<Running> {
    let mut out = Vec::new();
    model.clone().walk(&mut |_, slot| {
        if let Slot::Running(r) = slot {
            out.push(r.clone());
        }
    });
    out
}

/// Puts back each batch norm's running statistics, in the model's order. Refuses another number
/// of them or another shape, and then changes nothing.
pub(crate) fn set_running(model: &mut impl Walk, stats: &[Running]) -> Result<()> {
    let mut next = stats.iter();
    let mut wrong = None;
    let mut updated = model.clone();
    updated.walk(&mut |name, slot| {
        if let Slot::Running(r) = slot {
            match next.next() {
                Some(s) if s.mean.shape() == r.mean.shape() && s.var.shape() == r.var.shape() => {
                    *r = s.clone();
                }
                _ => {
                    wrong.get_or_insert(format!("no running statistics of its shape for {name}"));
                }
            }
        }
    });
    if next.next().is_some() {
        wrong.get_or_insert("more running statistics than batch norms".to_string());
    }
    match wrong {
        Some(why) => Err(Error(format!("set_running: {why}"))),
        None => {
            *model = updated;
            Ok(())
        }
    }
}

/// Every tensor as safetensors bytes in torch's names and layouts, the linear weights `[out, in]`:
/// what the model's `from_safetensors` reads, and torch's `load_state_dict` (less the
/// `num_batches_tracked` counters).
///
/// Every tensor of rank 2 is taken for a [`Linear`]'s weight, held `[in, out]`, and written
/// transposed. That holds for every model here, whose only tensors of rank 2 are those weights;
/// a model with another would be written wrong, and needs a slot of its own for it first.
pub(crate) fn to_safetensors(model: &impl Walk) -> Result<Vec<u8>> {
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut failed = None;
    let mut read = |name: String, t: &Tensor| match t.to_f32() {
        Ok(v) => tensors.push((name, t.shape(), v)),
        Err(e) => {
            failed.get_or_insert(e);
        }
    };
    model.clone().walk(&mut |name, slot| match slot {
        Slot::Parameter(t) => read(name, t),
        Slot::Running(r) => {
            read(format!("{name}.running_mean"), &r.mean);
            read(format!("{name}.running_var"), &r.var);
        }
    });
    if let Some(e) = failed {
        return Err(e);
    }
    // The linear weights back to torch's `[out, in]`.
    for (_, shape, values) in &mut tensors {
        if shape.len() == 2 {
            let [inp, out] = [shape[0], shape[1]];
            *values = transposed(values, inp, out);
            *shape = vec![out, inp];
        }
    }
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let views = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, shape, _), b)| {
            TensorView::new(Dtype::F32, shape.clone(), b)
                .map(|view| (name.clone(), view))
                .map_err(|e| Error(format!("{name}: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize(views, None).map_err(|e| Error(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// torch's `MaxPool2d(kernel, stride, padding)` written out on the host as its CPU kernel
    /// runs it: each window's first greatest value in row-major order, replaced only by a greater
    /// one or a NaN. Gives the values and, for each, the index of the input it came from.
    fn reference(
        x: &[f32],
        shape: [usize; 4],
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> (Vec<f32>, Vec<usize>, [usize; 4]) {
        let [n, c, h, w] = shape;
        let ho = (h + 2 * padding - kernel) / stride + 1;
        let wo = (w + 2 * padding - kernel) / stride + 1;
        let (mut out, mut from) = (Vec::new(), Vec::new());
        for (p, plane) in x.chunks_exact(h * w).enumerate() {
            for i in 0..ho {
                for j in 0..wo {
                    let (mut best, mut at) = (f32::NEG_INFINITY, None);
                    for di in 0..kernel {
                        for dj in 0..kernel {
                            let (r, s) = (i * stride + di, j * stride + dj);
                            if r < padding || s < padding || r - padding >= h || s - padding >= w {
                                continue;
                            }
                            let k = (r - padding) * w + (s - padding);
                            if at.is_none() || plane[k] > best || plane[k].is_nan() {
                                best = plane[k];
                                at = Some(k);
                            }
                        }
                    }
                    out.push(best);
                    from.push(p * h * w + at.expect("a window holds an input"));
                }
            }
        }
        (out, from, [n, c, ho, wo])
    }

    fn values(n: usize) -> Vec<f32> {
        // Distinct values with sign changes, so that the padding and every offset count.
        (0..n)
            .map(|i| ((i * 7919) % 1009) as f32 / 97.0 - 5.0)
            .collect()
    }

    /// Few distinct values, so that most windows hold their maximum more than once.
    fn tied(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 7) % 5) as f32 - 1.0).collect()
    }

    const CASES: [(usize, usize, usize); 5] =
        [(3, 2, 1), (3, 1, 1), (2, 2, 0), (3, 3, 0), (1, 1, 0)];
    const SIZES: [(usize, usize); 4] = [(8, 8), (7, 9), (5, 4), (3, 3)];

    /// Every combination ResNet's stem and its neighbours take, on even and odd sizes, is the
    /// windows' maximum exactly; a NaN in a window is that window's maximum, as in torch.
    #[test]
    fn max_pool_is_the_windows_maximum() {
        for (kernel, stride, padding) in CASES {
            for (h, w) in SIZES {
                let shape = [2, 3, h, w];
                let mut x = values(shape.iter().product());
                x[h * w + 1] = f32::NAN;
                let (want, _, out_shape) = reference(&x, shape, kernel, stride, padding);
                let t = Tensor::from_f32(&x, &shape).unwrap();
                let got = max_pool2d(&t, kernel, stride, padding).unwrap();
                let case = format!("kernel {kernel} stride {stride} padding {padding} {h}x{w}");
                assert_eq!(got.shape(), out_shape, "{case}");
                let got = got.to_f32().unwrap();
                assert!(want.iter().any(|v| v.is_nan()), "{case}");
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let canonical = |v: &[f32]| {
                    v.iter()
                        .map(|&x| if x.is_nan() { f32::NAN } else { x })
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&canonical(&got)), bits(&canonical(&want)), "{case}");
            }
        }
    }

    /// The gradient goes to the first of a window's tied maxima in row-major order, all of it, as
    /// torch's backward sends it: each input's gradient is the sum of the cotangents of the
    /// windows that took it.
    #[test]
    fn max_pool_sends_the_gradient_where_torch_does() {
        for (kernel, stride, padding) in CASES {
            for (h, w) in SIZES {
                let shape = [2, 3, h, w];
                let x = tied(shape.iter().product());
                let (_, from, out_shape) = reference(&x, shape, kernel, stride, padding);
                let cotangent: Vec<f32> = (0..from.len()).map(|k| 1.0 + k as f32).collect();
                let mut want = vec![0f32; x.len()];
                for (k, &i) in from.iter().enumerate() {
                    want[i] += cotangent[k];
                }
                let t = Tensor::from_f32(&x, &shape).unwrap();
                let ct = Tensor::from_f32(&cotangent, &out_shape).unwrap();
                let f = |p: &[Tensor]| -> Result<Vec<Tensor>> {
                    Ok(vec![max_pool2d(&p[0], kernel, stride, padding)?])
                };
                let (_, grads) = dash_mag::vjp(f, &[t], &[Some(ct)]).unwrap();
                let case = format!("kernel {kernel} stride {stride} padding {padding} {h}x{w}");
                assert_eq!(grads[0].to_f32().unwrap(), want, "{case}");
            }
        }
    }

    #[test]
    fn max_pool_refuses_what_torch_refuses() {
        let t = Tensor::from_f32(&values(2 * 4 * 4), &[2, 4, 4]).unwrap();
        assert!(max_pool2d(&t, 3, 2, 1).is_err(), "rank 3");
        let t = Tensor::from_f32(&values(16), &[1, 1, 4, 4]).unwrap();
        assert!(
            max_pool2d(&t, 3, 2, 2).is_err(),
            "padding past half the kernel"
        );
        assert!(max_pool2d(&t, 0, 1, 0).is_err(), "no kernel");
        assert!(max_pool2d(&t, 3, 0, 1).is_err(), "no stride");
        assert!(max_pool2d(&t, 5, 1, 0).is_err(), "wider than the input");
        assert!(
            max_pool2d(&t, 5, 1, 1).is_ok(),
            "as wide as the padded input"
        );
    }
}
