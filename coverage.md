# Keras coverage

Public namespace inventory from Keras 3.16.0. The workflow runs
200 distinct Hypothesis inputs per enabled API in each release and master lane.
A mismatch is reported after the advertised cases run. All-backend input rejection provides
no evidence of value parity. The table lists enabled probes and exclusions.

The probes cover dtype and shape agreement, floating-point values, selected first
derivatives, backend errors and output specs where symbolic invocation is supported.
Average pooling excludes the documented asymmetric-padding difference on Torch.
[Keras backend caveats](https://keras.io/keras_3/#q-do-keras-3-models-behave-the-same-when-run-with-different-backends)

## Operations

118 of 345 enabled.

| Public name | Probe or reason skipped |
| --- | --- |
| `abs` | Enabled, unary family |
| `absolute` | Enabled, unary family |
| `adaptive_average_pool` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `adaptive_max_pool` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `add` | Enabled, binary family |
| `all` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `allclose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `amax` | Enabled, axis family |
| `amin` | Enabled, axis family |
| `angle` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `any` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `append` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `arange` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `arccos` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `arccosh` | Enabled, positive family |
| `arcsin` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `arcsinh` | Enabled, unary family |
| `arctan` | Enabled, unary family |
| `arctan2` | Enabled, binary family |
| `arctanh` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `argmax` | Enabled, axis family |
| `argmin` | Enabled, axis family |
| `argpartition` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `argsort` | Enabled, axis family |
| `array` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `array_split` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `associative_scan` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `average` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `average_pool` | Enabled, nn family |
| `bartlett` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `batch_normalization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `binary_crossentropy` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bincount` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_and` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_invert` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_left_shift` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_not` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_or` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_right_shift` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `bitwise_xor` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `blackman` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `broadcast_to` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cast` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `categorical_crossentropy` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cbrt` | Enabled, unary family |
| `cdist` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ceil` | Enabled, unary family |
| `celu` | Enabled, unary family |
| `cholesky` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cholesky_inverse` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `clip` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `column_stack` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `concatenate` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cond` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `conj` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `conjugate` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `conv` | Enabled, nn family |
| `conv_transpose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `convert_to_numpy` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `convert_to_tensor` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `copy` | Enabled, identity family |
| `copysign` | Enabled, binary family |
| `corrcoef` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `correlate` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cos` | Enabled, unary family |
| `cosh` | Enabled, unary family |
| `count_nonzero` | Enabled, axis family |
| `cov` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cross` | Enabled, matrix family |
| `ctc_decode` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ctc_loss` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `cumprod` | Enabled, axis family |
| `cumsum` | Enabled, axis family |
| `custom_gradient` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `deg2rad` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `depth_to_space` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `depthwise_conv` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `det` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `diag` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `diagflat` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `diagonal` | Enabled, matrix family |
| `diff` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `digitize` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `divide` | Enabled, binary family |
| `divide_no_nan` | Enabled, binary family |
| `dot` | Enabled, matrix family |
| `dot_product_attention` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `dsplit` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `dstack` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `dtype` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `eig` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `eigh` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `einsum` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `elu` | Enabled, unary family |
| `empty` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `empty_like` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `equal` | Enabled, binary family |
| `erf` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `erfc` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `erfinv` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `exp` | Enabled, unary family |
| `exp2` | Enabled, unary family |
| `expand_dims` | Enabled, identity family |
| `expm1` | Enabled, unary family |
| `extract_sequences` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `eye` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `fabs` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `fft` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `fft2` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `flip` | Enabled, axis family |
| `fliplr` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `flipud` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `float_power` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `floor` | Enabled, unary family |
| `floor_divide` | Enabled, binary family |
| `fmax` | Enabled, binary family |
| `fmin` | Enabled, binary family |
| `fmod` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `fold` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `fori_loop` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `full` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `full_like` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `gammainc` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `gcd` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `gelu` | Enabled, unary family |
| `geomspace` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `get_item` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `glu` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `grad` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `greater` | Enabled, binary family |
| `greater_equal` | Enabled, binary family |
| `hamming` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hanning` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hard_shrink` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hard_sigmoid` | Enabled, unary family |
| `hard_silu` | Enabled, unary family |
| `hard_swish` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hard_tanh` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `heaviside` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `histogram` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hsplit` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hstack` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `hypot` | Enabled, binary family |
| `i0` | Enabled, unary family |
| `identity` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ifft2` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `imag` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `in_top_k` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `inner` | Enabled, matrix family |
| `inv` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `irfft` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `is_tensor` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `isclose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `isfinite` | Enabled, unary family |
| `isin` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `isinf` | Enabled, unary family |
| `isnan` | Enabled, unary family |
| `isneginf` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `isposinf` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `isreal` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `istft` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `jvp` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `kaiser` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `kron` | Enabled, matrix family |
| `layer_normalization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `lcm` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ldexp` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `leaky_relu` | Enabled, unary family |
| `left_shift` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `less` | Enabled, binary family |
| `less_equal` | Enabled, binary family |
| `lgamma` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `linspace` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `log` | Enabled, positive family |
| `log10` | Enabled, positive family |
| `log1p` | Enabled, unary family |
| `log2` | Enabled, positive family |
| `log_sigmoid` | Enabled, unary family |
| `log_softmax` | Enabled, axis family |
| `logaddexp` | Enabled, binary family |
| `logaddexp2` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logdet` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logical_and` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logical_not` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logical_or` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logical_xor` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logspace` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `logsumexp` | Enabled, axis family |
| `lstsq` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `lu_factor` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `map` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `matmul` | Enabled, matrix family |
| `matrix_power` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `matrix_rank` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `max` | Enabled, axis family |
| `max_pool` | Enabled, nn family |
| `maximum` | Enabled, binary family |
| `mean` | Enabled, axis family |
| `median` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `meshgrid` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `min` | Enabled, axis family |
| `minimum` | Enabled, binary family |
| `mod` | Enabled, binary family |
| `moments` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `moveaxis` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `multi_hot` | Enabled, nn family |
| `multiply` | Enabled, binary family |
| `nan_to_num` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanargmax` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanargmin` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nancumprod` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nancumsum` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanmax` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanmean` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanmedian` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanmin` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanpercentile` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanprod` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanquantile` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanstd` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nansum` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nanvar` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ndim` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `negative` | Enabled, unary family |
| `nextafter` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `nonzero` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `norm` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `normalize` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `not_equal` | Enabled, binary family |
| `one_hot` | Enabled, nn family |
| `ones` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ones_like` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `outer` | Enabled, matrix family |
| `pad` | Enabled, identity family |
| `percentile` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `pinv` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `polar` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `power` | Enabled, binary family |
| `prod` | Enabled, axis family |
| `psnr` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ptp` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `qr` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `quantile` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `rad2deg` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ravel` | Enabled, identity family |
| `real` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `rearrange` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `reciprocal` | Enabled, unary family |
| `relu` | Enabled, unary family |
| `relu6` | Enabled, unary family |
| `repeat` | Enabled, index family |
| `reshape` | Enabled, identity family |
| `rfft` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `right_shift` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `rms_normalization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `roll` | Enabled, index family |
| `rot90` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `round` | Enabled, unary family |
| `rsqrt` | Enabled, positive family |
| `saturate_cast` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `scan` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `scatter` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `scatter_update` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `searchsorted` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `segment_max` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `segment_min` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `segment_prod` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `segment_sum` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `select` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `selu` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `separable_conv` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `shape` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sigmoid` | Enabled, unary family |
| `sign` | Enabled, unary family |
| `signbit` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `silu` | Enabled, unary family |
| `sin` | Enabled, unary family |
| `sinc` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sinh` | Enabled, unary family |
| `size` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `slice` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `slice_update` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `slogdet` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `soft_shrink` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `softmax` | Enabled, axis family |
| `softplus` | Enabled, unary family |
| `softsign` | Enabled, unary family |
| `solve` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `solve_triangular` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sort` | Enabled, axis family |
| `space_to_depth` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sparse_categorical_crossentropy` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sparse_plus` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sparse_sigmoid` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sparsemax` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `split` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `sqrt` | Enabled, positive family |
| `square` | Enabled, unary family |
| `squareplus` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `squeeze` | Enabled, identity family |
| `stack` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `std` | Enabled, axis family |
| `stft` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `stop_gradient` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `subtract` | Enabled, binary family |
| `sum` | Enabled, axis family |
| `svd` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `swapaxes` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `swish` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `switch` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `take` | Enabled, index family |
| `take_along_axis` | Enabled, index family |
| `tan` | Enabled, unary family |
| `tanh` | Enabled, unary family |
| `tanh_shrink` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `tensordot` | Enabled, matrix family |
| `threshold` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `tile` | Enabled, identity family |
| `top_k` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `trace` | Enabled, matrix family |
| `transpose` | Enabled, identity family |
| `trapezoid` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `tri` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `tril` | Enabled, matrix family |
| `triu` | Enabled, matrix family |
| `true_divide` | Enabled, binary family |
| `trunc` | Enabled, unary family |
| `unfold` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `unique` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `unravel_index` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `unstack` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `vander` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `var` | Enabled, axis family |
| `vdot` | Enabled, matrix family |
| `vectorize` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `vectorized_map` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `view` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `view_as_complex` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `view_as_real` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `vsplit` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `vstack` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `where` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `while_loop` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `zeros` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `zeros_like` | Skipped. Needs an argument, state, or output recipe specific to this API. |

## Layers

45 of 166 enabled.

| Public name | Probe or reason skipped |
| --- | --- |
| `Activation` | Enabled, activation family |
| `ActivityRegularization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AdaptiveAveragePooling1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AdaptiveAveragePooling2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AdaptiveAveragePooling3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AdaptiveMaxPooling1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AdaptiveMaxPooling2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AdaptiveMaxPooling3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Add` | Enabled, merge family |
| `AdditiveAttention` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AlphaDropout` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Attention` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AugMix` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AutoContrast` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Average` | Enabled, merge family |
| `AveragePooling1D` | Enabled, spatial family |
| `AveragePooling2D` | Enabled, spatial family |
| `AveragePooling3D` | Enabled, spatial family |
| `AvgPool1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AvgPool2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `AvgPool3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `BatchNormalization` | Enabled, scale family |
| `Bidirectional` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `CategoryEncoding` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `CenterCrop` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Concatenate` | Enabled, merge family |
| `ContrastLimitedAdaptiveHistogramEqualization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Conv1D` | Enabled, spatial family |
| `Conv1DTranspose` | Enabled, spatial family |
| `Conv2D` | Enabled, spatial family |
| `Conv2DTranspose` | Enabled, spatial family |
| `Conv3D` | Enabled, spatial family |
| `Conv3DTranspose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ConvLSTM1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ConvLSTM2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ConvLSTM3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Convolution1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Convolution1DTranspose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Convolution2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Convolution2DTranspose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Convolution3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Convolution3DTranspose` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Cropping1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Cropping2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Cropping3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `CutMix` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Dense` | Enabled, dense family |
| `DepthwiseConv1D` | Enabled, spatial family |
| `DepthwiseConv2D` | Enabled, spatial family |
| `Discretization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Dot` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Dropout` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ELU` | Enabled, activation family |
| `EinsumDense` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Embedding` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Equalization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Flatten` | Enabled, reshape family |
| `FlaxLayer` | Skipped. Base class or backend-specific wrapper. |
| `GRU` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GRUCell` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GaussianDropout` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GaussianNoise` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalAveragePooling1D` | Enabled, mask family |
| `GlobalAveragePooling2D` | Enabled, spatial family |
| `GlobalAveragePooling3D` | Enabled, spatial family |
| `GlobalAvgPool1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalAvgPool2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalAvgPool3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalMaxPool1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalMaxPool2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalMaxPool3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GlobalMaxPooling1D` | Enabled, spatial family |
| `GlobalMaxPooling2D` | Enabled, spatial family |
| `GlobalMaxPooling3D` | Enabled, spatial family |
| `GroupNormalization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GroupQueryAttention` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `GroupedQueryAttention` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `HashedCrossing` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Hashing` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Identity` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `InputLayer` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `IntegerLookup` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `JaxLayer` | Skipped. Base class or backend-specific wrapper. |
| `LSTM` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `LSTMCell` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Lambda` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Layer` | Skipped. Base class or backend-specific wrapper. |
| `LayerNormalization` | Enabled, activation family |
| `LeakyReLU` | Enabled, activation family |
| `Masking` | Enabled, mask family |
| `MaxNumBoundingBoxes` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `MaxPool1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `MaxPool2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `MaxPool3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `MaxPooling1D` | Enabled, spatial family |
| `MaxPooling2D` | Enabled, spatial family |
| `MaxPooling3D` | Enabled, spatial family |
| `Maximum` | Enabled, merge family |
| `MelSpectrogram` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Minimum` | Enabled, merge family |
| `MixUp` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Mosaic` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `MultiHeadAttention` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Multiply` | Enabled, merge family |
| `Normalization` | Enabled, scale family |
| `PReLU` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Permute` | Enabled, reshape family |
| `Pipeline` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `RMSNormalization` | Enabled, activation family |
| `RNN` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `RandAugment` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `RandomBrightness` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomColorDegeneration` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomColorJitter` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomContrast` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomCrop` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomElasticTransform` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomErasing` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomFlip` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomGaussianBlur` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomGrayscale` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomHue` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomInvert` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomPerspective` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomPosterization` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomRotation` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomSaturation` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomSharpness` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomShear` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomTranslation` | Skipped. Requires a backend-independent randomness comparison. |
| `RandomZoom` | Skipped. Requires a backend-independent randomness comparison. |
| `ReLU` | Enabled, activation family |
| `RepeatVector` | Enabled, reshape family |
| `Rescaling` | Enabled, scale family |
| `Reshape` | Enabled, reshape family |
| `Resizing` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ReversibleEmbedding` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `STFTSpectrogram` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SeparableConv1D` | Enabled, spatial family |
| `SeparableConv2D` | Enabled, spatial family |
| `SeparableConvolution1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SeparableConvolution2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SimpleRNN` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SimpleRNNCell` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Softmax` | Enabled, activation family |
| `Solarization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SpatialDropout1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SpatialDropout2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SpatialDropout3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `SpectralNormalization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `StackedRNNCells` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `StringLookup` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Subtract` | Enabled, merge family |
| `TFSMLayer` | Skipped. Base class or backend-specific wrapper. |
| `TernaryDense` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `TextVectorization` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `TimeDistributed` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `TorchModuleWrapper` | Skipped. Base class or backend-specific wrapper. |
| `UnitNormalization` | Enabled, activation family |
| `UpSampling1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `UpSampling2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `UpSampling3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `Wrapper` | Skipped. Base class or backend-specific wrapper. |
| `ZeroPadding1D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ZeroPadding2D` | Skipped. Needs an argument, state, or output recipe specific to this API. |
| `ZeroPadding3D` | Skipped. Needs an argument, state, or output recipe specific to this API. |

## Merged-fix review

Reviewed titles and summaries for 100 merged changes with `fix` in the title, ordered by merge date. This set includes CI and documentation fixes. Relevant numerical repairs informed these probes.

| Pattern | Adjacent probes |
| --- | --- |
| Negative axes and symbolic axis inference | Multi-hot, negative reductions, pooling and reshaping. [One-hot fix](https://github.com/keras-team/keras/pull/23734) |
| Lost rank with axis=None and keepdims | Mean, variance, standard deviation, extrema, product and logsumexp. [Reduction fix](https://github.com/keras-team/keras/pull/23571) |
| Offsets outside the matrix | Diagonal, trace, lower and upper triangular operations across float dtypes and shapes. [Offset fix](https://github.com/keras-team/keras/pull/24012) |
| Gradient implementation differs across backends | Elementary differentiable functions, broadcasted arithmetic, softmax and Conv2D. [Hypot gradient fix](https://github.com/keras-team/keras/pull/23808) |
| Unexpected strides or spatial layout | Strided inputs, convolution and pooling with both data formats and varying stride or dilation. [Layout fix](https://github.com/keras-team/keras/pull/24150) |
| Symbolic spec diverges from actual output | Shape comparison across registered layers and eligible ops with dynamic batch dimensions. [Adaptive pooling spec fix](https://github.com/keras-team/keras/pull/23714) |

Trainer, distribution, serialization, quantization and specialized masks need stateful recipes beyond this sweep. The inventory above records the exclusions.
