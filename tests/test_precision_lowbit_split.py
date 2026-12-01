"""Verifies low-bit precision variable & equation order is preserved in the compiled precision domain."""

from gpu_stack import Registry


def test_precision_lowbit_layers_preserve_public_order():
    prec_vars = [v.name for v in Registry.systems["precision"].variables]
    prec_eqs = [e.name for e in Registry.systems["precision"].equations]

    expected_vars = [
        "precision.fp32.bytes",
        "precision.bf16.bytes",
        "precision.fp16.bytes",
        "precision.tf32.bytes",
        "precision.fp8.bytes",
        "precision.fp6.bytes",
        "precision.fp4.bytes",
        "precision.int8.bytes",
        "precision.int4.bytes",
        "precision.tf32.man_bits",
        "precision.posit.es",
        "precision.posit.useed",
        "precision.lns.log_step",
        "precision.lns.relative_error",
        "precision.throughput_ratio_vs_bf16",
        "precision.loss_scaling.grad_min_magnitude",
        "precision.loss_scaling.scale",
        "precision.loss_scaling.scaled_grad_min",
        "precision.loss_scaling.min_safe_scale",
        "precision.loss_scaling.grad_scaled",
        "precision.loss_scaling.grad_unscaled",
        "precision.rht.dim",
        "precision.rht.hadamard_matrix",
        "precision.rht.sign_diag",
        "precision.rht.input",
        "precision.rht.output",
        "precision.rht.scale",
        "precision.rht.input_norm",
        "precision.rht.output_norm",
        "precision.rht.outlier_in",
        "precision.rht.outlier_out",
    ]
    expected_eqs = [
        "precision.eq.bytes_fp32",
        "precision.eq.bytes_bf16",
        "precision.eq.bytes_fp16",
        "precision.eq.bytes_tf32",
        "precision.eq.bytes_fp8",
        "precision.eq.bytes_fp6",
        "precision.eq.bytes_fp4",
        "precision.eq.bytes_int8",
        "precision.eq.bytes_int4",
        "precision.eq.tf32_man_bits",
        "precision.eq.posit_useed",
        "precision.eq.lns_relative_error",
        "precision.eq.scaled_grad_min",
        "precision.eq.min_loss_scale_safe",
        "precision.eq.grad_unscaled",
        "precision.eq.rht_scale",
        "precision.eq.rht_output",
        "precision.eq.rht_norm_preservation",
        "precision.eq.rht_outlier_spread",
    ]

    # Exact subsequence order preserved inside specs/domains/precision.toml -> graph_ir.json
    var_positions = [prec_vars.index(name) for name in expected_vars]
    eq_positions = [prec_eqs.index(name) for name in expected_eqs]
    assert var_positions == sorted(var_positions)
    assert eq_positions == sorted(eq_positions)
