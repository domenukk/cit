//! DSP Signal Processing FIR filter integration tests.
//!
//! Validates bit-exact parity and native Tier-2 Cranelift execution for
//! multi-tap finite impulse response (FIR) convolution loops over floating-point arrays.

extern crate cit_js as boajit;
use boajit::differential::{run_both_with, TieringRuntime};
use boajit::jit::hotness::JitTier;

fn assert_dsp_kernel(src: &str, name: &str) {
    let rt = TieringRuntime::new(1, 2);
    let _ = run_both_with(&rt, src);
    let outcome = run_both_with(&rt, src);
    assert!(
        outcome.equivalent,
        "{name}: interpreter and JIT results must be bitwise equivalent (interp={:?} vs jit={:?})",
        outcome.interp, outcome.jit
    );
    assert!(
        !outcome.deopted,
        "{name}: kernel must execute natively without runtime deoptimization"
    );
    assert_eq!(
        outcome.tier,
        JitTier::Tier2Optimized,
        "{name}: kernel must reach Tier2Optimized Cranelift"
    );
}

#[test]
fn test_dsp_step_by_step() {
    let src1 = "
    var rawSignal = [0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1];
    rawSignal[0];
    ";
    assert_dsp_kernel(src1, "alloc_and_read");

    let src2 = "
    var rawSignal = [0.5, 0.8, 1.2, 0.9, 0.4, -0.3];
    var coeffs = [0.1, 0.2];
    var filtered = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for (var i = 0; i < 6; i = i + 1) {
        var acc = 0.0;
        for (var j = 0; j < 2; j = j + 1) {
            if (i - j >= 0) {
                acc = acc + rawSignal[i - j] * coeffs[j];
            }
        }
        filtered[i] = acc;
    }
    filtered[0];
    ";
    assert_dsp_kernel(src2, "fir_6_taps");

    let src4 = "
    var rawSignal = [
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1
    ];
    var coeffs = [0.1, 0.2, 0.4, 0.2, 0.1];
    var filteredSignal = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ];
    for (var i = 0; i < 30; i = i + 1) {
        var acc = 0.0;
        for (var j = 0; j < 5; j = j + 1) {
            if (i - j >= 0) {
                acc = acc + rawSignal[i - j] * coeffs[j];
            }
        }
        filteredSignal[i] = acc;
    }
    filteredSignal[0];
    ";
    assert_dsp_kernel(src4, "fir_30_elements_single_iter");

    let src5 = "
    var rawSignal = [
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1
    ];
    var coeffs = [0.1, 0.2, 0.4, 0.2, 0.1];
    var filteredSignal = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ];
    for (var iter = 0; iter < 500; iter = iter + 1) {
        for (var i = 0; i < 30; i = i + 1) {
            var acc = 0.0;
            for (var j = 0; j < 5; j = j + 1) {
                if (i - j >= 0) {
                    acc = acc + rawSignal[i - j] * coeffs[j];
                }
            }
            filteredSignal[i] = acc;
        }
    }
    filteredSignal[0];
    ";
    assert_dsp_kernel(src5, "fir_30_elements_500_iters");

    let src6d = "
    var rawSignal = [
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1
    ];
    var coeffs = [0.1, 0.2, 0.4, 0.2, 0.1];
    var filteredSignal = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ];
    for (var i = 0; i < 30; i = i + 1) {
        var acc = 0.0;
        for (var j = 0; j < 5; j = j + 1) {
            if (i - j >= 0) {
                acc = acc + rawSignal[i - j] * coeffs[j];
            }
        }
        filteredSignal[i] = acc;
    }
    var sum = 0.0;
    for (var i = 0; i < 30; i = i + 1) {
        sum = sum + filteredSignal[i];
    }
    sum;
    ";
    assert_dsp_kernel(src6d, "fir_30_elements_reduction_sum");
}
