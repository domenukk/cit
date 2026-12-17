// 19_typed_arrays_dsp.js
// Signal Processing (FIR Filter & Audio Signal Processing)
// Tests: Array operations, floating-point math, FIR filter convolution, quantization.

function runDspBench() {
    var rawSignal = [
        0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1, 0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7,
        -1.1, -0.6, -0.1, 0.5, 0.8, 1.2, 0.9, 0.4, -0.3, -0.7, -1.1, -0.6, -0.1,
    ];

    var coeffs = [0.1, 0.2, 0.4, 0.2, 0.1];
    var numTaps = 5;

    var filteredSignal = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    var checksum = 0.0;
    for (var iter = 0; iter < 500; iter = iter + 1) {
        rawSignal[iter % 30] = 0.5 + (iter & 3) * 0.1;
        for (var i = 0; i < 30; i = i + 1) {
            var acc = 0.0;
            for (var j = 0; j < numTaps; j = j + 1) {
                if (i - j >= 0) {
                    acc = acc + rawSignal[i - j] * coeffs[j];
                }
            }
            filteredSignal[i] = acc;
            checksum = checksum + acc;
        }
    }
    return checksum;
}

var dspRes = runDspBench();
dspRes;
