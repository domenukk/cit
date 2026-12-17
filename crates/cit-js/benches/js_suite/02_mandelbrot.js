// 02_mandelbrot.js
// Mandelbrot Set Calculation
// Tests: Heavy floating point arithmetic, nested loops, complex math.

function runMandelbrotBench() {
    var checksum = 0.0;
    var dx = 0.075;
    var dy = 0.075;

    for (var py = 0; py < 30; py = py + 1) {
        var y0 = -1.5 + py * dy;
        for (var px = 0; px < 30; px = px + 1) {
            var x0 = -2.0 + px * dx;
            var x = 0.0;
            var y = 0.0;

            for (var i = 0; i < 40; i = i + 1) {
                var xtemp = x * x - y * y + x0;
                y = 2.0 * x * y + y0;
                x = xtemp;
            }

            checksum = checksum + x + y;
        }
    }
    return checksum;
}

runMandelbrotBench();
