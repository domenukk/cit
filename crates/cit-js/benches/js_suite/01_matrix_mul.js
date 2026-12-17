// 01_matrix_mul.js
// 2D Matrix Multiplication (Dense Numerical Computation)
// Tests: Nested loops (3-level), array indexing, floating-point / integer arithmetic.

var N = 30;
var a = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
];
var b = [
    10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
];

var s = 0;
for (var r = 0; r < 100; r = r + 1) {
    a[r % 25] = (r & 7) + 1;
    for (var i = 0; i < 5; i = i + 1) {
        for (var j = 0; j < 5; j = j + 1) {
            for (var k = 0; k < 5; k = k + 1) {
                s = s + a[i * 5 + k] * b[k * 5 + j];
            }
        }
    }
}
s;
