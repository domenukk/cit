// 12_closures_memoize.js
// Stateful Closures & Fast Memoized Lookup
// Tests: Array-backed memoization table, stateful counter iterations, closure function calls.

function fibMemo(n, table) {
    if (n <= 1) return n;
    if (table[n] !== 0) return table[n];
    var res = fibMemo(n - 1, table) + fibMemo(n - 2, table);
    table[n] = res;
    return res;
}

var memoTable = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
];

var accum = 0;
for (var iter = 0; iter < 500; iter = iter + 1) {
    for (var k = 0; k < 30; k = k + 1) {
        accum = accum + fibMemo(k % 25, memoTable);
    }
}
accum;
