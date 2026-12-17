// 11_functional_pipeline.js
// Functional Array Pipeline (map, filter, reduce)
// Tests: Higher-order array processing, callback invocations, data transformation.

function mapArray(arr, len, fn) {
    var out = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (var i = 0; i < len; i = i + 1) {
        out[i] = fn(arr[i]);
    }
    return out;
}

function filterArray(arr, len, fn) {
    var out = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    var outLen = 0;
    for (var i = 0; i < len; i = i + 1) {
        if (fn(arr[i]) === 1) {
            out[outLen] = arr[i];
            outLen = outLen + 1;
        }
    }
    return outLen;
}

function transformItem(x) {
    return x * 3 + 1;
}

function isEven(x) {
    return x % 2 === 0 ? 1 : 0;
}

function runFunctionalBench() {
    var data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    var total = 0;

    for (var iter = 0; iter < 500; iter = iter + 1) {
        data[iter % 10] = (iter & 7) + 1;
        var mapped = mapArray(data, 10, transformItem);
        var evenCount = filterArray(mapped, 10, isEven);
        total = total + evenCount;
    }
    return total;
}

runFunctionalBench();
