// 05_quicksort.js
// Quicksort (Sorting Algorithm over Array)
// Tests: Array indexing, element swapping, nested loops, conditional branches.

var arr = [
    89, 45, 68, 90, 29, 34, 17, 23, 76, 51, 12, 98, 63, 41, 85, 33, 72, 19, 58, 27, 94, 61, 38, 83,
    15, 49, 77, 22, 91, 54,
];

var n = 30;
for (var iter = 0; iter < 100; iter = iter + 1) {
    for (var idx = 0; idx < n; idx = idx + 1) {
        arr[idx] = ((idx * 37 + iter * 13 + 89) % 97) + 1;
    }
    for (var i = 0; i < n; i = i + 1) {
        for (var j = i + 1; j < n; j = j + 1) {
            if (arr[i] > arr[j]) {
                var temp = arr[i];
                arr[i] = arr[j];
                arr[j] = temp;
            }
        }
    }
}

var checksum = 0;
for (var i = 0; i < n; i = i + 1) {
    checksum = checksum + arr[i] * (i + 1);
}
checksum;
