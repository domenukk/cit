// 17_string_builder_regex.js
// String Pattern Matching & Building
// Tests: Character code matching, string length, character comparison.

function countOccurrences(src, srcLen, charCode) {
    var count = 0;
    for (var i = 0; i < srcLen; i = i + 1) {
        if (src[i] === charCode) {
            count = count + 1;
        }
    }
    return count;
}

function runStringBuilderBench() {
    var textArray = [
        84, 104, 101, 32, 81, 117, 105, 99, 107, 32, 66, 114, 111, 119, 110, 32, 70, 111, 120, 32,
        74, 117, 109, 112, 115, 32, 79, 118, 101, 114,
    ];

    var totalMatches = 0;
    for (var iter = 0; iter < 1000; iter = iter + 1) {
        textArray[iter % 30] = 100 + (iter & 1);
        totalMatches = totalMatches + countOccurrences(textArray, 30, 101); // 'e'
    }
    return totalMatches;
}

runStringBuilderBench();
