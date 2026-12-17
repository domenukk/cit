// 15_generators_iterators.js
// State Machine Iterator Protocol
// Tests: Custom iterator objects, state transitions, manual iterator protocol loop.

function createFibIterator(maxCount) {
    return { a: 0, b: 1, count: 0, maxCount: maxCount };
}

function nextFib(iter) {
    if (iter.count >= iter.maxCount) {
        return { value: 0, done: 1 };
    }
    var current = iter.a;
    var nextVal = iter.a + iter.b;
    iter.a = iter.b;
    iter.b = nextVal;
    iter.count = iter.count + 1;
    return { value: current, done: 0 };
}

function runGeneratorBench() {
    var totalFibSum = 0;
    for (var run = 0; run < 100; run = run + 1) {
        var it = createFibIterator(30);
        var step = nextFib(it);
        while (step.done === 0) {
            totalFibSum = totalFibSum + step.value;
            step = nextFib(it);
        }
    }
    return totalFibSum;
}

runGeneratorBench();
