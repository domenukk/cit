// 10_prototype_chain.js
// Deep Property Chain Resolution across Objects
// Tests: Monomorphic field lookups, nested object property resolution.

function createLevel0(val) {
    return { baseVal: val, calculatedVal: val * 2 };
}

function createLevel1(parent, val) {
    return { parent: parent, level1Val: val };
}

function createLevel2(parent, val) {
    return { parent: parent, level2Val: val };
}

function computeChain(obj2) {
    var obj1 = obj2.parent;
    var obj0 = obj1.parent;
    return obj0.baseVal + obj0.calculatedVal + obj1.level1Val + obj2.level2Val;
}

function runPrototypeBench() {
    var obj0 = createLevel0(100);
    var obj1 = createLevel1(obj0, 50);
    var obj2 = createLevel2(obj1, 25);

    var sum = 0;
    for (var iter = 0; iter < 1000; iter = iter + 1) {
        obj0.baseVal = 100 + (iter & 7);
        sum = sum + computeChain(obj2);
    }
    return sum;
}

runPrototypeBench();
