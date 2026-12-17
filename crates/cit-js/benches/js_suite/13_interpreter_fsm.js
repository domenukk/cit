// 13_interpreter_fsm.js
// Bytecode VM / Finite State Machine simulation
// Tests: Control flow, switch/if state transitions, arithmetic accumulators.

function runVM(steps) {
    var state = 0;
    var acc = 0;
    for (var i = 0; i < steps; i = i + 1) {
        if (state === 0) {
            acc = acc + 3;
            state = 1;
        } else if (state === 1) {
            acc = acc * 2;
            state = 2;
        } else if (state === 2) {
            acc = acc - 1;
            state = 0;
        }
    }
    return acc;
}

var result = 0;
for (var run = 0; run < 500; run = run + 1) {
    result = result + runVM(100);
}
result;
