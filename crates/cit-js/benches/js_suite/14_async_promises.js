// 14_async_promises.js
// Asynchronous Pipeline Task Queue Simulation
// Tests: Array-backed task queue processing, stateful step resolution, non-blocking step loop.

function processTaskStep(taskState) {
    if (taskState.status === 0) {
        taskState.val = taskState.val * 2;
        taskState.status = 1;
        return 0;
    } else if (taskState.status === 1) {
        taskState.val = taskState.val + 5;
        taskState.status = 2;
        return 1;
    }
    return 2;
}

var taskQueue = [
    { id: 1, val: 10, status: 0 },
    { id: 2, val: 20, status: 0 },
    { id: 3, val: 30, status: 0 },
    { id: 4, val: 40, status: 0 },
    { id: 5, val: 50, status: 0 },
];

var totalResolved = 0;
for (var iter = 0; iter < 500; iter = iter + 1) {
    for (var i = 0; i < 5; i = i + 1) {
        taskQueue[i].status = 0;
        processTaskStep(taskQueue[i]);
        processTaskStep(taskQueue[i]);
        totalResolved = totalResolved + taskQueue[i].val;
    }
}
totalResolved;
