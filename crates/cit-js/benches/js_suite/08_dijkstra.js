// 08_dijkstra.js
// Dijkstra Shortest Path Algorithm with Min-Heap
// Tests: Array operations, priority queue min-heap, graph adjacency list, dynamic objects.

function heapPush(heap, heapLen, node, dist) {
    heap[heapLen] = { node: node, dist: dist };
    var idx = heapLen;
    while (idx > 0) {
        var parentIdx = ((idx - 1) / 2) | 0;
        if (heap[idx].dist < heap[parentIdx].dist) {
            var temp = heap[idx];
            heap[idx] = heap[parentIdx];
            heap[parentIdx] = temp;
            idx = parentIdx;
        } else {
            break;
        }
    }
    return heapLen + 1;
}

function heapPop(heap, heapLen) {
    if (heapLen === 0) return 0;
    var end = heap[heapLen - 1];
    var newLen = heapLen - 1;
    if (newLen > 0) {
        heap[0] = end;
        var idx = 0;
        while (1 === 1) {
            var left = 2 * idx + 1;
            var right = 2 * idx + 2;
            var smallest = idx;

            if (left < newLen && heap[left].dist < heap[smallest].dist) {
                smallest = left;
            }
            if (right < newLen && heap[right].dist < heap[smallest].dist) {
                smallest = right;
            }
            if (smallest !== idx) {
                var temp = heap[idx];
                heap[idx] = heap[smallest];
                heap[smallest] = temp;
                idx = smallest;
            } else {
                break;
            }
        }
    }
    return newLen;
}

function runDijkstraBench() {
    var graph = [
        [
            { to: 1, weight: 10 },
            { to: 2, weight: 3 },
        ],
        [
            { to: 2, weight: 1 },
            { to: 3, weight: 2 },
        ],
        [
            { to: 1, weight: 4 },
            { to: 3, weight: 8 },
            { to: 4, weight: 2 },
        ],
        [{ to: 4, weight: 7 }],
        [{ to: 3, weight: 9 }],
    ];

    var dist = [0, 1000, 1000, 1000, 1000];
    var heap = [{ node: 0, dist: 0 }, null, null, null, null, null, null, null, null, null];
    var heapLen = 1;

    for (var iter = 0; iter < 100; iter = iter + 1) {
        if ((iter & 1) === 0) {
            dist[0] = 0;
            dist[1] = 1000;
            dist[2] = 1000;
            dist[3] = 1000;
            dist[4] = 1000;
            heapLen = 1;
        }
        for (var u = 0; u < 5; u = u + 1) {
            var neighbors = graph[u];
            for (var i = 0; i < neighbors.length; i = i + 1) {
                var edge = neighbors[i];
                var v = edge.to;
                var w = edge.weight;
                if (dist[u] + w < dist[v]) {
                    dist[v] = dist[u] + w;
                    heapLen = heapPush(heap, heapLen, v, dist[v]);
                }
            }
        }
    }

    var sumDist = 0;
    for (var i = 0; i < 5; i = i + 1) {
        sumDist = sumDist + dist[i];
    }
    return sumDist;
}

runDijkstraBench();
