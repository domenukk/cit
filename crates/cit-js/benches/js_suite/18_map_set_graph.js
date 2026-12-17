// 18_map_set_graph.js
// Graph Traversal and BFS Cycle Detection
// Tests: Array-based graph adjacency list, visited tracking, BFS queue operations.

function bfs(adjMatrix, numNodes, startNode) {
    var visited = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    var queue = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    var head = 0;
    var tail = 0;

    visited[startNode] = 1;
    queue[tail] = startNode;
    tail = tail + 1;

    var count = 0;
    while (head < tail) {
        var node = queue[head];
        head = head + 1;
        count = count + 1;

        for (var v = 0; v < numNodes; v = v + 1) {
            if (adjMatrix[node * numNodes + v] === 1 && visited[v] === 0) {
                visited[v] = 1;
                queue[tail] = v;
                tail = tail + 1;
            }
        }
    }
    return count;
}

function runGraphBench() {
    var N = 8;
    var adjMatrix = [
        0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1,
        0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1,
        1, 0,
    ];

    var totalVisited = 0;
    for (var iter = 0; iter < 500; iter = iter + 1) {
        totalVisited = totalVisited + bfs(adjMatrix, N, 0);
    }
    return totalVisited;
}

runGraphBench();
