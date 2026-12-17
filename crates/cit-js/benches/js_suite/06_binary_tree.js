// 06_binary_tree.js
// Binary Search Tree (BST) Operations
// Tests: Dynamic heap object creation, property access, recursive search, null checks.

function createNode(val) {
    return { val: val, left: null, right: null };
}

function insertNode(root, val) {
    if (root === null) {
        return createNode(val);
    }
    if (val < root.val) {
        root.left = insertNode(root.left, val);
    } else {
        root.right = insertNode(root.right, val);
    }
    return root;
}

function searchNode(root, val) {
    if (root === null) {
        return 0;
    }
    if (root.val === val) {
        return 1;
    }
    if (val < root.val) {
        return searchNode(root.left, val);
    }
    return searchNode(root.right, val);
}

function sumTree(root) {
    if (root === null) {
        return 0;
    }
    return root.val + sumTree(root.left) + sumTree(root.right);
}

function runTreeBench() {
    var root = null;
    var seed = 987654321;
    for (var i = 0; i < 100; i = i + 1) {
        seed = (seed * 1664525 + 1013904223) & 0x7fffffff;
        var val = seed % 1000;
        root = insertNode(root, val);
    }

    var foundCount = 0;
    for (var i = 0; i < 200; i = i + 1) {
        seed = (seed * 1664525 + 1013904223) & 0x7fffffff;
        var val = seed % 1000;
        foundCount = foundCount + searchNode(root, val);
    }

    return sumTree(root) + foundCount;
}

runTreeBench();
