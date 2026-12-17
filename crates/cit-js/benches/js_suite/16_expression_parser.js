// 16_expression_parser.js
// Recursive Descent Math Expression Parser & AST Evaluator
// Tests: Array of tokens, recursive AST evaluation, pattern matching with nested objects.

function evalAST(node) {
    if (node.op === "num") {
        return node.val;
    }
    var leftVal = evalAST(node.left);
    var rightVal = evalAST(node.right);
    if (node.op === "+") return leftVal + rightVal;
    if (node.op === "-") return leftVal - rightVal;
    if (node.op === "*") return leftVal * rightVal;
    if (node.op === "/") return (leftVal / rightVal) | 0;
    return 0;
}

function runParserBench() {
    // AST for: ((10 + 20 * 30) - (40 / 5 + 6)) * 2 + 100
    var rightLeaf = { op: "num", val: 100 };
    var ast = {
        op: "+",
        left: {
            op: "*",
            left: {
                op: "-",
                left: {
                    op: "+",
                    left: { op: "num", val: 10 },
                    right: {
                        op: "*",
                        left: { op: "num", val: 20 },
                        right: { op: "num", val: 30 },
                    },
                },
                right: {
                    op: "+",
                    left: {
                        op: "/",
                        left: { op: "num", val: 40 },
                        right: { op: "num", val: 5 },
                    },
                    right: { op: "num", val: 6 },
                },
            },
            right: { op: "num", val: 2 },
        },
        right: rightLeaf,
    };

    var sumEval = 0;
    for (var iter = 0; iter < 1000; iter = iter + 1) {
        rightLeaf.val = 100 + (iter & 7);
        sumEval = sumEval + evalAST(ast);
    }
    return sumEval;
}

runParserBench();
