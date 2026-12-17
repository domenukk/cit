// 09_polymorphic_shapes.js
// Polymorphic Object Hierarchy & PIC Stress
// Tests: Polymorphic object shapes, dynamic type dispatch, field access across shapes.

function createCircle(r) {
    return { type: 1, val1: r, val2: 0.0 };
}

function createRectangle(w, h) {
    return { type: 2, val1: w, val2: h };
}

function createTriangle(b, h) {
    return { type: 3, val1: b, val2: h };
}

function computeArea(shape) {
    if (shape.type === 1) {
        return 3.14159 * shape.val1 * shape.val1;
    } else if (shape.type === 2) {
        return shape.val1 * shape.val2;
    } else if (shape.type === 3) {
        return 0.5 * shape.val1 * shape.val2;
    }
    return 0.0;
}

function runShapeBench() {
    var shapes = [
        createCircle(10.0),
        createRectangle(20.0, 30.0),
        createTriangle(15.0, 25.0),
        createCircle(5.0),
        createRectangle(12.0, 18.0),
    ];

    var totalArea = 0.0;
    for (var iter = 0; iter < 1000; iter = iter + 1) {
        shapes[iter % 5].val1 = 10.0 + (iter & 3);
        for (var i = 0; i < 5; i = i + 1) {
            totalArea = totalArea + computeArea(shapes[i]);
        }
    }
    return totalArea;
}

runShapeBench();
