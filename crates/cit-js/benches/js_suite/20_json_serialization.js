// 20_json_serialization.js
// Object Tree Traversal & Serialization Simulation
// Tests: Nested object property access, deep tree traversal, property aggregation.

function createUser(id, age, loginCount) {
    return {
        id: id,
        age: age,
        metadata: { loginCount: loginCount, active: 1 },
    };
}

function processUsers(users, count) {
    var totalAge = 0;
    var totalLogins = 0;
    for (var i = 0; i < count; i = i + 1) {
        var u = users[i];
        totalAge = totalAge + u.age;
        totalLogins = totalLogins + u.metadata.loginCount;
    }
    return totalAge + totalLogins;
}

function runJsonSerializationBench() {
    var userList = [
        createUser(1, 25, 100),
        createUser(2, 30, 200),
        createUser(3, 35, 150),
        createUser(4, 28, 90),
        createUser(5, 42, 310),
        createUser(6, 22, 50),
        createUser(7, 31, 180),
        createUser(8, 29, 210),
        createUser(9, 45, 400),
        createUser(10, 38, 270),
    ];

    var checksum = 0;
    for (var iter = 0; iter < 500; iter = iter + 1) {
        userList[iter % 10].age = 25 + (iter & 7);
        checksum = checksum + processUsers(userList, 10);
    }
    return checksum;
}

runJsonSerializationBench();
