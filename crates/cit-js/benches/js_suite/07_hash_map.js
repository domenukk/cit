// 07_hash_map.js
// Custom Hash Table Implementation
// Tests: Array of buckets, linked-list entries, property access, integer hashing.

function hashKey(key, capacity) {
    var h = (key * 2654435761) | 0;
    if (h < 0) h = -h;
    return h % capacity;
}

function mapPut(buckets, capacity, key, value) {
    var idx = hashKey(key, capacity);
    var head = buckets[idx];
    var curr = head;
    while (curr !== null) {
        if (curr.key === key) {
            curr.value = value;
            return;
        }
        curr = curr.next;
    }
    buckets[idx] = { key: key, value: value, next: head };
}

function mapGet(buckets, capacity, key) {
    var idx = hashKey(key, capacity);
    var curr = buckets[idx];
    while (curr !== null) {
        if (curr.key === key) {
            return curr.value;
        }
        curr = curr.next;
    }
    return -1;
}

function runHashMapBench() {
    var capacity = 32;
    var buckets = [
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
    ];

    for (var i = 0; i < 200; i = i + 1) {
        mapPut(buckets, capacity, i, i * 10);
    }

    var sum = 0;
    for (var i = 0; i < 200; i = i + 1) {
        sum = sum + mapGet(buckets, capacity, i);
    }
    return sum;
}

runHashMapBench();
