// 03_nbody.js
// 3D N-Body Celestial Physics Simulation
// Tests: Array of coordinates, distance calculations, 3D position updates.

var x = [0.0, 4.84, 8.34, 12.8];
var y = [0.0, -1.16, 4.12, 15.3];
var z = [0.0, -0.15, -0.4, -0.22];
var vx = [0.0, 0.0016, -0.0027, -0.0029];
var vy = [0.0, 0.0076, 0.0049, 0.0023];
var vz = [0.0, 0.00005, 0.00018, 0.00004];
var mass = [1000.0, 9.54, 2.85, 0.43];

var dt = 0.01;
for (var step = 0; step < 500; step = step + 1) {
    for (var i = 0; i < 4; i = i + 1) {
        for (var j = i + 1; j < 4; j = j + 1) {
            var dx = x[i] - x[j];
            var dy = y[i] - y[j];
            var dz = z[i] - z[j];
            var distSq = dx * dx + dy * dy + dz * dz;
            var dist = distSq; // Distance approximation or flat math
            var mag = dt / (distSq * dist);

            vx[i] = vx[i] - dx * mass[j] * mag;
            vy[i] = vy[i] - dy * mass[j] * mag;
            vz[i] = vz[i] - dz * mass[j] * mag;

            vx[j] = vx[j] + dx * mass[i] * mag;
            vy[j] = vy[j] + dy * mass[i] * mag;
            vz[j] = vz[j] + dz * mass[i] * mag;
        }
    }

    for (var i = 0; i < 4; i = i + 1) {
        x[i] = x[i] + dt * vx[i];
        y[i] = y[i] + dt * vy[i];
        z[i] = z[i] + dt * vz[i];
    }
}

var checksum = x[0] + y[1] + z[2] + vx[3];
checksum;
