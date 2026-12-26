// one island's velocity-solve input, fixed size so a GPU thread can index it
#pragma once
#include <Box2D/Dynamics/b2FlatSolver.h>
constexpr int NJ = 8, NC = 64, NB = 16;
struct FlatRecord {
    int nj, nc, nb, iters;
    b2FlatJoint j[NJ];
    b2ContactVelocityConstraint c[NC];
    b2Velocity v[NB];
};
// the whole velocity phase, as b2Island::Solve runs it
inline void solve_record(FlatRecord &r) {
    for (int i = 0; i < r.iters; ++i) {
        for (int k = 0; k < r.nj; ++k) {
            b2FlatSolveJoint(r.j[k], r.v);
        }
        b2FlatSolveContacts(r.c, r.nc, r.v);
    }
}
