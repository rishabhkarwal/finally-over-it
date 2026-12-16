// gate: Unity's Transform write-back and GetPosition, replayed on the Player chain, bit for bit against the game
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "dump_reader.hpp"
#include "transform.hpp"

namespace {

struct BodyPose {
    uint32_t flags;
    float x, y, angle;
};

constexpr uint32_t AWAKE = 0x2;

bool same(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

bool same(const goi::F4 &a, const goi::F4 &b, bool with_w) {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z) && (!with_w || same(a.w, b.w));
}

} // namespace

int main(int argc, char **argv) {
    DumpReader r;
    if (argc != 2 || !open_dump(argv[1], r)) {
        std::fprintf(stderr, "usage: transform_gate recs/transforms.bin (run the transform probe to record it)\n");
        return 77;
    }
    const auto n = r.get<int32_t>();
    goi::Hierarchy h;
    h.parent.resize(n);
    r.take(h.parent.data(), sizeof(int32_t) * n);
    const auto frames = r.get<int32_t>();
    // locals as the next step begins, after Update and LateUpdate scripts, and straight after the write-back
    std::vector<std::vector<goi::Local>> locals(frames, std::vector<goi::Local>(n));
    std::vector<std::vector<goi::Local>> after(frames, std::vector<goi::Local>(n));
    // b2Body pose straight after the step, and as the next step begins (after the transform sync)
    std::vector<std::vector<BodyPose>> poses(frames, std::vector<BodyPose>(n));
    std::vector<std::vector<BodyPose>> synced(frames, std::vector<BodyPose>(n));
    for (int f = 0; f < frames; f++) {
        for (auto *set : {&locals[f], &after[f]}) {
            for (goi::Local &l : *set) {
                float v[10];
                r.take(v, sizeof v);
                l = {{v[0], v[1], v[2], 0.0F}, {v[3], v[4], v[5], v[6]}, {v[7], v[8], v[9], 0.0F}};
            }
        }
        for (BodyPose &p : poses[f]) {
            r.take(&p, sizeof p);
        }
        for (BodyPose &p : synced[f]) {
            float v[13];
            r.take(v, sizeof v);
            p = {0, v[0], v[1], v[11]};
        }
    }
    const auto tips = r.get<int32_t>();
    std::vector<goi::F4> tip(tips);
    for (goi::F4 &t : tip) {
        r.take(&t, 3 * sizeof(float));
    }
    if (!r.done()) {
        std::fprintf(stderr, "transforms dump has %zu extra bytes\n", r.bytes.size() - r.at);
        return 1;
    }
    int local_diffs = 0;
    for (int f = 1; f < frames; f++) {
        h.local = locals[f - 1];
        for (int i = 0; i < n; i++) {
            // the nearest ancestor Rigidbody2D, skips the sleep test; every parent here holds a body
            if (h.parent[i] >= 0 || (poses[f][i].flags & AWAKE) != 0) {
                goi::write_back(h, i, poses[f][i].x, poses[f][i].y, poses[f][i].angle);
            }
        }
        for (int i = 0; i < n; i++) {
            const goi::Local &got = h.local[i];
            const goi::Local &want = after[f][i];
            if (!same(got.pos, want.pos, false) || !same(got.rot, want.rot, true)) {
                if (local_diffs++ < 5) {
                    std::fprintf(stderr,
                                 "frame %d body %d: pos %a %a %a rot %a %a %a %a, game %a %a %a rot %a %a %a %a\n", f,
                                 i, got.pos.x, got.pos.y, got.pos.z, got.rot.x, got.rot.y, got.rot.z, got.rot.w,
                                 want.pos.x, want.pos.y, want.pos.z, want.rot.x, want.rot.y, want.rot.z, want.rot.w);
                }
            }
        }
    }
    int tip_diffs = 0;
    for (int f = 0; f < tips; f++) {
        h.local = locals[f];
        if (!same(goi::world_position(h, n - 1), tip[f], false)) {
            tip_diffs++;
        }
    }
    // pre-step sync: a body a script moved, itself or via an ancestor, takes its world xy; Cursor (0) never syncs
    int sync_diffs = 0;
    for (int f = 1; f < frames; f++) {
        h.local = locals[f];
        for (int i = 1; i < n; i++) {
            bool moved = false;
            for (int32_t a = i; a >= 0 && !moved; a = h.parent[a]) {
                moved =
                    !same(locals[f][a].pos, after[f][a].pos, false) || !same(locals[f][a].rot, after[f][a].rot, true);
            }
            const goi::F4 w = goi::world_position(h, i);
            const float x = moved ? w.x : poses[f][i].x;
            const float y = moved ? w.y : poses[f][i].y;
            if (!same(x, synced[f][i].x) || !same(y, synced[f][i].y) || !same(poses[f][i].angle, synced[f][i].angle)) {
                sync_diffs++;
            }
        }
    }
    // LateUpdate sets Hub (body 2) to its world xy and an animated z; given the game's z, SetPosition must re-round xy
    int hub_diffs = 0;
    for (int f = 1; f < frames; f++) {
        h.local = after[f];
        const goi::F4 w = goi::world_position(h, 2);
        const bool moved = goi::set_position(h, 2, {w.x, w.y, locals[f][2].pos.z, 0.0F});
        if (!same(h.local[2].pos, locals[f][2].pos, false) ||
            moved != !same(after[f][2].pos, locals[f][2].pos, false)) {
            if (hub_diffs++ < 5) {
                std::fprintf(stderr, "frame %d hub: %a %a %a, game %a %a %a\n", f, h.local[2].pos.x, h.local[2].pos.y,
                             h.local[2].pos.z, locals[f][2].pos.x, locals[f][2].pos.y, locals[f][2].pos.z);
            }
        }
    }
    std::printf(
        "%d frames x %d bodies: %d locals differ, %d synced poses differ, %d hub poses differ; %d tip positions, "
        "%d differ\n",
        frames - 1, n, local_diffs, sync_diffs, hub_diffs, tips, tip_diffs);
    return local_diffs == 0 && sync_diffs == 0 && hub_diffs == 0 && tip_diffs == 0 ? 0 : 1;
}
