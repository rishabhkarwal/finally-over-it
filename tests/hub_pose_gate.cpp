// replays the Animator's hand over a climb recorded in the game: Breathe's clock, the dude's z and the hand's z, bit
// for bit
#include "hub_pose.hpp"

#include <bit>
#include <cstdio>
#include <exception>

namespace {

// one frame of the plugin's pose dump; `bone` is unused here
struct Row {
    float place[2], breath, hub_euler, hand_z, dude_z, hub[2], dt, bone[11][10];
};

constexpr int OPENING = 80; // frames the opening's animation still plays in, which the port leaves out

int same(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) ? 1 : 0;
}

int run(const char *animation, const char *poses) {
    std::FILE *f = std::fopen(poses, "rb");
    if (f == nullptr) {
        std::printf("no %s: record it with the pose dump\n", poses);
        return 77;
    }
    std::vector<Row> rows;
    for (Row r; std::fread(&r, sizeof r, 1, f) == 1;) {
        rows.push_back(r);
    }
    std::fclose(f);
    const auto a = goi::load_animation(animation);
    int frames = 0, hand = 0, dude = 0, clock = 0;
    for (std::size_t i = OPENING; i < rows.size(); ++i, ++frames) {
        const Row &r = rows[i];
        hand += same(goi::hand_z(a[0], goi::breathe(a[0], r.breath), {r.place[0], r.place[1]}, r.dude_z), r.hand_z);
        dude += same(goi::nearest_spline_z(a[0], {r.hub[0], r.hub[1]}), r.dude_z);
        clock += same(goi::next_breath(a[0], rows[i - 1].breath, r.dt), r.breath);
    }
    std::printf("%d frames: hand z %d, dude z %d, breath %d match\n", frames, hand, dude, clock);
    return frames > 0 && hand == frames && dude == frames && clock == frames ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s hub.bin poses.bin\n", argv[0]);
        return 2;
    }
    try {
        return run(argv[1], argv[2]);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
