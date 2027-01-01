// settings keep their defaults, survive a file unchanged, lose to the environment, and a wrong one is refused
#include <cstdio>
#include <sstream>
#include <Box2D/Dynamics/Contacts/b2Contact.h>
#include "hand.hpp"

namespace {
int failed = 0;
void check(bool ok, const std::string &what) {
    if (!ok) {
        std::fprintf(stderr, "settings_gate: %s\n", what.c_str()), failed = 1;
    }
}
template <class F> bool refused(const F &f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}
std::string text_of(Settings &s, const std::string &path) {
    s.save(path);
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    return text.str();
}
constexpr const char *DEFAULTS =
    "SEED -1\nHIDDEN 0\nEPOCHS 4\nMINIBATCH 16384\nLEARNING_RATE 0.000300000014\nGAMMA 0.995000005\n"
    "LAMBDA 0.949999988\nCLIP 0.200000003\nENTROPY 0.00300000003\nVALUE_WEIGHT 0.5\n"
    "MAX_GRAD_NORM 0.5\nTARGET_KL 0.0299999993\nBOUND 0\nHALVES -1\nSTEPS 32\nSMOOTH 0\nKL_GOAL 0\n"
    "CLOCK -1\nBREATH_AT -1\nIMITATE 0\nRUN_UP 0\nSMALL_ERROR 0.5\nLARGE_ERROR 2\n"
    "EXACT 0.200000003\nLARGE_SHARE 0.200000003\nWHOLE -1\nSEEK 0\nNEAR_PATH 5\nKEPT_SPEED 6\n"
    "TIME_COST 0.0599999987\nWIN_PAY 5\nFALL_PAY 0\nPACE_PAY 0\nMETRE_PAY 0\nWIDE 4\nMOST_PAY 1.5\nFAST_PAY 0\n"
    "SPLIT 240\nSLOW_COST 0\nSLOW_ENTROPY 0\nPOSE_PAY 0\n"
    "LOST 10\nFALL 20\nGAIN 12\nSTALL 1200\nPRACTICE 800\nAUTO 0\nCHECK_EVERY 20\nFINISHED 0.800000012\nHELD 3\n"
    "EASE 0.600000024\nPLATEAU 15\nLATE_ENTROPY 0.00300000003\nFAST_COST 1\nRAMP 500\nTEST_EVERY 250\nTEST_WORLDS "
    "2048\nCOLLAPSE 1.25\n"
    "PATIENCE 6\nKEEP_EVERY 0\nHUMAN -1\nHUMAN_EASE 1\n"
    "HUMAN_MM 0.175999999\nHUMAN_SPEED 85.1999969\nHOLD_FRAMES 0\nMOUSE_SCALE 0\nINPUTS 0\n";
} // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "goi_settings_gate";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "settings.txt").string(), other = (dir / "other.txt").string();
    // a variable left in the shell would win over what is tested here
    Settings names;
    names.each([](const char *name, auto &) { unsetenv(name); });

    Settings s;
    check(text_of(s, path) == DEFAULTS, "a default has changed: " + text_of(s, path));
    check(human_hand(s).delay == -1 && human_hand(s).mm == HAND_MM, "by default there is no hand");

    s.ppo.lambda = 0.975f, s.breath_at = 4.83817768f, s.clock = 2177, s.human = 0, s.human_ease = 1.1f;
    s.starts = "a climb.moves", s.teach = "one two", s.wide = 1.0f / 3, s.paths = "a.bin", s.pace_pay = 1.5f,
    s.pose_pay = 0.5f;
    const std::string want = text_of(s, path);
    Settings back;
    back.load(path);
    check(text_of(back, other) == want, "a file does not read back as it was written");

    setenv("LAMBDA", "0.5", 1), setenv("HUMAN_EASE", "", 1);
    const Settings mixed = settings_of((dir / "ppo.bin").string());
    check(mixed.ppo.lambda == 0.5f && mixed.clock == 2177, "the environment wins, and only where it is set");
    check(mixed.human_ease == 1.1f, "an empty variable is one that is not set");
    unsetenv("LAMBDA"), unsetenv("HUMAN_EASE");

    const auto refuses = [&](const std::string &line) {
        std::ofstream(other) << line << '\n';
        check(refused([&] {
                  Settings bad;
                  bad.load(other), bad.check(), human_hand(bad);
              }),
              "accepts " + line);
    };
    for (const char *line : {"LAMDA 0.5",    "LAMBDA",
                             "LAMBDA x",     "LAMBDA 0.5 0.6",
                             "LAMBDA nan",   "STEPS 1.5",
                             "STEPS 0",      "STEPS 99999999999",
                             "GAMMA 1",      "PACE_PAY 1.5",
                             "IMITATE 1",    "HUMAN 9",
                             "HUMAN_EASE 2", "STARTS some.moves",
                             "SEED -2",      "PATHS paths.bin",
                             "POSE_PAY 0.5", "WIDE 0",
                             "RUN_UP 1",     "EXACT 0.9",
                             "EASE 0.9",     "RAMP 0",
                             "METRE_PAY 0.1"}) {
        refuses(line);
    }
    check(refused([&] { Settings().load((dir / "none").string()); }), "accepts a file that is not there");

    Settings run;
    run.built(2, 12.0f, 256), run.built(2, 12.0f, 256);
    check(refused([&] { run.built(4, 12.0f, 256); }) && refused([&] { run.built(2, 24.0f, 256); }) &&
              refused([&] { run.built(2, 12.0f, 496); }),
          "accepts settings of a trainer that was built another way");
    std::filesystem::remove_all(dir);
    return failed;
}
