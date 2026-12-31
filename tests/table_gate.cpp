// a table opened again keeps the rows up to the saved state only, so a killed run leaves no gap and no overlap
#include <filesystem>
#include <sstream>
#include "table.hpp"

int main() {
    const auto dir = std::filesystem::temp_directory_path() / "goi_table_gate";
    std::filesystem::remove_all(dir), std::filesystem::create_directories(dir);
    const std::string path = (dir / "log.csv").string(), names = "round,actions,x";
    const auto text = [&] {
        std::stringstream all;
        all << std::ifstream(path).rdbuf();
        return all.str();
    };
    int failed = 0;
    const auto check = [&](bool ok, const char *what) {
        if (!ok) {
            std::fprintf(stderr, "table_gate: %s\n", what), failed = 1;
        }
    };
    {
        Table t(path, names, 1, 0);
        t.add("0,100,a"), t.add("1,200,b"), t.add("2,300,c");
    }
    std::ofstream(path, std::ios::app) << "3,4"; // killed part-way through a line
    {
        Table t(path, names, 1, 200);
        t.add("2,300,d");
    }
    check(text() == names + "\n0,100,a\n1,200,b\n2,300,d\n", "does not go on from the saved state");
    std::ofstream(path, std::ios::app) << "3,250"; // would pass as a row of 250 actions
    {
        const Table t(path, names, 1, 300);
    }
    check(text() == names + "\n0,100,a\n1,200,b\n2,300,d\n", "keeps a line cut short");
    bool refused = false;
    try {
        const Table t(path, "other,names", 1, 300);
    } catch (const std::runtime_error &) {
        refused = true;
    }
    check(refused && text() == names + "\n0,100,a\n1,200,b\n2,300,d\n", "does not refuse a table with other columns");
    std::filesystem::remove_all(dir);
    if (failed == 0) {
        std::puts("a killed run's tables go on with no gap");
    }
    return failed;
}
