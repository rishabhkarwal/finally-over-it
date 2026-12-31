// a csv file of a run, one row at a time; opened again it goes on from the last saved state, with no gap or overlap
#pragma once
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

class Table {
  public:
    // the rows after `actions`, the number in `column`, are of a run that was killed before it saved them
    Table(const std::string &path, const std::string &names, int column, long long actions) : path(path) {
        std::string kept = names + '\n';
        if (std::ifstream old(path); old) {
            std::string line;
            if (std::getline(old, line) && line != names) {
                throw std::runtime_error(path + " is of another trainer: move it away to start a new one");
            }
            // a last line cut short has no end
            while (std::getline(old, line) && !old.eof()) {
                size_t at = 0;
                for (int k = 0; k < column; ++k) {
                    at = line.find(',', at) + 1;
                }
                if (std::strtoll(line.c_str() + at, nullptr, 10) <= actions) {
                    kept += line + '\n';
                }
            }
        }
        std::ofstream file(path + ".part");
        file << kept, file.close();
        if (!file || std::rename((path + ".part").c_str(), path.c_str()) != 0) {
            throw std::runtime_error("cannot write " + path);
        }
        out.reset(std::fopen(path.c_str(), "a"));
        if (!out) {
            throw std::runtime_error("cannot open " + path);
        }
    }
    void add(const std::string &row) {
        if (std::fprintf(out.get(), "%s\n", row.c_str()) < 0 || std::fflush(out.get()) != 0) {
            throw std::runtime_error("cannot write " + path);
        }
    }

  private:
    struct Close {
        void operator()(std::FILE *f) const { std::fclose(f); }
    };
    std::string path;
    std::unique_ptr<std::FILE, Close> out;
};
