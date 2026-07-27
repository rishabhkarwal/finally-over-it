// expose WorldPool to Python as goi_native.WorldPool; step takes [N, 2] float32 actions and returns [N, 85] float32 obs, with no Python objects per step
#include "world_pool.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <stdexcept>

namespace py = pybind11;
using namespace goi;

PYBIND11_MODULE(goi_native, m) {
    m.doc() = "Native Box2D N-world pool for GOI RL (drop-in PPO vec backend)";

    py::class_<WorldPool>(m, "WorldPool")
        .def(py::init<const std::string&, int, int>(),
             py::arg("spec_path"), py::arg("n"), py::arg("threads") = -1)
        .def_property_readonly("n", &WorldPool::n)
        .def_property_readonly("obs_dim", &WorldPool::obs_dim)

        // step(actions[N, 2] f32) -> obs[N, 85] f32
        .def("step", [](WorldPool& self,
                        py::array_t<float, py::array::c_style | py::array::forcecast> actions) {
            int N = self.n();
            if (actions.ndim() != 2 || actions.shape(0) != N || actions.shape(1) != 2)
                throw std::runtime_error("actions must be [N,2] float32");
            auto obs = py::array_t<float>({(py::ssize_t)N, (py::ssize_t)self.obs_dim()});
            {
                py::gil_scoped_release rel;  // physics runs without the GIL
                self.step(actions.data(), obs.mutable_data());
            }
            return obs;
        }, py::arg("actions"))

        // observe() -> obs[N, 85] f32, the first obs after a reset, without stepping
        .def("observe", [](WorldPool& self) {
            int N = self.n();
            auto obs = py::array_t<float>({(py::ssize_t)N, (py::ssize_t)self.obs_dim()});
            { py::gil_scoped_release rel; self.observe(obs.mutable_data()); }
            return obs;
        })

        // reset_place(px[N], py[N] f32): place, snap, 30-tick settle, snap(reset=False); the caller runs the outer settle with step()
        .def("reset_place", [](WorldPool& self,
                               py::array_t<float, py::array::c_style | py::array::forcecast> px,
                               py::array_t<float, py::array::c_style | py::array::forcecast> py_) {
            int N = self.n();
            if (px.size() != N || py_.size() != N)
                throw std::runtime_error("px/py must be length N");
            { py::gil_scoped_release rel; self.reset_place(px.data(), py_.data()); }
        }, py::arg("px"), py::arg("py"))

        // reset_place_one(i, px, py): reset only world i, for independent auto-reset
        .def("reset_place_one", [](WorldPool& self, int i, float px, float py) {
            if (i < 0 || i >= self.n()) throw std::runtime_error("world index out of range");
            py::gil_scoped_release rel;
            self.reset_place_one(i, px, py);
        }, py::arg("i"), py::arg("px"), py::arg("py"))

        // render_state() -> [N, 5] f32 [pot_x, pot_y, pot_angle, tip_x, tip_y] for the viewer
        .def("render_state", [](WorldPool& self) {
            int N = self.n();
            auto out = py::array_t<float>({(py::ssize_t)N, (py::ssize_t)5});
            self.render_state(out.mutable_data());
            return out;
        })

        // calibrate(game_angle_deg, game_ext): set the reporting offsets once
        .def("calibrate", &WorldPool::calibrate,
             py::arg("game_angle_deg"), py::arg("game_ext"));
}
