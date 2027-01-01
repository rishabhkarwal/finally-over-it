cmake_minimum_required(VERSION 3.28)
project(goi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The game rounds every float operation apart (SSE, no FMA), so the build must never contract or reassociate
add_compile_options(-Wall -Wextra -Wpedantic -Werror -ffp-contract=off -fno-fast-math)
# inlining across box2d's files: 64 games on 8 threads went from 80.7k to 90.5k frames/s, bit for bit the same
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)

add_library(goi_sim INTERFACE)
target_include_directories(goi_sim INTERFACE sim)

enable_testing()

add_executable(sincosf_port tests/sincosf_check.cpp)
target_link_libraries(sincosf_port PRIVATE goi_sim)
add_test(NAME no_fma COMMAND ${CMAKE_SOURCE_DIR}/tests/no_fma.sh $<TARGET_FILE:sincosf_port>)
add_executable(atan2f_port tests/atan2f_check.cpp)
target_link_libraries(atan2f_port PRIVATE goi_sim)

# the reference the game calls is macOS's x86_64 libsystem_m, which an Apple silicon Mac runs through Rosetta
if(APPLE)
    foreach(function sincosf atan2f)
        string(TOUPPER ${function} upper)
        add_executable(${function}_ref tests/${function}_check.cpp)
        target_link_libraries(${function}_ref PRIVATE goi_sim)
        target_compile_definitions(${function}_ref PRIVATE GOI_${upper}_REFERENCE)
        set_target_properties(${function}_ref PROPERTIES OSX_ARCHITECTURES x86_64)
    endforeach()
    add_test(NAME sincosf_exhaustive COMMAND ${CMAKE_SOURCE_DIR}/tests/libm_gate.sh sincosf $<TARGET_FILE:sincosf_ref> $<TARGET_FILE:sincosf_port>)
    add_test(NAME atan2f_sampled COMMAND ${CMAKE_SOURCE_DIR}/tests/libm_gate.sh atan2f $<TARGET_FILE:atan2f_ref> $<TARGET_FILE:atan2f_port>)
endif()

# Box2D 2.3.0 forked with Unity's changes, each marked `// game:`
file(GLOB_RECURSE BOX2D_SOURCES CONFIGURE_DEPENDS third_party/box2d/Box2D/*.cpp)
add_library(box2d STATIC ${BOX2D_SOURCES})
target_include_directories(box2d SYSTEM PUBLIC third_party/box2d)
target_link_libraries(box2d PUBLIC goi_sim)
target_compile_options(box2d PRIVATE -Wno-error)
set_target_properties(box2d PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(step_gate tests/step_gate.cpp)
target_link_libraries(step_gate PRIVATE goi_sim box2d)
add_test(NAME step_gate COMMAND ${CMAKE_SOURCE_DIR}/tests/step_gate.sh $<TARGET_FILE:step_gate> ${CMAKE_SOURCE_DIR}/recs/steps)
set_tests_properties(step_gate PROPERTIES SKIP_RETURN_CODE 77)

add_test(NAME ghost_gate COMMAND ${CMAKE_SOURCE_DIR}/tests/ghost_gate.py)
set_tests_properties(ghost_gate PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME run_gate COMMAND ${CMAKE_SOURCE_DIR}/tests/run_gate.sh ${CMAKE_SOURCE_DIR}/tools/run)

add_executable(curve_gate tests/curve_gate.cpp)
target_link_libraries(curve_gate PRIVATE goi_sim)
add_test(NAME curve_gate COMMAND curve_gate ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(curve_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(cut_gate tests/cut_gate.cpp)
target_link_libraries(cut_gate PRIVATE goi_sim box2d)
add_test(NAME cut_gate COMMAND cut_gate ${CMAKE_SOURCE_DIR}/recs/cuts.bin)
set_tests_properties(cut_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(hub_pose_gate tests/hub_pose_gate.cpp)
target_link_libraries(hub_pose_gate PRIVATE goi_sim)
add_test(NAME hub_pose_gate COMMAND hub_pose_gate ${CMAKE_SOURCE_DIR}/recs/hub/hub.bin ${CMAKE_SOURCE_DIR}/recs/hub/live_pose.bin)
set_tests_properties(hub_pose_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(player_control_gate tests/player_control_gate.cpp)
target_link_libraries(player_control_gate PRIVATE goi_sim)
add_test(NAME player_control_gate COMMAND player_control_gate ${CMAKE_SOURCE_DIR}/recs/curves.bin ${CMAKE_SOURCE_DIR}/recs/player_control.bin)
set_tests_properties(player_control_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(transform_gate tests/transform_gate.cpp)
target_link_libraries(transform_gate PRIVATE goi_sim)
add_test(NAME transform_gate COMMAND transform_gate ${CMAKE_SOURCE_DIR}/recs/transforms.bin)
set_tests_properties(transform_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(frame_gate tests/frame_gate.cpp)
target_link_libraries(frame_gate PRIVATE goi_sim box2d)
add_test(NAME frame_gate COMMAND frame_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg3 ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(frame_gate PROPERTIES SKIP_RETURN_CODE 77)
# seg4 runs seg3's opening, then seed 33 mouse moves that make HammerReturn snap the cursor 3 times
add_test(NAME frame_gate_snap COMMAND frame_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg4 ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(frame_gate_snap PROPERTIES SKIP_RETURN_CODE 77)
# a learned climb: 2,588 policy frames, to s = 147 on the route
add_test(NAME frame_gate_climb COMMAND frame_gate ${CMAKE_SOURCE_DIR}/recs/frames/policy2 ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(frame_gate_climb PROPERTIES SKIP_RETURN_CODE 77)

add_executable(level_start_gate tests/level_start_gate.cpp)
target_link_libraries(level_start_gate PRIVATE goi_sim box2d)
add_test(NAME level_start_gate COMMAND level_start_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg3 ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(level_start_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(scene_gate tests/scene_gate.cpp)
target_link_libraries(scene_gate PRIVATE goi_sim box2d)
add_test(NAME scene_gate COMMAND scene_gate ${CMAKE_SOURCE_DIR}/recs/scene.bin ${CMAKE_SOURCE_DIR}/recs/curves.bin
                                 ${CMAKE_SOURCE_DIR}/recs/opening.bin ${CMAKE_SOURCE_DIR}/recs/frames/open)
set_tests_properties(scene_gate PROPERTIES SKIP_RETURN_CODE 77)

# reads the bodies' private accumulated force
add_executable(ending_gate tests/ending_gate.cpp)
target_compile_options(ending_gate PRIVATE -fno-access-control)
target_link_libraries(ending_gate PRIVATE goi_sim box2d)
add_test(NAME ending_gate COMMAND ending_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg3 ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(ending_gate PROPERTIES SKIP_RETURN_CODE 77)

find_package(Threads REQUIRED)
add_library(goi_env SHARED env/goi_env.cpp)
target_include_directories(goi_env PUBLIC env)
target_link_libraries(goi_env PRIVATE goi_sim box2d Threads::Threads)

add_executable(env_gate tests/env_gate.cpp)
target_link_libraries(env_gate PRIVATE goi_env goi_sim box2d)
add_test(NAME env_gate COMMAND env_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg3 ${CMAKE_SOURCE_DIR}/recs/curves.bin ${CMAKE_SOURCE_DIR}/recs/hub/hub.bin)
set_tests_properties(env_gate PROPERTIES SKIP_RETURN_CODE 77)

# on arm, clang turns half-precision arithmetic on for -mcpu=native only
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(NATIVE -mcpu=native)
else()
    set(NATIVE -march=native)
endif()

find_package(BLAS REQUIRED)
add_library(goi_learner INTERFACE)
target_include_directories(goi_learner INTERFACE learner)
target_compile_definitions(goi_learner INTERFACE ACCELERATE_NEW_LAPACK)
target_link_libraries(goi_learner INTERFACE BLAS::BLAS)
add_executable(ppo_gate tests/ppo_gate.cpp)
target_link_libraries(ppo_gate PRIVATE goi_learner)
target_compile_options(ppo_gate PRIVATE ${NATIVE}) # the zero-skipping product has a version for each width
add_test(NAME ppo_gate COMMAND ppo_gate)
# the learner splits the work itself, so BLAS threads on top would fight over the cores
set_tests_properties(ppo_gate PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")

# the GPU source built for the CPU, frame by frame beside stock Box2D; the pragmas and empty arrays suit CUDA
add_library(goi_compact INTERFACE)
target_include_directories(goi_compact INTERFACE backends/common)
target_compile_options(goi_compact INTERFACE -fno-access-control -Wno-unknown-pragmas -Wno-zero-length-array)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(goi_compact INTERFACE -Wno-class-memaccess -Wno-pedantic -Wno-extra)
endif()
target_link_libraries(goi_compact INTERFACE goi_sim box2d)

# patterns 0 to 2 play, 3 to 7 throw the player about, 8 to 13 start round the zero-gravity zone
add_executable(frame_world_gate tests/frame_world_gate.cpp)
target_link_libraries(frame_world_gate PRIVATE goi_compact)
foreach(pattern RANGE 13)
    add_test(NAME frame_world_gate_${pattern} COMMAND frame_world_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg3 ${CMAKE_SOURCE_DIR}/recs/curves.bin ${pattern})
    set_tests_properties(frame_world_gate_${pattern} PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT HAND=${CMAKE_SOURCE_DIR}/recs/hub/hub.bin)
endforeach()
add_test(NAME frame_world_gate_scene COMMAND frame_world_gate ${CMAKE_SOURCE_DIR}/recs/scene.bin ${CMAKE_SOURCE_DIR}/recs/curves.bin 0)
set_tests_properties(frame_world_gate_scene PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT HAND=${CMAKE_SOURCE_DIR}/recs/hub/hub.bin)

# 321 frames of the real game round a hand height that holds for one frame, 5,200 actions into a climb
add_executable(climb_gate tests/climb_gate.cpp)
target_link_libraries(climb_gate PRIVATE goi_compact)
add_test(NAME climb_gate COMMAND climb_gate recs/gate_caps/h0.bin recs/frames/long1 2177 5200
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(climb_gate PROPERTIES SKIP_RETURN_CODE 77)

# vector lanes as wide as the machine that builds; -ffp-contract=off keeps FMA out of the wider instruction sets too
add_library(goi_lanes INTERFACE)
target_include_directories(goi_lanes INTERFACE learner)
# the lanes never cross object files, so how a call passes vectors wider than the machine's does not matter
target_compile_options(goi_lanes INTERFACE ${NATIVE} -Wno-psabi)
target_link_libraries(goi_lanes INTERFACE goi_compact)
add_executable(lanes_gate tests/lanes_gate.cpp)
target_link_libraries(lanes_gate PRIVATE goi_lanes)
add_test(NAME lanes_gate COMMAND lanes_gate ${CMAKE_SOURCE_DIR}/recs/frames/seg3 ${CMAKE_SOURCE_DIR}/recs/curves.bin)
set_tests_properties(lanes_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(clip_check tools/clip_check.cpp)
target_link_libraries(clip_check PRIVATE goi_compact)

add_executable(hand_gate tests/hand_gate.cpp)
target_link_libraries(hand_gate PRIVATE goi_compact goi_learner)
add_test(NAME hand_gate COMMAND hand_gate)

add_executable(settings_gate tests/settings_gate.cpp)
target_link_libraries(settings_gate PRIVATE goi_compact goi_learner)
add_test(NAME settings_gate COMMAND settings_gate)

add_executable(stages_gate tests/stages_gate.cpp)
target_link_libraries(stages_gate PRIVATE goi_learner)
add_test(NAME stages_gate COMMAND stages_gate)

add_executable(table_gate tests/table_gate.cpp)
target_link_libraries(table_gate PRIVATE goi_learner)
add_test(NAME table_gate COMMAND table_gate)

add_executable(paths_gate tests/paths_gate.cpp)
target_link_libraries(paths_gate PRIVATE goi_learner)
add_test(NAME paths_gate COMMAND paths_gate ${CMAKE_SOURCE_DIR}/recs/paths.bin ${CMAKE_SOURCE_DIR}/recs/paths)
set_tests_properties(paths_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(reward_gate tests/reward_gate.cpp)
target_link_libraries(reward_gate PRIVATE goi_compact goi_learner)
add_test(NAME reward_gate COMMAND reward_gate ${CMAKE_SOURCE_DIR}/recs/paths.bin ${CMAKE_SOURCE_DIR}/recs/paths
    ${CMAKE_SOURCE_DIR}/run_logs/show/wins)
set_tests_properties(reward_gate PROPERTIES SKIP_RETURN_CODE 77)

add_executable(live tools/live.cpp)
target_link_libraries(live PRIVATE goi_compact goi_learner)
# every net fits: one with fewer inputs loads into this view
target_compile_definitions(live PRIVATE FAR_SIGHT)

add_executable(train_cpu learner/train.cpp)
target_include_directories(train_cpu PRIVATE backends/cpu)
target_link_libraries(train_cpu PRIVATE goi_lanes goi_learner Threads::Threads)

add_executable(score_cpu learner/score.cpp)
target_include_directories(score_cpu PRIVATE backends/cpu)
target_link_libraries(score_cpu PRIVATE goi_lanes goi_learner Threads::Threads)

foreach(tool follow search explore)
    add_executable(${tool}_cpu learner/${tool}.cpp)
    target_include_directories(${tool}_cpu PRIVATE backends/cpu)
    target_link_libraries(${tool}_cpu PRIVATE goi_lanes goi_learner Threads::Threads)
endforeach()

# a climb saved at any number of actions a second can be read a step at a time
add_executable(rewards learner/rewards.cpp)
target_include_directories(rewards PRIVATE backends/cpu)
target_compile_definitions(rewards PRIVATE HOLD_FRAMES=1)
target_link_libraries(rewards PRIVATE goi_lanes goi_learner Threads::Threads)

add_executable(starts_gate tests/starts_gate.cpp)
target_include_directories(starts_gate PRIVATE backends/cpu)
target_link_libraries(starts_gate PRIVATE goi_lanes goi_learner Threads::Threads)
add_test(NAME starts_gate COMMAND starts_gate recs/gate_caps/h0.bin recs/paths.bin recs/paths/01.moves
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(starts_gate PROPERTIES SKIP_RETURN_CODE 77)
