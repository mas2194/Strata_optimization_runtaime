cmake_minimum_required(VERSION 3.20)
project(strata_opt_runtime VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(STRATA_OPT_BUILD_TESTS "Build unit and integration tests" ON)
option(STRATA_OPT_BUILD_TOOLS "Build benchmark and trace replay tools" ON)

add_library(strata_opt_runtime STATIC
    src/core/hardware_cost_model.cpp
    src/core/elastic_placement.cpp
    src/core/telemetry_tracer.cpp
    src/core/expert_cache_manager.cpp
    src/core/prefetch_controller.cpp
    src/core/speculative_controller.cpp
    src/core/strata_bridge.cpp
    src/core/strata_engine_hooks.cpp
    src/core/runtime_backend.cpp
    src/core/async_transfer_dag.cpp
    src/core/layer_cache_allocator.cpp
    src/core/unified_memory_arbiter.cpp
    src/core/ssd_prefetch_gate.cpp
    src/core/numerical_parity_guard.cpp
    src/policies/policy_factory.cpp
    src/policies/strata_original_policy.cpp
    src/policies/greedy_policy.cpp
    src/policies/milp_policy.cpp
    src/policies/mpc_policy.cpp
    src/policies/hybrid_policy.cpp
    src/policies/oracle_policy.cpp
)

target_include_directories(strata_opt_runtime
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_options(strata_opt_runtime PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)

if(STRATA_OPT_BUILD_TOOLS)
    add_executable(strata_opt_bench tools/opt_bench.cpp)
    target_link_libraries(strata_opt_bench PRIVATE strata_opt_runtime)

    add_executable(strata_oracle_replay tools/oracle_replay.cpp)
    target_link_libraries(strata_oracle_replay PRIVATE strata_opt_runtime)
endif()

if(STRATA_OPT_BUILD_TESTS)
    enable_testing()

    add_executable(test_elastic_placement tests/test_elastic_placement.cpp)
    target_link_libraries(test_elastic_placement PRIVATE strata_opt_runtime)
    add_test(NAME test_elastic_placement COMMAND test_elastic_placement)

    add_executable(test_core tests/test_core.cpp)
    target_link_libraries(test_core PRIVATE strata_opt_runtime)
    add_test(NAME test_core COMMAND test_core)

    add_executable(test_policies tests/test_policies.cpp)
    target_link_libraries(test_policies PRIVATE strata_opt_runtime)
    add_test(NAME test_policies COMMAND test_policies)

    add_executable(test_integration tests/test_integration.cpp)
    target_link_libraries(test_integration PRIVATE strata_opt_runtime)
    add_test(NAME test_integration COMMAND test_integration)

    add_executable(test_phase78_backend tests/test_phase78_backend.cpp)
    target_link_libraries(test_phase78_backend PRIVATE strata_opt_runtime)
    add_test(NAME test_phase78_backend COMMAND test_phase78_backend)

    add_executable(test_co_optimization tests/test_co_optimization.cpp)
    target_link_libraries(test_co_optimization PRIVATE strata_opt_runtime)
    add_test(NAME test_co_optimization COMMAND test_co_optimization)
endif()
