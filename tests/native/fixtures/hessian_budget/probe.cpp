#include "dft/cuda_ks_projection_capacity.hpp"

int main() {
  using namespace generativeqc;
  {
    namespace capacity = dft::projection_capacity;
    assert(!capacity::direct_projection_amortized(7, 4096, 6, 6, true));
    assert(!capacity::direct_projection_amortized(8, 4096, 7, 6, true));
    assert(capacity::direct_projection_amortized(8, 4096, 7, 12, true));
    assert(capacity::direct_projection_amortized(90, 40000, 1449, 45, false));
    constexpr std::size_t order = 260, atoms = 26, occupied = 13, points = 19968, tile = 128;
    constexpr std::size_t rotations = occupied * (order - occupied), coordinates = 3 * atoms;
    constexpr auto grid_terms = points * (4 * order * order + 5 * rotations * rotations);
    constexpr auto metric_terms =
        coordinates * order * order +
        points * (28 * order * order + 4 * order * occupied + 5 * rotations * coordinates);
    constexpr auto metric_bytes = sizeof(double) * (rotations * coordinates + 3 * order * order +
                                                    32 * order * tile + 5 * coordinates * tile) +
                                  sizeof(int) * (atoms + 2);
    assert(capacity::fitted_grid(order, occupied, points, 5, grid_terms));
    assert(!capacity::fitted_grid(order, occupied, points, 5, grid_terms - 1));
    constexpr std::size_t auxiliary = 640;
    constexpr auto coulomb_terms =
        auxiliary * (order * order + order * order * occupied + order * rotations +
                     auxiliary * rotations + rotations * rotations);
    assert(capacity::fitted_coulomb(order, occupied, auxiliary, coulomb_terms));
    assert(!capacity::fitted_coulomb(order, occupied, auxiliary, coulomb_terms - 1));
    capacity::Metric plan;
    assert(!capacity::metric(order, atoms, occupied, points, tile, metric_terms, metric_bytes - 1,
                             plan));
    assert(!capacity::metric(order, atoms, occupied, points, tile, metric_terms - 1, metric_bytes,
                             plan));
    assert(!capacity::metric(capacity::blas_limit / 3 + 1, atoms, occupied, points, tile,
                             metric_terms, metric_bytes, plan));
    assert(plan.bytes == 0);
    assert(
        capacity::metric(order, atoms, occupied, points, tile, metric_terms, metric_bytes, plan));
    assert(plan.coordinates == coordinates && plan.rotations == rotations &&
           plan.bytes == metric_bytes);
  }
  methods::PreparedBatch batch;
  dft::CudaKsFinalStateToken token;
  using Mode = dft::CudaKsWb97mvHessianMode;
  {
    dft::CudaKsWb97mvHessian owner;
    std::string detail;
    assert(owner.prepare(batch, 0, token, Mode::action_only, {}, detail) ==
           GENERATIVEQC_STATUS_NOT_IMPLEMENTED);
    assert(stub::allocation_attempts == 0);
  }
  token.strict_physical_fock = true;
  {
    stub::direct_projection = true;
    stub::points = 4096;
    dft::CudaKsWb97mvHessianOptions options;
    options.max_frozen_exact_bytes = 0;
    options.max_frozen_core_bytes = 0;
    options.grid.replay_nuclear_maps = false;
    options.one_electron.parallel_streams = 0;
    std::string detail;
    for (const bool force : {false, true}) {
      dft::CudaKsWb97mvHessian owner;
      const auto mode = force ? Mode::dense_only_force_projection_for_testing : Mode::dense_only;
      assert(owner.prepare(batch, 0, token, mode, options, detail) == GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      assert(work.cpks_operator_bytes > 0);
      assert((work.induced.transition_workspace_bytes > 0) == force);
    }
    options.max_resident_cpks_bytes = 0;
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only_force_projection_for_testing, options,
                           detail) == GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      assert(!work.cpks_operator_bytes && !work.induced.transition_workspace_bytes);
    }
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    stub::points = 8;
    stub::direct_projection = false;
  }
  {
    // A screened Cartesian provider can serve a dense matrix, but must not be
    // published in an owner that promises arbitrary-direction actions.
    std::string detail;
    stub::canonical_source_limit = true;
    for (const auto mode : {Mode::action_only, Mode::dense_and_action}) {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, mode, {}, detail) ==
             GENERATIVEQC_STATUS_INVALID_ARGUMENT);
      assert(stub::screened_exact_preparations == 0 && stub::live_bytes == 0);
    }
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, {}, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      assert(stub::screened_exact_preparations == 1);
      assert(owner.work().frozen_exact_bytes && owner.work().device_bytes == stub::live_bytes);
    }
    assert(stub::live_bytes == 0);
    stub::canonical_source_limit = false;
  }
  {
    // A generous caller lease isn't a promise of physical free memory.
    dft::CudaKsWb97mvHessianOptions options;
    options.max_resident_cpks_bytes = 0;
    options.max_frozen_core_bytes = 0;
    options.grid.replay_nuclear_maps = false;
    options.one_electron.parallel_streams = 0;
    std::string detail;
    std::size_t mandatory_bytes{};
    {
      auto baseline = options;
      baseline.max_frozen_exact_bytes = 0;
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, baseline, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      mandatory_bytes = owner.work().device_bytes;
    }
    stub::allow_mixed_exact = true;
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      assert(work.frozen_exact_bytes && work.exact.frozen_multi_right_bytes);
      assert(work.device_bytes ==
             mandatory_bytes + work.frozen_exact_bytes + work.exact.frozen_multi_right_bytes);
      assert(work.device_bytes == stub::live_bytes);
    }
    assert(stub::live_bytes == 0);
    stub::physical_device_bytes = mandatory_bytes;
    {
      // The small table fits before the arena, but the incumbent layout is
      // the only complete owner that fits in the physical memory limit.
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      assert(!work.frozen_exact_bytes && !work.exact.frozen_multi_right_bytes);
      assert(work.device_bytes == mandatory_bytes && work.device_bytes == stub::live_bytes);
    }
    assert(stub::live_bytes == 0);
    stub::physical_device_bytes = mandatory_bytes - 1;
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_OUT_OF_MEMORY);
      assert(stub::live_bytes == 0);
    }
    stub::physical_device_bytes = static_cast<std::size_t>(-1);
    stub::allow_mixed_exact = false;
  }
  {
    dft::CudaKsWb97mvHessianOptions options;
    const auto frozen_exact_cap = options.max_frozen_exact_bytes;
    options.max_resident_cpks_bytes = 0;
    options.max_frozen_exact_bytes = 0;
    options.max_frozen_core_bytes = 0;
    std::string detail;
    const auto prepare_and_measure = [&] {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      assert(work.device_bytes == stub::live_bytes);
      return work;
    };
    stub::largest_tracked_request = 0;
    const auto replay = prepare_and_measure();
    const auto replay_arena = stub::largest_tracked_request;
    assert(replay_arena > 0 && stub::allocations.empty());
    stub::moving_jacobian = true;
    const auto retained = prepare_and_measure();
    const auto larger_arena = stub::largest_tracked_request;
    assert(larger_arena > replay_arena && stub::allocations.empty());
    assert(retained.grid.workspace_bytes ==
           replay.grid.workspace_bytes + stub::moving_jacobian_bytes);
    assert(retained.device_bytes == replay.device_bytes + stub::moving_jacobian_bytes);

    stub::largest_tracked_request = 0;
    stub::physical_device_bytes = replay.device_bytes;
    const auto fallback = prepare_and_measure();
    assert(stub::largest_tracked_request == larger_arena);
    assert(fallback.grid.workspace_bytes == replay.grid.workspace_bytes);
    assert(fallback.device_bytes == replay.device_bytes);
    assert(stub::live_bytes == 0 && stub::allocations.empty());

    // When only the larger arena is refused, keep the mixed table and source.
    options.max_frozen_exact_bytes = frozen_exact_cap;
    stub::allow_mixed_exact = true;
    stub::moving_jacobian = false;
    stub::physical_device_bytes = static_cast<std::size_t>(-1);
    const auto mixed_replay = prepare_and_measure();
    assert(mixed_replay.frozen_exact_bytes && mixed_replay.exact.frozen_multi_right_bytes);
    stub::moving_jacobian = true;
    const auto mixed_retained = prepare_and_measure();
    assert(mixed_retained.device_bytes == mixed_replay.device_bytes + stub::moving_jacobian_bytes);
    stub::physical_device_bytes = mixed_replay.device_bytes;
    const auto mixed_fallback = prepare_and_measure();
    assert(mixed_fallback.device_bytes == mixed_replay.device_bytes);
    assert(mixed_fallback.frozen_exact_bytes == mixed_replay.frozen_exact_bytes);
    assert(mixed_fallback.exact.frozen_multi_right_bytes ==
           mixed_replay.exact.frozen_multi_right_bytes);
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    stub::allow_mixed_exact = stub::moving_jacobian = false;
    stub::physical_device_bytes = static_cast<std::size_t>(-1);
  }
  {
    stub::df = true;
    dft::CudaKsWb97mvHessianOptions options;
    options.max_resident_cpks_bytes = 1;
    options.max_frozen_exact_bytes = 0;
    options.max_frozen_core_bytes = 0;
    options.grid.replay_nuclear_maps = false;
    options.one_electron.parallel_streams = 0;
    std::string detail;
    std::size_t streamed_bytes{}, matrix_bytes{};
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      assert(work.cpks_operator_bytes == 0 && work.device_bytes == stub::live_bytes);
      streamed_bytes = work.device_bytes;
    }
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    // Complete projection can retain the matrix even when ordinary replay cannot.
    stub::fitted_projection = true;
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      const auto work = owner.work();
      matrix_bytes = work.cpks_operator_bytes;
      assert(matrix_bytes > options.max_resident_cpks_bytes);
      assert(work.device_bytes == streamed_bytes + matrix_bytes + stub::transition_workspace_bytes);
      assert(work.device_bytes == stub::live_bytes);
    }
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    // The aggregate limit fits the matrix but leaves no transition-scratch lease.
    options.max_device_bytes = streamed_bytes + matrix_bytes;
    stub::live_bytes_at_transition_refusal.reset();
    stub::peak_bytes = 0;
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      assert(stub::live_bytes_at_transition_refusal == options.max_device_bytes);
      assert(stub::peak_bytes <= options.max_device_bytes);
      const auto work = owner.work();
      assert(work.cpks_operator_bytes == 0);
      assert(work.device_bytes == streamed_bytes && work.device_bytes == stub::live_bytes);
    }
    // The CUDA double rejects freeing a pointer that has already been returned.
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    stub::df = stub::fitted_projection = false;
  }
  // Both raw providers may fit a tape individually while starving a later
  // mandatory provider. Drive the actual Hessian owner at its streamed bound.
  stub::df = stub::range_df = true;
  {
    dft::CudaKsWb97mvHessianOptions options;
    options.max_resident_cpks_bytes = 0;
    options.grid.replay_nuclear_maps = false;
    options.one_electron.parallel_streams = 0;
    std::string detail;
    std::size_t streamed_bytes{}, mandatory_allocations{};
    {
      dft::CudaKsWb97mvHessian owner;
      stub::allocation_attempts = 0;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      streamed_bytes = owner.work().device_bytes;
      mandatory_allocations = stub::allocation_attempts;
    }
    stub::retain_df_tape = true;
    for (const auto tapes : {0U, 1U, 2U}) {
      options.max_device_bytes = streamed_bytes + tapes * stub::df_tape_bytes;
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      assert(owner.work().device_bytes == options.max_device_bytes);
      assert(owner.work().device_bytes == stub::live_bytes);
    }
    assert(stub::live_bytes == 0);
    // Simulate physical allocation failure after the budget check. The
    // mandatory state stays usable and the second tape can still be admitted.
    stub::allocation_attempts = 0;
    stub::fail_allocation = mandatory_allocations + 1;
    {
      dft::CudaKsWb97mvHessian owner;
      assert(owner.prepare(batch, 0, token, Mode::dense_only, options, detail) ==
             GENERATIVEQC_STATUS_SUCCESS);
      assert(owner.work().device_bytes == streamed_bytes + stub::df_tape_bytes);
      assert(owner.work().device_bytes == stub::live_bytes);
    }
    assert(stub::live_bytes == 0);
    stub::fail_allocation = 0;
    stub::retain_df_tape = false;
    stub::df = stub::range_df = false;
  }
  {
    // Quote batch scratch for an eligible E4 shape, leaving allocation,
    // charging and physical-memory fallback to the real Hessian owner.
    stub::nao = 65;
    dft::CudaKsWb97mvHessianOptions options;
    options.max_resident_cpks_bytes = dft::cuda_hessian_wide_resident_cpks_bytes;
    options.max_frozen_exact_bytes = 0;
    options.max_frozen_core_bytes = 0;
    options.one_electron.parallel_streams = 0;
    options.grid.functional_code = dft::semilocal_family_code(dft::SemilocalFamily::B3lyp);
    std::string detail;
    const auto prepare_and_measure = [&] {
      dft::CudaKsWb97mvHessian owner;
      const auto status = owner.prepare(batch, 0, token, Mode::dense_only, options, detail);
      if (status != GENERATIVEQC_STATUS_SUCCESS)
        std::cerr << "mixed-grid batch preparation failed: " << detail << '\n';
      assert(status == GENERATIVEQC_STATUS_SUCCESS);
      const auto bytes = owner.work().device_bytes;
      assert(bytes == stub::live_bytes);
      return bytes;
    };
    stub::allocation_attempts = 0;
    const auto baseline = prepare_and_measure();
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    const auto baseline_attempts = stub::allocation_attempts;
    stub::mixed_grid_batch_lane_bytes = 1024;
    assert(prepare_and_measure() > baseline);
    assert(stub::live_bytes == 0 && stub::allocations.empty());

    // Leave the configured budget high enough to attempt batching when
    // physical memory fits only the baseline.
    stub::allocation_attempts = 0;
    stub::physical_device_bytes = baseline;
    assert(prepare_and_measure() == baseline);
    assert(stub::allocation_attempts > baseline_attempts);
    assert(stub::live_bytes == 0 && stub::allocations.empty());
    stub::physical_device_bytes = static_cast<std::size_t>(-1);
    stub::mixed_grid_batch_lane_bytes = 0;
    stub::nao = 2;
  }
  std::size_t controls{};
  for (const auto points : {8U, 32U, 256U})
    for (const auto spins : {1U, 2U})
      for (const auto fitted_sources : {0, 1, 2}) {
        const bool df = fitted_sources != 0;
        stub::points = points;
        stub::spins = spins;
        stub::df = df;
        stub::range_df = fitted_sources == 2;
        dft::primary.data.ecp_terms.resize(df ? 1 : 0);
        dft::CudaKsWb97mvHessianOptions serial;
        serial.max_frozen_exact_bytes = 0;
        serial.max_frozen_core_bytes = 0;
        serial.max_resident_cpks_bytes = 0;
        serial.one_electron.parallel_streams = 0;
        serial.grid.replay_nuclear_maps = false;
        std::size_t baseline{}, mandatory_allocations{};
        std::string detail;
        {
          dft::CudaKsWb97mvHessian owner;
          stub::allocation_attempts = 0;
          assert(owner.prepare(batch, 0, token, Mode::dense_and_action, serial, detail) ==
                 GENERATIVEQC_STATUS_SUCCESS);
          mandatory_allocations = stub::allocation_attempts;
          baseline = owner.work().device_bytes;
          assert(baseline == stub::live_bytes);
        }
        assert(stub::live_bytes == 0);
        {
          // Fit a standalone action at a budget that rejects even a dense
          // owner with its optional caches disabled. Leave those caches
          // enabled for the action to exercise mode selection, not cap=0.
          dft::CudaKsWb97mvHessian owner;
          auto action = serial;
          action.max_resident_cpks_bytes = 128ULL << 10;
          action.max_frozen_exact_bytes = 8ULL << 20;
          action.max_frozen_core_bytes = 8ULL << 20;
          action.max_device_bytes = baseline - 1;
          stub::peak_bytes = 0;
          assert(owner.prepare(batch, 0, token, Mode::action_only, action, detail) ==
                 GENERATIVEQC_STATUS_SUCCESS);
          const auto work = owner.work();
          assert(work.device_bytes == stub::live_bytes &&
                 stub::peak_bytes <= action.max_device_bytes);
          assert(!work.cpks_operator_bytes && !work.frozen_exact_bytes && !work.frozen_core_bytes);
        }
        assert(stub::live_bytes == 0 && stub::allocations.empty());
        auto options = serial;
        options.one_electron.parallel_streams = 32;
        options.grid.replay_nuclear_maps = true;
        const auto extra = stub::grid_parallel() - stub::grid_scalar();
        // Every single-byte boundary around either optional layout, including
        // the grid payload/256-byte enclosing-alignment gap, must keep scalar success.
        std::vector<std::size_t> deltas{0, 1, 255, 256, extra / 2, extra + 1024};
        for (std::size_t n = 0; n != 512; ++n) deltas.push_back(extra - 256 + n);
        for (const auto delta : deltas) {
          options.max_device_bytes = baseline + delta;
          stub::peak_bytes = 0;
          {
            dft::CudaKsWb97mvHessian owner;
            const auto status =
                owner.prepare(batch, 0, token, Mode::dense_and_action, options, detail);
            if (status != GENERATIVEQC_STATUS_SUCCESS) {
              std::cerr << "lost scalar request: points=" << points << " spins=" << spins
                        << " df=" << df << " surplus=" << delta << " " << detail << '\n';
              return 1;
            }
            const auto work = owner.work();
            assert(work.device_bytes == stub::live_bytes);
            assert(work.device_bytes <= options.max_device_bytes);
            assert(stub::peak_bytes <= options.max_device_bytes);
            if (!delta) {
              assert(work.grid.workspace_bytes == stub::grid_scalar());
              assert(work.one_electron.device_bytes == stub::core_scalar);
            }
            if (delta == extra + 1024) {
              assert(work.grid.workspace_bytes == stub::grid_parallel());
              assert(work.one_electron.device_bytes == stub::core_parallel);
            }
          }
          assert(stub::live_bytes == 0 && stub::allocations.empty());
          ++controls;
        }
        options.max_device_bytes = baseline - 1;
        {
          dft::CudaKsWb97mvHessian owner;
          assert(owner.prepare(batch, 0, token, Mode::dense_and_action, options, detail) !=
                 GENERATIVEQC_STATUS_SUCCESS);
        }
        assert(stub::live_bytes == 0);
        options.max_device_bytes = baseline + extra + 1024;
        using stub::Provider;
        auto providers = std::vector{Provider::core, Provider::induced};
        if (df)
          providers.insert(providers.end(), {Provider::raw_df, Provider::fitted, Provider::ecp});
        else
          providers.push_back(Provider::exact);
        if (stub::range_df)
          providers.insert(providers.end(), {Provider::raw_df_range, Provider::fitted_range});
        for (const auto failure : providers) {
          stub::reject_provider = failure;
          dft::CudaKsWb97mvHessian owner;
          assert(owner.prepare(batch, 0, token, Mode::dense_and_action, options, detail) !=
                 GENERATIVEQC_STATUS_SUCCESS);
        }
        stub::reject_provider = Provider::none;
        assert(stub::live_bytes == 0);
        for (std::size_t failure = 1; failure <= mandatory_allocations; ++failure) {
          stub::allocation_attempts = 0;
          stub::fail_allocation = failure;
          {
            dft::CudaKsWb97mvHessian owner;
            assert(owner.prepare(batch, 0, token, Mode::dense_and_action, serial, detail) !=
                   GENERATIVEQC_STATUS_SUCCESS);
          }
          assert(stub::live_bytes == 0);
        }
        stub::fail_allocation = 0;
        for (const auto invalid : {0, 1, 2}) {
          auto rejected = options;
          if (invalid == 0) rejected.one_electron.max_jobs = 1;
          if (invalid == 1) rejected.grid.max_nuclear_affine_terms = 1;
          if (invalid == 2) rejected.max_assembly_terms = 1;
          dft::CudaKsWb97mvHessian owner;
          assert(owner.prepare(batch, 0, token, Mode::dense_and_action, rejected, detail) !=
                 GENERATIVEQC_STATUS_SUCCESS);
        }
        assert(stub::live_bytes == 0);
      }
  std::cout << "PASS mandatory-first Hessian admission controls=" << controls << '\n';
}
