struct CudaDirectGeometryLr {
  const CudaDirectJkPlan* owner{};
  DirectRysValueLaunch launch{};
  std::vector<void*> allocations;

  ~CudaDirectGeometryLr() {
    if (allocations.empty()) return;
    (void)cudaStreamSynchronize(launch.stream);
    for (auto* pointer : allocations) (void)runtime::resource_cuda_free(pointer);
  }

  template <class T>
  T* allocate(std::size_t count) {
    void* pointer{};
    direct_jk_check(runtime::resource_cuda_malloc(&pointer, direct_jk_product(count, sizeof(T))));
    try {
      allocations.push_back(pointer);
    } catch (...) {
      (void)runtime::resource_cuda_free(pointer);
      throw;
    }
    return static_cast<T*>(pointer);
  }

  template <class T>
  T* upload(std::span<const T> values) {
    auto* data = allocate<T>(values.size());
    DirectJkDownloadFence fence{launch.stream};
    direct_jk_check(cudaMemcpyAsync(data, values.data(), values.size_bytes(),
                                    cudaMemcpyHostToDevice, launch.stream));
    fence.complete();
    return data;
  }

  template <class T>
  std::vector<T> download(const T* data, std::size_t count) const {
    std::vector<T> values(count);
    DirectJkDownloadFence fence{launch.stream};
    direct_jk_check(cudaMemcpyAsync(values.data(), data, count * sizeof(T),
                                    cudaMemcpyDeviceToHost, launch.stream));
    fence.complete();
    return values;
  }
};

generativeqc_status prepare_cuda_direct_geometry_lr(
    CudaDirectJkPlan* plan, std::size_t maximum_bytes, CudaDirectGeometryLr** output,
    std::size_t& bytes, std::string& detail) {
  bytes = 0;
  return direct_jk_guard(plan, detail, [&] {
    direct_jk_require(output != nullptr && *output == nullptr, "invalid geometry LR lease output");
    if (!direct_rys_values_enabled_env() || !plan || !plan->canonical_cartesian ||
        !plan->canonical_pairs || plan->diagnostic.batch_size != 1 || !plan->generated_exchange ||
        !plan->generated_exchange->shared || plan->canonical_work_count || plan->resident_values ||
        plan->host_cache)
      return;
    const auto& shared = *plan->generated_exchange->shared;
    const auto& batch = shared.batch;
    const auto n = static_cast<std::size_t>(plan->canonical_batch.nbf);
    if (!shared.value_capability || !shared.topology || batch.direct_maximum_shell_angular > 2U ||
        n == 0 || n > 160 || n != static_cast<std::size_t>(batch.direct_nbf))
      return;
    const auto pairs = static_cast<std::size_t>(batch.total_shell_pairs);
    const auto shells = static_cast<std::size_t>(batch.total_shells);
    const auto required = n * n * sizeof(double) + pairs * (sizeof(double) + sizeof(std::uint32_t)) +
                          sizeof(GeneratedShellPairStream) + sizeof(std::uint32_t);
    if (required > maximum_bytes) return;
    try {
      auto candidate = std::make_unique<CudaDirectGeometryLr>();
      candidate->owner = plan;
      auto& launch = candidate->launch;
      launch.stream = plan->stream;
      launch.batch = batch;
      launch.worker_blocks = shared.worker_blocks;
      launch.screening_tolerance = plan->screening_tolerance;
      launch.active = plan->canonical_active;
      launch.range_op = DirectCoulombRange::Long;
      launch.present_class_mask = shared.class_mask;
      launch.geometry_only = true;
      const auto original = candidate->download(plan->canonical_bounds, n * n);
      std::vector<double> bounds(n * n);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j)
          bounds[i * n + j] = bounds[j * n + i] = original[i * n + j];
      auto topology = candidate->download(shared.topology, 1).front();
      const auto starts = candidate->download(batch.shell_direct_ao_offsets, shells);
      const auto angular = candidate->download(batch.shell_angular, shells);
      const auto first = candidate->download(batch.shell_pair_first, pairs);
      const auto second = candidate->download(batch.shell_pair_second, pairs);
      constexpr auto pair_classes = detail::kDirectShellPairClassCount;
      const auto segments = candidate->download(topology.pair_class_offsets, 2 * pair_classes);
      auto order = candidate->download(topology.pair_order, pairs);
      std::vector<double> maxima(pairs);
      const auto width = [&](std::size_t shell) {
        return (angular[shell] + 1U) * (angular[shell] + 2U) / 2U;
      };
      for (std::size_t pair = 0; pair < pairs; ++pair) {
        const auto a = static_cast<std::size_t>(first[pair]), b = static_cast<std::size_t>(second[pair]);
        direct_jk_require(a < shells && b < shells, "invalid geometry LR shell pair");
        const auto begin_a = static_cast<std::size_t>(starts[a]), begin_b = static_cast<std::size_t>(starts[b]);
        const auto end_a = begin_a + width(a), end_b = begin_b + width(b);
        direct_jk_require(begin_a < end_a && end_a <= n && begin_b < end_b && end_b <= n,
                          "invalid geometry LR Cartesian shell extent");
        for (auto i = begin_a; i < end_a; ++i)
          for (auto j = begin_b; j < end_b; ++j)
            maxima[pair] = std::max(maxima[pair], bounds[i * n + j]);
      }
      direct_jk_require(std::ranges::all_of(order, [&](auto pair) { return pair < pairs; }),
                        "invalid geometry LR shell pair order");
      for (std::size_t cls = 0; cls < pair_classes; ++cls) {
        const auto first_pair = segments[2 * cls], last_pair = segments[2 * cls + 1];
        direct_jk_require(first_pair <= last_pair && last_pair <= pairs,
                          "invalid geometry LR shell class extent");
        std::stable_sort(order.begin() + first_pair, order.begin() + last_pair,
                         [&](auto a, auto b) { return maxima[a] > maxima[b]; });
      }
      // Both the shell tail and AO predicate are geometry-only. The shell
      // maxima are upper bounds over the same mirrored AO values.
      topology.pair_order = candidate->upload<std::uint32_t>(order);
      topology.shell_pair_bounds = candidate->upload<double>(maxima);
      topology.shell_pair_density_bounds = nullptr;
      topology.system_density_bounds = nullptr;
      topology.system_pair_density_bounds = nullptr;
      launch.class_heads = candidate->allocate<std::uint32_t>(1);
      launch.topology = candidate->upload<GeneratedShellPairStream>({&topology, 1});
      launch.schwarz_bounds = candidate->upload<double>(bounds);
      bytes = required;
      *output = candidate.release();
    } catch (const DirectJkFailure& error) {
      if (error.status != GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw;
      const auto pending = cudaGetLastError();
      if (pending != cudaErrorMemoryAllocation) direct_jk_check(pending);
    } catch (const std::bad_alloc&) {
      // An optional host or device metadata owner must not displace the
      // ordinary exact recurrence.
    }
  });
}

void destroy_cuda_direct_geometry_lr(CudaDirectGeometryLr* source) noexcept { delete source; }

generativeqc_status enqueue_cuda_direct_geometry_lr(
    const CudaDirectGeometryLr& source, CudaDirectJkPlan* plan, FockBuildSpec spec,
    const double* density, std::size_t elements, double* exchange, int* numerical_error,
    std::string& detail) {
  if (source.owner != plan || spec.spin != FockSpin::Restricted || spec.coulomb.present ||
      !spec.exchange.present || spec.exchange.op != FockOperator::LongRange ||
      spec.exchange.approximation != FockApproximation::Exact || !(spec.exchange.omega > 0.0) ||
      !std::isfinite(spec.exchange.omega)) {
    detail = "geometry LR topology is incompatible with the active owner or radial operator";
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  }
  return enqueue_cuda_direct_jk_device_impl(
      plan, spec, density, nullptr, elements, nullptr, exchange, nullptr, numerical_error,
      false, nullptr, -1.0, nullptr, detail, nullptr, 0, false, false, false, false, -1.0, nullptr,
      &source.launch);
}
