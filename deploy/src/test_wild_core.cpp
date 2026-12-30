#include "wild_core.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

using namespace wild;

template <typename T>
static void read_vec(std::ifstream& f, std::vector<T>& v, size_t n) {
  v.resize(n);
  f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
}

static double max_diff(const double* a, const double* b, size_t n) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

static double max_diff_f(const float* a, const float* b, size_t n) {
  double m = 0.0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, static_cast<double>(std::abs(a[i] - b[i])));
  return m;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: test_wild_core <onnx_path> <golden_bin>\n";
    return 1;
  }
  std::string onnx_path = argv[1];
  std::ifstream f(argv[2], std::ios::binary);
  if (!f) {
    std::cerr << "Failed to open golden file\n";
    return 1;
  }

  // 1) Read grid & pose & test inputs
  int32_t nrows = 0, ncols = 0, nsteps = 0;
  double res = 0, cx = 0, cy = 0, map_yaw = 0;
  f.read(reinterpret_cast<char*>(&nrows), 4);
  f.read(reinterpret_cast<char*>(&ncols), 4);
  f.read(reinterpret_cast<char*>(&nsteps), 4);
  f.read(reinterpret_cast<char*>(&res), 8);
  f.read(reinterpret_cast<char*>(&cx), 8);
  f.read(reinterpret_cast<char*>(&cy), 8);
  f.read(reinterpret_cast<char*>(&map_yaw), 8);

  ElevationGrid grid;
  grid.nrows = nrows; grid.ncols = ncols;
  grid.resolution = res; grid.center_x = cx; grid.center_y = cy; grid.map_yaw = map_yaw;
  read_vec(f, grid.data, static_cast<size_t>(nrows) * ncols);

  std::array<double, 12> nominal_policy = {0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5};
  std::array<int, 12> joint_map = {3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8};

  WildRecurrentOnnxPolicy policy(onnx_path, "auto");
  WildMikiPaperActionDecoder decoder(0.02, 1.6, 0.30, 0.16, -0.31, 0.25, 0.06, 0.08, true);
  WildObsBuilder obs_builder(nominal_policy, joint_map, policy.act_dim(), &decoder);
  std::mt19937_64 rng(42);

  double worst_fk = 0, worst_scan = 0, worst_fh = 0, worst_obs = 0, worst_act = 0, worst_qdes = 0;
  double worst_nan_ratio = 0;

  // Store last step inputs for benchmark
  RobotState bench_st;
  Eigen::Vector3d bench_p;
  std::array<double, 4> bench_q;
  std::array<double, 3> bench_cmd;

  for (int s = 0; s < nsteps; ++s) {
    std::vector<double> p_b, q_b, q_sdk, dq_sdk, quat, gyro, cmd;
    std::vector<double> ref_fk, ref_scan, ref_fh, ref_act, ref_qdes;
    std::vector<float> ref_obs;
    double ref_nan = 0.0;

    read_vec(f, p_b, 3); read_vec(f, q_b, 4);
    read_vec(f, q_sdk, 12); read_vec(f, dq_sdk, 12);
    read_vec(f, quat, 4); read_vec(f, gyro, 3); read_vec(f, cmd, 3);
    read_vec(f, ref_fk, 12);
    read_vec(f, ref_scan, kScanDim);
    read_vec(f, ref_fh, 4);
    f.read(reinterpret_cast<char*>(&ref_nan), 8);
    read_vec(f, ref_obs, kMikiObsDim);
    read_vec(f, ref_act, kMikiActDim);
    read_vec(f, ref_qdes, 12);

    RobotState st;
    for (int i = 0; i < 12; ++i) { st.q[i] = q_sdk[i]; st.dq[i] = dq_sdk[i]; }
    for (int i = 0; i < 4; ++i) st.quat[i] = quat[i];
    for (int i = 0; i < 3; ++i) st.gyro[i] = gyro[i];
    Eigen::Vector3d pw(p_b[0], p_b[1], p_b[2]);
    std::array<double, 4> qb = {q_b[0], q_b[1], q_b[2], q_b[3]};
    std::array<double, 3> c3 = {cmd[0], cmd[1], cmd[2]};
    bench_st = st; bench_p = pw; bench_q = qb; bench_cmd = c3;

    // FK
    auto feet = go2_foot_positions_b(st.q);
    double fk_flat[12];
    for (int i = 0; i < 4; ++i) {
      fk_flat[i*3] = feet[i].x(); fk_flat[i*3+1] = feet[i].y(); fk_flat[i*3+2] = feet[i].z();
    }
    worst_fk = std::max(worst_fk, max_diff(fk_flat, ref_fk.data(), 12));

    // Scan
    auto sc = sample_feet_from_grid(grid, pw, qb, st.q, rng, 0.25, true, 0.32, FillMode::NEAREST, FillMode::NEAREST);
    worst_scan = std::max(worst_scan, max_diff(sc.scans.data(), ref_scan.data(), kScanDim));
    worst_fh = std::max(worst_fh, max_diff(sc.foot_center_h.data(), ref_fh.data(), 4));
    worst_nan_ratio = std::max(worst_nan_ratio, std::abs(sc.nan_ratio - ref_nan));

    // Obs -> ONNX -> FTG decode
    auto obs = obs_builder.build(st, c3, sc.scans);
    worst_obs = std::max(worst_obs, max_diff_f(obs.data(), ref_obs.data(), kMikiObsDim));

    auto act = policy.act(obs);
    worst_act = std::max(worst_act, max_diff(act.data(), ref_act.data(), kMikiActDim));

    obs_builder.set_last_action(act);
    auto qdes = decoder.decode(act, c3);
    worst_qdes = std::max(worst_qdes, max_diff(qdes.data(), ref_qdes.data(), 12));
  }

  std::printf("[EQUIV %d steps] max_abs_err:\n", nsteps);
  std::printf("  FK         : %.2e\n", worst_fk);
  std::printf("  height_scan: %.2e (fh=%.2e, nan=%.2e)\n", worst_scan, worst_fh, worst_nan_ratio);
  std::printf("  obs (317)  : %.2e\n", worst_obs);
  std::printf("  ONNX act   : %.2e\n", worst_act);
  std::printf("  FTG+IK qdes: %.2e\n", worst_qdes);

  bool pass = (worst_fk < 1e-12 && worst_scan < 1e-12 && worst_fh < 1e-12 &&
               worst_obs < 1e-5 && worst_act < 1e-4 && worst_qdes < 1e-4);

  // 2) Test PoseTracker: stair climb + -50cm spike rejection + persistent resync
  PoseTracker pt(0.12, 0.15, 1.5, 0.50);
  std::array<double, 4> qid = {1, 0, 0, 0};
  int stair_rej = 0;
  for (int k = 0; k <= 12; ++k) {
    double ts = 10.0 + k * 0.1;
    auto o = pt.update(Eigen::Vector3d(k * 0.04, 0.0, -0.15 + k * 0.035), qid, ts, ts + 0.05);
    if (o.z_spike_rejected) stair_rej++;
  }
  // Now inject -50cm spike for 3 frames (0.3s) then return
  int spike_rej = 0;
  for (int k = 1; k <= 3; ++k) {
    double ts = 11.2 + k * 0.1;
    auto o = pt.update(Eigen::Vector3d(0.5, 0.0, -0.23), qid, ts, ts + 0.02);  // jump -0.50 from +0.27
    if (o.z_spike_rejected && std::abs(o.p_base.z() - 0.27) < 1e-6) spike_rej++;
  }
  auto o_ret = pt.update(Eigen::Vector3d(0.54, 0.0, 0.28), qid, 11.6, 11.62);
  // Now inject permanent +0.30m jump for 7 frames (0.6s >= 0.50s) -> must resync!
  bool resynced = false;
  double final_z = 0.0;
  for (int k = 1; k <= 7; ++k) {
    double ts = 11.6 + k * 0.1;
    auto o = pt.update(Eigen::Vector3d(0.54, 0.0, 0.58), qid, ts, ts + 0.02);
    if (o.z_resynced) resynced = true;
    final_z = o.p_base.z();
  }
  bool pt_pass = (stair_rej == 0 && spike_rej == 3 && !o_ret.z_spike_rejected &&
                  resynced && std::abs(final_z - 0.58) < 1e-6);
  std::printf("[POSE_TRACKER] stair_rej=%d (exp 0) | spike_rej=%d/3 | resync=%d final_z=%.2f -> %s\n",
              stair_rej, spike_rej, resynced ? 1 : 0, final_z, pt_pass ? "PASS" : "FAIL");

  // 3) Benchmark 500 full policy steps (scan + obs + ONNX + FTG+IK)
  const int N = 500;
  std::vector<double> dts_ms;
  dts_ms.reserve(N);
  for (int i = 0; i < N; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    auto sc = sample_feet_from_grid(grid, bench_p, bench_q, bench_st.q, rng, 0.25, true, 0.32, FillMode::NEAREST, FillMode::NEAREST);
    auto obs = obs_builder.build(bench_st, bench_cmd, sc.scans);
    auto act = policy.act(obs);
    obs_builder.set_last_action(act);
    auto qdes = decoder.decode(act, bench_cmd);
    (void)qdes;
    auto t1 = std::chrono::steady_clock::now();
    dts_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(dts_ms.begin(), dts_ms.end());
  double mean_ms = 0; for (double v : dts_ms) mean_ms += v; mean_ms /= N;
  std::printf("[BENCH %d full steps] mean=%.3f ms  p50=%.3f ms  p99=%.3f ms  max=%.3f ms\n",
              N, mean_ms, dts_ms[N/2], dts_ms[(N*99)/100], dts_ms.back());

  if (pass && pt_pass) {
    std::printf("ALL_TESTS_PASS\n");
    return 0;
  }
  std::printf("TEST_FAILED\n");
  return 2;
}
