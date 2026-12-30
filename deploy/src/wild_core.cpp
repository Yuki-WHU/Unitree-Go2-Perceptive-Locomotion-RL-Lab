#include "wild_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace wild {

namespace {

constexpr double kTwoPi = 2.0 * M_PI;

inline double wrap_2pi(double x) {
  double r = std::fmod(x, kTwoPi);
  return (r < 0.0) ? (r + kTwoPi) : r;
}

inline double wrap_pi(double a) {
  double r = std::fmod(a + M_PI, kTwoPi);
  if (r < 0.0) r += kTwoPi;
  return r - M_PI;
}

inline double clamp_val(double v, double lo, double hi) {
  return std::min(hi, std::max(lo, v));
}

const std::array<Eigen::Vector3d, 4> kHipOffsetsB = {{
    Eigen::Vector3d( 0.1934,  0.0465, 0.0),  // FL
    Eigen::Vector3d( 0.1934, -0.0465, 0.0),  // FR
    Eigen::Vector3d(-0.1934,  0.0465, 0.0),  // RL
    Eigen::Vector3d(-0.1934, -0.0465, 0.0),  // RR
}};

void fill_ring_invalid(
    std::array<double, kRingPoints>& rel_h,
    const std::array<bool, kRingPoints>& invalid_mask,
    FillMode mode,
    std::mt19937_64& rng,
    double fallback_std) {
  bool any_inv = false;
  for (bool m : invalid_mask) {
    if (m) { any_inv = true; break; }
  }
  if (!any_inv) return;

  if (mode == FillMode::ZERO) {
    for (int i = 0; i < kRingPoints; ++i) {
      if (invalid_mask[i]) rel_h[i] = 0.0;
    }
    return;
  }

  std::normal_distribution<double> dist(0.0, fallback_std);
  if (mode == FillMode::NOISE) {
    for (int i = 0; i < kRingPoints; ++i) {
      if (invalid_mask[i]) rel_h[i] = dist(rng);
    }
    return;
  }

  // FillMode::NEAREST
  std::array<bool, kRingPoints> valid{};
  bool any_valid = false;
  for (int i = 0; i < kRingPoints; ++i) {
    valid[i] = (!invalid_mask[i]) && std::isfinite(rel_h[i]);
    if (valid[i]) any_valid = true;
  }
  if (!any_valid) {
    for (int i = 0; i < kRingPoints; ++i) {
      if (invalid_mask[i]) rel_h[i] = dist(rng);
    }
    return;
  }
  const auto& nn = ring_nn_order();
  for (int i = 0; i < kRingPoints; ++i) {
    if (!invalid_mask[i]) continue;
    for (int nb : nn[i]) {
      if (valid[nb]) {
        rel_h[i] = rel_h[nb];
        break;
      }
    }
  }
}

}  // namespace

Eigen::Matrix3d quat_to_rot(const std::array<double, 4>& q) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n == 0.0) return Eigen::Matrix3d::Identity();
  w /= n; x /= n; y /= n; z /= n;
  Eigen::Matrix3d R;
  R << 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
       2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
       2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y);
  return R;
}

void roll_pitch(const std::array<double, 4>& q, double& roll, double& pitch) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n == 0.0) { roll = 0.0; pitch = 0.0; return; }
  w /= n; x /= n; y /= n; z /= n;
  roll = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
  pitch = std::asin(clamp_val(2.0 * (w * y - z * x), -1.0, 1.0));
}

double quat_yaw_wxyz(const std::array<double, 4>& q) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

std::array<double, 4> rotate_quat_world_z_wxyz(const std::array<double, 4>& q, double dyaw) {
  double c = std::cos(0.5 * dyaw);
  double s = std::sin(0.5 * dyaw);
  double w = q[0], x = q[1], y = q[2], z = q[3];
  double nw = c * w - s * z;
  double nx = c * x - s * y;
  double ny = c * y + s * x;
  double nz = c * z + s * w;
  double n = std::sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
  if (n == 0.0) n = 1.0;
  return {nw / n, nx / n, ny / n, nz / n};
}

std::array<Eigen::Vector3d, 4> go2_foot_positions_b(const std::array<double, 12>& q_sdk) {
  std::array<Eigen::Vector3d, 4> feet;
  for (int li = 0; li < 4; ++li) {
    int si = kLegToSdkStart[li];
    double q1 = q_sdk[si], q2 = q_sdk[si + 1], q3 = q_sdk[si + 2];
    double x = -kL1 * std::sin(q2) - kL2 * std::sin(q2 + q3);
    double y0 = kHipY * kHipSide[li];
    double z0 = -kL1 * std::cos(q2) - kL2 * std::cos(q2 + q3);
    double c1 = std::cos(q1), s1 = std::sin(q1);
    double y = c1 * y0 - s1 * z0;
    double z = s1 * y0 + c1 * z0;
    feet[li] = kHipOffsetsB[li] + Eigen::Vector3d(x, y, z);
  }
  return feet;
}

std::array<double, 12> go2_analytical_ik(const std::array<Eigen::Vector3d, 4>& target_foot_hip) {
  std::array<double, 12> q_sdk{};
  for (int li = 0; li < 4; ++li) {
    double x = target_foot_hip[li].x();
    double y = target_foot_hip[li].y();
    double z = target_foot_hip[li].z();
    double r_yz2 = std::max(y * y + z * z, kHipY * kHipY + 1e-4);
    double d_leg = std::sqrt(r_yz2 - kHipY * kHipY);
    double y0 = kHipSide[li] * kHipY;
    double q1 = std::atan2(y * d_leg + z * y0, y * y0 - z * d_leg);
    double r = clamp_val(std::sqrt(x * x + d_leg * d_leg), 0.12, 0.98 * (kL1 + kL2));
    double cos_q3 = clamp_val((r * r - kL1 * kL1 - kL2 * kL2) / (2.0 * kL1 * kL2), -1.0, 1.0);
    double q3 = -std::acos(cos_q3);
    double q2 = std::atan2(-x, d_leg) - std::atan2(kL2 * std::sin(q3), kL1 + kL2 * std::cos(q3));
    int si = kLegToSdkStart[li];
    q_sdk[si]     = clamp_val(q1, -0.80, 0.80);
    q_sdk[si + 1] = clamp_val(q2, -0.50, 2.20);
    q_sdk[si + 2] = clamp_val(q3, -2.55, -0.85);
  }
  return q_sdk;
}

const std::array<Eigen::Vector2d, kRingPoints>& ring_offsets() {
  static const std::array<Eigen::Vector2d, kRingPoints> kOffsets = []() {
    std::array<Eigen::Vector2d, kRingPoints> out;
    constexpr std::array<std::pair<int, double>, 5> kRings = {{
        {6, 0.06}, {8, 0.12}, {10, 0.20}, {12, 0.30}, {16, 0.42}
    }};
    int idx = 0;
    for (const auto& ring : kRings) {
      int count = ring.first;
      double r = ring.second;
      for (int k = 0; k < count; ++k) {
        double ang = kTwoPi * static_cast<double>(k) / static_cast<double>(count);
        out[idx++] = Eigen::Vector2d(r * std::cos(ang), r * std::sin(ang));
      }
    }
    return out;
  }();
  return kOffsets;
}

const std::array<std::array<int, kRingPoints>, kRingPoints>& ring_nn_order() {
  static const std::array<std::array<int, kRingPoints>, kRingPoints> kOrder = []() {
    const auto& offs = ring_offsets();
    std::array<std::array<int, kRingPoints>, kRingPoints> ord;
    for (int i = 0; i < kRingPoints; ++i) {
      std::iota(ord[i].begin(), ord[i].end(), 0);
      std::stable_sort(ord[i].begin(), ord[i].end(), [&](int a, int b) {
        double da = (offs[i] - offs[a]).squaredNorm();
        double db = (offs[i] - offs[b]).squaredNorm();
        return da < db;
      });
    }
    return ord;
  }();
  return kOrder;
}

void unpack_grid_map_array(
    const float* raw_data,
    const std::string& dim0_label,
    int dim0_size,
    int dim1_size,
    int outer_start_index,
    int inner_start_index,
    std::vector<float>& out_grid,
    int& out_nrows,
    int& out_ncols) {
  std::string lbl = dim0_label;
  std::transform(lbl.begin(), lbl.end(), lbl.begin(), ::tolower);
  bool row_major = (lbl.find("row") != std::string::npos) && (lbl.find("col") == std::string::npos);

  if (row_major) {
    out_nrows = dim0_size;
    out_ncols = dim1_size;
    out_grid.resize(static_cast<size_t>(out_nrows) * out_ncols);
    for (int r = 0; r < out_nrows; ++r) {
      int sr = (r + outer_start_index) % dim0_size;
      if (sr < 0) sr += dim0_size;
      for (int c = 0; c < out_ncols; ++c) {
        int sc = (c + inner_start_index) % dim1_size;
        if (sc < 0) sc += dim1_size;
        out_grid[static_cast<size_t>(r) * out_ncols + c] = raw_data[static_cast<size_t>(sr) * dim1_size + sc];
      }
    }
  } else {
    // Column-major: dim0 = ncols, dim1 = nrows -> transpose into (nrows, ncols)
    out_nrows = dim1_size;
    out_ncols = dim0_size;
    out_grid.resize(static_cast<size_t>(out_nrows) * out_ncols);
    for (int r = 0; r < out_nrows; ++r) {
      int sr = (r + inner_start_index) % dim1_size;
      if (sr < 0) sr += dim1_size;
      for (int c = 0; c < out_ncols; ++c) {
        int sc = (c + outer_start_index) % dim0_size;
        if (sc < 0) sc += dim0_size;
        out_grid[static_cast<size_t>(r) * out_ncols + c] = raw_data[static_cast<size_t>(sc) * dim1_size + sr];
      }
    }
  }
}

FootScanResult sample_feet_from_grid(
    const ElevationGrid& grid,
    const Eigen::Vector3d& p_base_w,
    const std::array<double, 4>& q_base_wxyz,
    const std::array<double, 12>& q_sdk,
    std::mt19937_64& rng,
    double fallback_std,
    bool enable_wall_filter,
    double wall_height_threshold,
    FillMode wall_fill_mode,
    FillMode nan_fill_mode) {
  FootScanResult res_out;
  res_out.foot_center_h.fill(std::numeric_limits<double>::quiet_NaN());

  const Eigen::Matrix3d R_base = quat_to_rot(q_base_wxyz);
  const double yaw = std::atan2(R_base(1, 0), R_base(0, 0));
  const double cy_r = std::cos(yaw), sy_r = std::sin(yaw);

  const auto feet_b = go2_foot_positions_b(q_sdk);
  const int nrows = grid.nrows;
  const int ncols = grid.ncols;
  const double res = grid.resolution;
  const double half_x = 0.5 * static_cast<double>(nrows) * res;
  const double half_y = 0.5 * static_cast<double>(ncols) * res;
  const double c_m = std::cos(-grid.map_yaw);
  const double s_m = std::sin(-grid.map_yaw);

  const auto& offs = ring_offsets();
  std::array<double, kRingPoints> off_wx, off_wy;
  for (int i = 0; i < kRingPoints; ++i) {
    off_wx[i] = cy_r * offs[i].x() - sy_r * offs[i].y();
    off_wy[i] = sy_r * offs[i].x() + cy_r * offs[i].y();
  }

  int total_raw_nan = 0;
  for (int fi = 0; fi < 4; ++fi) {
    const Eigen::Vector3d fw = p_base_w + R_base * feet_b[fi];
    const double fx = fw.x(), fy = fw.y(), fz = fw.z();

    // Foot center height
    double dx0 = fx - grid.center_x;
    double dy0 = fy - grid.center_y;
    double mx0 = c_m * dx0 - s_m * dy0;
    double my0 = s_m * dx0 + c_m * dy0;
    int ix0 = static_cast<int>(std::floor((half_x - mx0) / res));
    int iy0 = static_cast<int>(std::floor((half_y - my0) / res));
    if (ix0 >= 0 && ix0 < nrows && iy0 >= 0 && iy0 < ncols) {
      double v0 = static_cast<double>(grid.data[static_cast<size_t>(ix0) * ncols + iy0]);
      if (std::isfinite(v0)) {
        res_out.foot_center_h[fi] = v0 - fz;
      }
    }

    std::array<double, kRingPoints> rel_h{};
    std::array<bool, kRingPoints> raw_nan_mask{};
    std::array<bool, kRingPoints> wall_mask{};
    bool any_wall = false, any_nan = false;

    for (int i = 0; i < kRingPoints; ++i) {
      double dx = fx + off_wx[i] - grid.center_x;
      double dy = fy + off_wy[i] - grid.center_y;
      double mx = c_m * dx - s_m * dy;
      double my = s_m * dx + c_m * dy;
      int ix = static_cast<int>(std::floor((half_x - mx) / res));
      int iy = static_cast<int>(std::floor((half_y - my) / res));
      double val = std::numeric_limits<double>::quiet_NaN();
      if (ix >= 0 && ix < nrows && iy >= 0 && iy < ncols) {
        val = static_cast<double>(grid.data[static_cast<size_t>(ix) * ncols + iy]);
      }
      if (!std::isfinite(val)) {
        raw_nan_mask[i] = true;
        any_nan = true;
        total_raw_nan++;
        rel_h[i] = std::numeric_limits<double>::quiet_NaN();
      } else {
        rel_h[i] = val - fz;
        if (enable_wall_filter && rel_h[i] > wall_height_threshold) {
          wall_mask[i] = true;
          any_wall = true;
        }
      }
    }

    if (wall_fill_mode == nan_fill_mode) {
      std::array<bool, kRingPoints> combined{};
      for (int i = 0; i < kRingPoints; ++i) combined[i] = raw_nan_mask[i] || wall_mask[i];
      fill_ring_invalid(rel_h, combined, wall_fill_mode, rng, fallback_std);
    } else {
      if (any_wall) {
        fill_ring_invalid(rel_h, wall_mask, wall_fill_mode, rng, fallback_std);
      }
      if (any_nan) {
        fill_ring_invalid(rel_h, raw_nan_mask, nan_fill_mode, rng, fallback_std);
      }
    }

    for (int i = 0; i < kRingPoints; ++i) {
      res_out.scans[fi * kRingPoints + i] = clamp_val(rel_h[i], -0.5, 0.5);
    }
  }

  res_out.nan_ratio = static_cast<double>(total_raw_nan) / static_cast<double>(kScanDim);
  return res_out;
}

// ---------- WildMikiPaperActionDecoder ----------

WildMikiPaperActionDecoder::WildMikiPaperActionDecoder(
    double dt, double base_freq_hz, double phase_offset_scale,
    double lift_height, double nominal_z, double joint_residual_scale,
    double move_lin_thresh, double move_yaw_thresh, bool always_step)
    : dt_(dt),
      base_freq_hz_(base_freq_hz),
      phase_offset_scale_(phase_offset_scale),
      lift_height_(lift_height),
      nominal_z_(nominal_z),
      joint_residual_scale_(joint_residual_scale),
      move_lin_thresh_(move_lin_thresh),
      move_yaw_thresh_(move_yaw_thresh),
      always_step_(always_step) {
  reset();
}

void WildMikiPaperActionDecoder::reset() {
  base_phase_ = 0.0;
  ftg_phi_ = trot_offsets_;
  stand_blend_ = always_step_ ? 1.0 : 0.0;
}

std::array<double, 8> WildMikiPaperActionDecoder::phase_features() const {
  std::array<double, 8> out;
  for (int i = 0; i < 4; ++i) {
    out[i] = std::sin(ftg_phi_[i]);
    out[4 + i] = std::cos(ftg_phi_[i]);
  }
  return out;
}

std::array<double, 12> WildMikiPaperActionDecoder::decode(
    const std::vector<double>& action_16,
    const std::array<double, 3>& cmd_vel) {
  if (action_16.size() != kMikiActDim) {
    throw std::runtime_error("WildMikiPaperActionDecoder expected 16-dim action");
  }
  double moving = 1.0;
  if (always_step_) {
    stand_blend_ = 1.0;
  } else {
    moving = (std::hypot(cmd_vel[0], cmd_vel[1]) > move_lin_thresh_ ||
              std::abs(cmd_vel[2]) > move_yaw_thresh_) ? 1.0 : 0.0;
    stand_blend_ = 0.75 * stand_blend_ + 0.25 * moving;
  }
  base_phase_ = wrap_2pi(base_phase_ + kTwoPi * dt_ * base_freq_hz_ * moving);

  std::array<Eigen::Vector3d, 4> target_foot;
  for (int li = 0; li < 4; ++li) {
    ftg_phi_[li] = wrap_2pi(base_phase_ + trot_offsets_[li] + phase_offset_scale_ * action_16[li] * stand_blend_);
    double in_sw = (ftg_phi_[li] < M_PI) ? 1.0 : 0.0;
    double t_sw = clamp_val(ftg_phi_[li] / M_PI, 0.0, 1.0);
    double u = 1.0 - t_sw;
    double lift = lift_height_ * (16.0 * t_sw * t_sw * u * u) * in_sw * stand_blend_;
    target_foot[li] = Eigen::Vector3d(0.0, kHipSide[li] * kHipY, nominal_z_ + lift);
  }

  auto q_ftg_sdk = go2_analytical_ik(target_foot);
  for (int li = 0; li < 4; ++li) {
    int si = kLegToSdkStart[li];
    for (int j = 0; j < 3; ++j) {
      q_ftg_sdk[si + j] += joint_residual_scale_ * action_16[4 + li * 3 + j];
    }
  }
  return q_ftg_sdk;
}

// ---------- WildRecurrentOnnxPolicy ----------

namespace {
Ort::SessionOptions make_ort_opts() {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(1);
  opts.SetInterOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
  opts.AddConfigEntry("session.inter_op.allow_spinning", "0");
  return opts;
}
}  // namespace

WildRecurrentOnnxPolicy::WildRecurrentOnnxPolicy(
    const std::string& onnx_path,
    const std::string& policy_mode,
    double clip_actions_override)
    : env_(ORT_LOGGING_LEVEL_WARNING, "wild_policy"),
      session_(env_, onnx_path.c_str(), make_ort_opts()),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      h_state_(kGruLayers * 1 * kGruHidden, 0.0f) {
  Ort::AllocatorWithDefaultOptions alloc;
  inp0_name_ = session_.GetInputNameAllocated(0, alloc).get();
  inp1_name_ = session_.GetInputNameAllocated(1, alloc).get();
  out0_name_ = session_.GetOutputNameAllocated(0, alloc).get();
  out1_name_ = session_.GetOutputNameAllocated(1, alloc).get();
  input_names_ = {inp0_name_.c_str(), inp1_name_.c_str()};
  output_names_ = {out0_name_.c_str(), out1_name_.c_str()};

  auto in_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  auto out_shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  obs_dim_ = static_cast<int>(in_shape.back());
  act_dim_ = static_cast<int>(out_shape.back());

  std::string detected = (obs_dim_ == kMikiObsDim && act_dim_ == kMikiActDim) ? "miki_paper" : "v2";
  if (policy_mode == "auto") {
    policy_mode_ = detected;
  } else {
    if (policy_mode == "miki_paper" && (obs_dim_ != kMikiObsDim || act_dim_ != kMikiActDim)) {
      throw std::runtime_error("ONNX dims do not match miki_paper (317->16)");
    }
    if (policy_mode == "v2" && (obs_dim_ != kStudentObsDim || act_dim_ != 12)) {
      throw std::runtime_error("ONNX dims do not match v2 (301->12)");
    }
    policy_mode_ = policy_mode;
  }

  if (clip_actions_override > 0.0) {
    clip_actions_ = clip_actions_override;
  } else {
    clip_actions_ = (policy_mode_ == "miki_paper") ? 4.0 : 10.0;
  }

  // Warm-up inference
  std::vector<float> zero_obs(obs_dim_, 0.0f);
  act(zero_obs);
  reset();
}

void WildRecurrentOnnxPolicy::reset() {
  std::fill(h_state_.begin(), h_state_.end(), 0.0f);
}

std::vector<double> WildRecurrentOnnxPolicy::act(const std::vector<float>& obs) {
  if (static_cast<int>(obs.size()) != obs_dim_) {
    throw std::runtime_error("WildRecurrentOnnxPolicy::act obs size mismatch");
  }
  std::array<int64_t, 2> obs_shape{1, obs_dim_};
  std::array<int64_t, 3> h_shape{kGruLayers, 1, kGruHidden};

  std::array<Ort::Value, 2> inputs{
      Ort::Value::CreateTensor<float>(mem_info_, const_cast<float*>(obs.data()), obs.size(), obs_shape.data(), obs_shape.size()),
      Ort::Value::CreateTensor<float>(mem_info_, h_state_.data(), h_state_.size(), h_shape.data(), h_shape.size()),
  };
  auto outputs = session_.Run(
      Ort::RunOptions{nullptr},
      input_names_.data(), inputs.data(), inputs.size(),
      output_names_.data(), output_names_.size());

  const float* act_ptr = outputs[0].GetTensorData<float>();
  const float* h_ptr = outputs[1].GetTensorData<float>();
  std::memcpy(h_state_.data(), h_ptr, h_state_.size() * sizeof(float));

  std::vector<double> out(act_dim_);
  for (int i = 0; i < act_dim_; ++i) {
    out[i] = clamp_val(static_cast<double>(act_ptr[i]), -clip_actions_, clip_actions_);
  }
  return out;
}

// ---------- WildObsBuilder ----------

WildObsBuilder::WildObsBuilder(
    const std::array<double, 12>& nominal_policy,
    const std::array<int, 12>& joint_map,
    int action_dim,
    WildMikiPaperActionDecoder* ftg_decoder)
    : nominal_(nominal_policy),
      joint_map_(joint_map),
      action_dim_(action_dim),
      ftg_decoder_(ftg_decoder),
      last_action_(action_dim, 0.0) {}

void WildObsBuilder::reset() {
  q_hist_.clear();
  dq_hist_.clear();
  act_hist_.clear();
  std::fill(last_action_.begin(), last_action_.end(), 0.0);
  if (ftg_decoder_) ftg_decoder_->reset();
}

void WildObsBuilder::set_last_action(const std::vector<double>& action) {
  last_action_ = action;
}

std::vector<float> WildObsBuilder::build(
    const RobotState& state,
    const std::array<double, 3>& command,
    const std::array<double, kScanDim>& scans) {
  Eigen::Vector3d gravity_b = quat_to_rot(state.quat).transpose() * Eigen::Vector3d(0.0, 0.0, -1.0);
  std::array<double, 3> ang_vel = {state.gyro[0] * 0.2, state.gyro[1] * 0.2, state.gyro[2] * 0.2};

  std::array<double, 12> q_rel{}, dq_scaled{};
  for (int i = 0; i < 12; ++i) {
    int sdk_i = joint_map_[i];
    q_rel[i] = state.q[sdk_i] - nominal_[i];
    dq_scaled[i] = state.dq[sdk_i] * 0.05;
  }

  if (q_hist_.empty()) {
    for (int k = 0; k < 3; ++k) q_hist_.push_back(q_rel);
    std::vector<double> zero_act(action_dim_, 0.0);
    for (int k = 0; k < 2; ++k) {
      dq_hist_.push_back(dq_scaled);
      act_hist_.push_back(zero_act);
    }
  } else {
    q_hist_.pop_front();
    q_hist_.push_back(q_rel);
    dq_hist_.pop_front();
    dq_hist_.push_back(dq_scaled);
    act_hist_.pop_front();
    act_hist_.push_back(last_action_);
  }

  const int total_dim = 3 + 3 + 3 + 36 + 24 + 2 * action_dim_ + (ftg_decoder_ ? 8 : 0) + kScanDim;
  std::vector<float> obs;
  obs.reserve(total_dim);
  for (int i = 0; i < 3; ++i) obs.push_back(static_cast<float>(command[i]));
  for (int i = 0; i < 3; ++i) obs.push_back(static_cast<float>(gravity_b[i]));
  for (int i = 0; i < 3; ++i) obs.push_back(static_cast<float>(ang_vel[i]));
  for (const auto& qh : q_hist_) {
    for (double v : qh) obs.push_back(static_cast<float>(v));
  }
  for (const auto& dqh : dq_hist_) {
    for (double v : dqh) obs.push_back(static_cast<float>(v));
  }
  for (const auto& ah : act_hist_) {
    for (double v : ah) obs.push_back(static_cast<float>(v));
  }
  if (ftg_decoder_) {
    auto pf = ftg_decoder_->phase_features();
    for (double v : pf) obs.push_back(static_cast<float>(v));
  }
  for (double v : scans) obs.push_back(static_cast<float>(v));
  return obs;
}

// ---------- UnitreeRemoteParser ----------

UnitreeRemoteParser::UnitreeRemoteParser(
    double max_vx, double max_vy, double max_wz,
    double deadzone, double floor_vx, double floor_vy, double floor_wz)
    : max_vx_(max_vx), max_vy_(max_vy), max_wz_(max_wz),
      floor_vx_(std::min(floor_vx, max_vx)),
      floor_vy_(std::min(floor_vy, max_vy)),
      floor_wz_(std::min(floor_wz, max_wz)),
      deadzone_(deadzone) {}

double UnitreeRemoteParser::axis(double stick, double floor_v, double top_v) const {
  double a = std::abs(stick);
  if (a < deadzone_) return 0.0;
  double s = std::min(1.0, (a - deadzone_) / std::max(1e-6, 1.0 - deadzone_));
  return std::copysign(floor_v + (top_v - floor_v) * s, stick);
}

std::string UnitreeRemoteParser::parse(const std::array<uint8_t, 40>& raw, std::array<double, 3>& out_vel) {
  uint8_t b1 = raw[2];
  uint8_t b2 = raw[3];
  bool lt    = ((b1 >> 5) & 1) != 0;
  bool back  = ((b1 >> 3) & 1) != 0;
  bool start = ((b1 >> 2) & 1) != 0;
  bool btn_b = ((b2 >> 1) & 1) != 0;
  bool btn_a = (b2 & 1) != 0;

  float lx = 0.0f, rx = 0.0f, ly = 0.0f;
  std::memcpy(&lx, raw.data() + 4, 4);
  std::memcpy(&rx, raw.data() + 8, 4);
  std::memcpy(&ly, raw.data() + 20, 4);

  out_vel[0] =  axis(ly, floor_vx_, max_vx_);
  out_vel[1] = -axis(lx, floor_vy_, max_vy_);
  out_vel[2] = -axis(rx, floor_wz_, max_wz_);

  std::string evt;
  if ((lt && btn_b) || back) {
    evt = "estop";
  } else if (btn_b && !prev_b_) {
    evt = "damp";
  } else if (start && !prev_start_) {
    evt = "policy";
  } else if (btn_a && !prev_a_) {
    evt = "stand";
  }
  prev_a_ = btn_a;
  prev_b_ = btn_b;
  prev_start_ = start;
  return evt;
}

// ---------- SafetyMonitor ----------

SafetyMonitor::SafetyMonitor(const SafetyConfig& cfg) : cfg_(cfg) {}

void SafetyMonitor::reset() {
  has_err_since_ = false;
  joint_error_since_ = 0.0;
}

bool SafetyMonitor::check(
    double now, const RobotState& state, const std::array<double, 12>& target,
    Mode mode, double state_timeout_s, bool tracking, std::string& reasons) {
  std::ostringstream oss;
  bool tripped = false;
  auto add = [&](const std::string& s) {
    if (tripped) oss << ", ";
    oss << s;
    tripped = true;
  };

  double age = now - state.stamp;
  if (age > state_timeout_s) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "stale LowState %.3fs", age);
    add(buf);
  }

  if (mode == Mode::STAND || mode == Mode::POLICY) {
    double r = 0.0, p = 0.0;
    roll_pitch(state.quat, r, p);
    if (std::abs(r) > cfg_.max_roll_rad) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "roll %.2f", r);
      add(buf);
    }
    if (std::abs(p) > cfg_.max_pitch_rad) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "pitch %.2f", p);
      add(buf);
    }
    double max_t = *std::max_element(state.temperature.begin(), state.temperature.end());
    if (max_t > cfg_.max_motor_temperature_c) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "motor temperature %.0f", max_t);
      add(buf);
    }
  }

  if (tracking) {
    double max_err = 0.0;
    for (int i = 0; i < 12; ++i) {
      max_err = std::max(max_err, std::abs(target[i] - state.q[i]));
    }
    if (max_err > cfg_.max_joint_error_rad) {
      if (!has_err_since_) {
        has_err_since_ = true;
        joint_error_since_ = now;
      } else if (now - joint_error_since_ > cfg_.joint_error_time_s) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "joint tracking error %.2f", max_err);
        add(buf);
      }
    } else {
      has_err_since_ = false;
    }
  }

  reasons = oss.str();
  return tripped;
}

// ---------- PoseTracker ----------

PoseTracker::PoseTracker(
    double extrapolate_max_s, double max_z_jump_m,
    double max_z_rate_mps, double z_resync_hold_s)
    : extrapolate_max_s_(extrapolate_max_s),
      max_z_jump_m_(max_z_jump_m),
      max_z_rate_mps_(max_z_rate_mps),
      z_resync_hold_s_(z_resync_hold_s) {}

void PoseTracker::reset() {
  initialized_ = false;
  prev_stamp_ = 0.0;
  vel_xy_.setZero();
  vel_wz_ = 0.0;
  accepted_z_ = 0.0;
  z_candidate_active_ = false;
}

PoseTracker::Output PoseTracker::update(
    const Eigen::Vector3d& p_raw,
    const std::array<double, 4>& q_raw,
    double pose_stamp_s,
    double now_s) {
  Output out;
  out.p_base = p_raw;
  out.q_base = q_raw;
  out.tf_age_s = (pose_stamp_s > 0.0) ? std::max(0.0, now_s - pose_stamp_s) : 0.0;

  double yaw = quat_yaw_wxyz(q_raw);
  if (!initialized_) {
    initialized_ = true;
    prev_stamp_ = pose_stamp_s;
    prev_p_ = p_raw;
    prev_yaw_ = yaw;
    accepted_z_ = p_raw.z();
    z_candidate_active_ = false;
    return out;
  }

  double dt = pose_stamp_s - prev_stamp_;
  if (dt >= 0.02 && dt <= 0.35) {
    // 1) Planar velocity estimate for bounded extrapolation
    Eigen::Vector2d v_raw = (p_raw.head<2>() - prev_p_.head<2>()) / dt;
    double spd = v_raw.norm();
    if (spd > 1.5) v_raw *= (1.5 / spd);
    double wz_raw = clamp_val(wrap_pi(yaw - prev_yaw_) / dt, -2.5, 2.5);
    constexpr double kAlpha = 0.8;
    vel_xy_ = kAlpha * v_raw + (1.0 - kAlpha) * vel_xy_;
    vel_wz_ = kAlpha * wz_raw + (1.0 - kAlpha) * vel_wz_;

    // 2) Physics-based |dz| spike guard with persistent re-sync
    if (max_z_jump_m_ > 0.0) {
      double z_lim = std::max(max_z_jump_m_, max_z_rate_mps_ * dt);
      if (std::abs(p_raw.z() - accepted_z_) <= z_lim) {
        accepted_z_ = p_raw.z();
        z_candidate_active_ = false;
      } else {
        if (!z_candidate_active_ || std::abs(p_raw.z() - z_candidate_ref_) > 0.04) {
          z_candidate_active_ = true;
          z_candidate_ref_ = p_raw.z();
          z_candidate_since_ = pose_stamp_s;
          out.z_spike_rejected = true;
        } else if ((pose_stamp_s - z_candidate_since_) >= z_resync_hold_s_) {
          accepted_z_ = p_raw.z();
          z_candidate_active_ = false;
          out.z_resynced = true;
        } else {
          out.z_spike_rejected = true;
        }
      }
    } else {
      accepted_z_ = p_raw.z();
    }

    prev_stamp_ = pose_stamp_s;
    prev_p_ = p_raw;
    prev_yaw_ = yaw;
  } else if (dt > 0.35 || dt < -0.05) {
    vel_xy_.setZero();
    vel_wz_ = 0.0;
    prev_stamp_ = pose_stamp_s;
    prev_p_ = p_raw;
    prev_yaw_ = yaw;
    accepted_z_ = p_raw.z();
    z_candidate_active_ = false;
  } else {
    // Same TF stamp as previous query (between 10 Hz FAST-LIO updates):
    // still enforce accepted_z_ in case the current TF frame was rejected as a spike.
    if (max_z_jump_m_ > 0.0 && std::abs(p_raw.z() - accepted_z_) > max_z_jump_m_) {
      out.z_spike_rejected = true;
    }
  }

  out.p_base.z() = accepted_z_;
  out.vxy = vel_xy_.norm();

  if (extrapolate_max_s_ > 0.0 && pose_stamp_s > 0.0) {
    out.extrap_s = std::min(out.tf_age_s, extrapolate_max_s_);
    if (out.extrap_s > 0.0) {
      out.p_base.x() += vel_xy_.x() * out.extrap_s;
      out.p_base.y() += vel_xy_.y() * out.extrap_s;
      if (std::abs(vel_wz_) > 1e-3) {
        out.q_base = rotate_quat_world_z_wxyz(out.q_base, vel_wz_ * out.extrap_s);
      }
    }
  }
  return out;
}

}  // namespace wild
