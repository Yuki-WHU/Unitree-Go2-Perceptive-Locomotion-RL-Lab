#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <onnxruntime_cxx_api.h>

namespace wild {

constexpr int kNumLegs = 4;
constexpr int kNumJoints = 12;
constexpr int kRingPoints = 52;
constexpr int kScanDim = kNumLegs * kRingPoints;  // 208
constexpr int kGruLayers = 2;
constexpr int kGruHidden = 64;
constexpr int kStudentObsDim = 301;
constexpr int kMikiObsDim = 317;
constexpr int kMikiActDim = 16;

// SDK joint order: FR(0..2), FL(3..5), RR(6..8), RL(9..11)
// Leg order [FL, FR, RL, RR] -> starting SDK index
constexpr std::array<int, 4> kLegToSdkStart = {3, 0, 9, 6};
constexpr std::array<double, 4> kHipSide = {1.0, -1.0, 1.0, -1.0};
constexpr double kHipY = 0.0955;
constexpr double kL1 = 0.213;
constexpr double kL2 = 0.213;

enum class Mode : int {
  INIT = 0,
  DAMP = 1,
  STAND = 2,
  POLICY = 3,
  ESTOP = 4,
};

inline const char* mode_name(Mode m) {
  switch (m) {
    case Mode::INIT: return "init";
    case Mode::DAMP: return "damp";
    case Mode::STAND: return "stand";
    case Mode::POLICY: return "policy";
    case Mode::ESTOP: return "estop";
  }
  return "unknown";
}

enum class FillMode {
  NEAREST,
  ZERO,
  NOISE,
};

struct RobotState {
  double stamp = 0.0;  // monotonic seconds
  std::array<double, 12> q{};
  std::array<double, 12> dq{};
  std::array<double, 12> tau_est{};
  std::array<double, 4> quat{1.0, 0.0, 0.0, 0.0};  // w, x, y, z
  std::array<double, 3> gyro{};
  std::array<double, 3> acc{};
  std::array<double, 4> foot_force{};
  std::array<double, 12> temperature{};
  std::array<uint8_t, 40> wireless_remote{};
  bool has_remote = false;
};

struct ElevationGrid {
  std::vector<float> data;  // row-major (nrows, ncols): row 0 = +x_max, col 0 = +y_max
  int nrows = 0;
  int ncols = 0;
  double resolution = 0.04;
  double center_x = 0.0;
  double center_y = 0.0;
  double map_yaw = 0.0;
  std::string frame_id;
  double rx_mono = -1e9;
};

struct FootScanResult {
  std::array<double, kScanDim> scans{};
  double nan_ratio = 1.0;
  std::array<double, 4> foot_center_h{};
};

// Quaternion & kinematics
Eigen::Matrix3d quat_to_rot(const std::array<double, 4>& quat_wxyz);
void roll_pitch(const std::array<double, 4>& quat_wxyz, double& roll, double& pitch);
double quat_yaw_wxyz(const std::array<double, 4>& q);
std::array<double, 4> rotate_quat_world_z_wxyz(const std::array<double, 4>& q, double dyaw);

std::array<Eigen::Vector3d, 4> go2_foot_positions_b(const std::array<double, 12>& q_sdk);
std::array<double, 12> go2_analytical_ik(const std::array<Eigen::Vector3d, 4>& target_foot_hip);

// Precomputed 52-point ring offsets and nearest-neighbor lookup table
const std::array<Eigen::Vector2d, kRingPoints>& ring_offsets();
const std::array<std::array<int, kRingPoints>, kRingPoints>& ring_nn_order();

// GridMap unpack + 4x52 foot height scan sampling (matches wild_deploy.py)
void unpack_grid_map_array(
    const float* raw_data,
    const std::string& dim0_label,
    int dim0_size,
    int dim1_size,
    int outer_start_index,
    int inner_start_index,
    std::vector<float>& out_grid,
    int& out_nrows,
    int& out_ncols);

FootScanResult sample_feet_from_grid(
    const ElevationGrid& grid,
    const Eigen::Vector3d& p_base_w,
    const std::array<double, 4>& q_base_wxyz,
    const std::array<double, 12>& q_sdk,
    std::mt19937_64& rng,
    double fallback_std = 0.25,
    bool enable_wall_filter = true,
    double wall_height_threshold = 0.32,
    FillMode wall_fill_mode = FillMode::NEAREST,
    FillMode nan_fill_mode = FillMode::NEAREST);

// 16-dim FTG + Go2 analytical IK + linear joint residual decoder
class WildMikiPaperActionDecoder {
 public:
  WildMikiPaperActionDecoder(
      double dt = 0.02,
      double base_freq_hz = 1.6,
      double phase_offset_scale = 0.30,
      double lift_height = 0.16,
      double nominal_z = -0.31,
      double joint_residual_scale = 0.25,
      double move_lin_thresh = 0.06,
      double move_yaw_thresh = 0.08,
      bool always_step = true);

  void reset();
  std::array<double, 8> phase_features() const;
  std::array<double, 12> decode(const std::vector<double>& action_16, const std::array<double, 3>& cmd_vel);

 private:
  double dt_;
  double base_freq_hz_;
  double phase_offset_scale_;
  double lift_height_;
  double nominal_z_;
  double joint_residual_scale_;
  double move_lin_thresh_;
  double move_yaw_thresh_;
  bool always_step_;

  std::array<double, 4> trot_offsets_{0.0, M_PI, M_PI, 0.0};
  double base_phase_ = 0.0;
  std::array<double, 4> ftg_phi_{0.0, M_PI, M_PI, 0.0};
  double stand_blend_ = 1.0;
};

// ONNXRuntime C++ recurrent GRU policy (single-thread, zero spinning)
class WildRecurrentOnnxPolicy {
 public:
  WildRecurrentOnnxPolicy(
      const std::string& onnx_path,
      const std::string& policy_mode = "auto",
      double clip_actions_override = -1.0);

  void reset();
  std::vector<double> act(const std::vector<float>& obs);

  int obs_dim() const { return obs_dim_; }
  int act_dim() const { return act_dim_; }
  double clip_actions() const { return clip_actions_; }
  const std::string& policy_mode() const { return policy_mode_; }

 private:
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo mem_info_;
  int obs_dim_ = 0;
  int act_dim_ = 0;
  double clip_actions_ = 4.0;
  std::string policy_mode_;
  std::vector<float> h_state_;
  std::array<const char*, 2> input_names_{"obs", "h_in"};
  std::array<const char*, 2> output_names_{"action", "h_out"};
  std::string inp0_name_, inp1_name_, out0_name_, out1_name_;
};

// Observation builder (317-dim miki_paper or 301-dim v2)
class WildObsBuilder {
 public:
  WildObsBuilder(
      const std::array<double, 12>& nominal_policy,
      const std::array<int, 12>& joint_map,
      int action_dim,
      WildMikiPaperActionDecoder* ftg_decoder = nullptr);

  void reset();
  void set_last_action(const std::vector<double>& action);
  std::vector<float> build(
      const RobotState& state,
      const std::array<double, 3>& command,
      const std::array<double, kScanDim>& scans);

 private:
  std::array<double, 12> nominal_;
  std::array<int, 12> joint_map_;
  int action_dim_;
  WildMikiPaperActionDecoder* ftg_decoder_;

  std::deque<std::array<double, 12>> q_hist_;
  std::deque<std::array<double, 12>> dq_hist_;
  std::deque<std::vector<double>> act_hist_;
  std::vector<double> last_action_;
};

// Unitree 40-byte wireless remote parser
class UnitreeRemoteParser {
 public:
  UnitreeRemoteParser(
      double max_vx = 0.8, double max_vy = 0.35, double max_wz = 1.0,
      double deadzone = 0.08,
      double floor_vx = 0.0, double floor_vy = 0.0, double floor_wz = 0.0);

  // Returns event string ("estop", "damp", "policy", "stand", or "")
  std::string parse(const std::array<uint8_t, 40>& raw, std::array<double, 3>& out_vel);

  double floor_vx() const { return floor_vx_; }
  double floor_vy() const { return floor_vy_; }
  double floor_wz() const { return floor_wz_; }
  double max_vx() const { return max_vx_; }
  double max_vy() const { return max_vy_; }
  double max_wz() const { return max_wz_; }

 private:
  double axis(double stick, double floor_v, double top_v) const;

  double max_vx_, max_vy_, max_wz_;
  double floor_vx_, floor_vy_, floor_wz_;
  double deadzone_;
  bool prev_a_ = false;
  bool prev_b_ = false;
  bool prev_start_ = false;
};

// Safety monitor (exact match with safety.py)
struct SafetyConfig {
  double max_roll_rad = 0.75;
  double max_pitch_rad = 0.75;
  double max_motor_temperature_c = 85.0;
  double max_joint_error_rad = 0.8;
  double joint_error_time_s = 0.20;
  double joint_margin_rad = 0.10;
};

class SafetyMonitor {
 public:
  explicit SafetyMonitor(const SafetyConfig& cfg);
  void reset();
  bool check(
      double now,
      const RobotState& state,
      const std::array<double, 12>& target,
      Mode mode,
      double state_timeout_s,
      bool tracking,
      std::string& reasons);

 private:
  SafetyConfig cfg_;
  bool has_err_since_ = false;
  double joint_error_since_ = 0.0;
};

// Planar velocity extrapolation + physics-based |dz| spike guard with persistent re-sync
class PoseTracker {
 public:
  PoseTracker(
      double extrapolate_max_s = 0.12,
      double max_z_jump_m = 0.15,
      double max_z_rate_mps = 1.5,
      double z_resync_hold_s = 0.50);

  void reset();

  struct Output {
    Eigen::Vector3d p_base = Eigen::Vector3d::Zero();
    std::array<double, 4> q_base{1.0, 0.0, 0.0, 0.0};
    double tf_age_s = 0.0;
    double extrap_s = 0.0;
    double vxy = 0.0;
    bool z_spike_rejected = false;
    bool z_resynced = false;
  };

  Output update(
      const Eigen::Vector3d& p_raw,
      const std::array<double, 4>& q_raw,
      double pose_stamp_s,
      double now_s);

 private:
  double extrapolate_max_s_;
  double max_z_jump_m_;
  double max_z_rate_mps_;
  double z_resync_hold_s_;

  bool initialized_ = false;
  double prev_stamp_ = 0.0;
  Eigen::Vector3d prev_p_ = Eigen::Vector3d::Zero();
  double prev_yaw_ = 0.0;
  Eigen::Vector2d vel_xy_ = Eigen::Vector2d::Zero();
  double vel_wz_ = 0.0;

  // Z spike guard state
  double accepted_z_ = 0.0;
  bool z_candidate_active_ = false;
  double z_candidate_ref_ = 0.0;
  double z_candidate_since_ = 0.0;
};

// Command slew-rate limiter (exact match with types.py Command.slew)
inline void slew_command(
    std::array<double, 3>& cur,
    const std::array<double, 3>& target,
    double dt,
    double max_rate) {
  double d0 = target[0] - cur[0];
  double d1 = target[1] - cur[1];
  double d2 = target[2] - cur[2];
  double norm = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
  double limit = max_rate * dt;
  if (norm > limit && norm > 0.0) {
    double s = limit / norm;
    d0 *= s;
    d1 *= s;
    d2 *= s;
  }
  cur[0] += d0;
  cur[1] += d1;
  cur[2] += d2;
}

}  // namespace wild
