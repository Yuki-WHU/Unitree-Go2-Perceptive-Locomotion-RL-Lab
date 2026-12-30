#include "wild_core.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/select.h>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

#include <yaml-cpp/yaml.h>

#include <ros/ros.h>
#include <grid_map_msgs/GridMap.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/go2/sport/sport_client.hpp>

using namespace wild;

namespace {

std::atomic<bool> g_sigint_requested{false};
void handle_signal(int) {
  g_sigint_requested.store(true, std::memory_order_relaxed);
}

inline double mono_now() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

inline void sleep_until_mono(double target_s) {
  struct timespec ts;
  ts.tv_sec = static_cast<time_t>(target_s);
  ts.tv_nsec = static_cast<long>((target_s - static_cast<double>(ts.tv_sec)) * 1e9);
  if (ts.tv_nsec >= 1000000000L) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000L; }
  if (ts.tv_nsec < 0) ts.tv_nsec = 0;
  clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
}

// Unitree official CRC32 for LowCmd_
uint32_t crc32_core(const uint32_t* ptr, uint32_t len) {
  uint32_t CRC32 = 0xFFFFFFFF;
  constexpr uint32_t dwPolynomial = 0x04c11db7;
  for (uint32_t i = 0; i < len; ++i) {
    uint32_t xbit = 1u << 31;
    uint32_t data = ptr[i];
    for (uint32_t bits = 0; bits < 32; ++bits) {
      if (CRC32 & 0x80000000u) {
        CRC32 <<= 1;
        CRC32 ^= dwPolynomial;
      } else {
        CRC32 <<= 1;
      }
      if (data & xbit) CRC32 ^= dwPolynomial;
      xbit >>= 1;
    }
  }
  return CRC32;
}

// Standard IEEE 802.3 CRC32 for ZIP archive entries
uint32_t zip_crc32(const uint8_t* data, size_t len) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      table[i] = c;
    }
    init = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

// Minimal uncompressed NPZ writer (100% compatible with numpy.load)
class NpzWriter {
 public:
  void add_f64(const std::string& name, const double* data, const std::vector<size_t>& shape) {
    size_t count = 1;
    for (size_t s : shape) count *= s;
    std::ostringstream hdr;
    hdr << "{'descr': '<f8', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
      hdr << shape[i];
      if (shape.size() == 1 || i + 1 < shape.size()) hdr << ", ";
    }
    hdr << "), }";
    std::string hstr = hdr.str();
    size_t preamble = 10;
    size_t pad = 64 - ((preamble + hstr.size() + 1) % 64);
    if (pad == 64) pad = 0;
    hstr.append(pad, ' ');
    hstr.push_back('\n');

    std::vector<uint8_t> npy;
    npy.reserve(preamble + hstr.size() + count * sizeof(double));
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    npy.insert(npy.end(), magic, magic + 8);
    uint16_t hlen = static_cast<uint16_t>(hstr.size());
    npy.push_back(hlen & 0xFF);
    npy.push_back((hlen >> 8) & 0xFF);
    npy.insert(npy.end(), hstr.begin(), hstr.end());
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(data);
    npy.insert(npy.end(), raw, raw + count * sizeof(double));

    Entry e;
    e.filename = name + ".npy";
    e.crc = zip_crc32(npy.data(), npy.size());
    e.payload = std::move(npy);
    entries_.push_back(std::move(e));
  }

  bool save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    auto w16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto w32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };

    std::vector<uint32_t> offsets;
    offsets.reserve(entries_.size());
    for (const auto& e : entries_) {
      offsets.push_back(static_cast<uint32_t>(f.tellp()));
      w32(0x04034b50u); w16(20); w16(0); w16(0); w16(0); w16(0);
      w32(e.crc);
      w32(static_cast<uint32_t>(e.payload.size()));
      w32(static_cast<uint32_t>(e.payload.size()));
      w16(static_cast<uint16_t>(e.filename.size()));
      w16(0);
      f.write(e.filename.data(), e.filename.size());
      f.write(reinterpret_cast<const char*>(e.payload.data()), e.payload.size());
    }
    uint32_t cd_start = static_cast<uint32_t>(f.tellp());
    for (size_t i = 0; i < entries_.size(); ++i) {
      const auto& e = entries_[i];
      w32(0x02014b50u); w16(20); w16(20); w16(0); w16(0); w16(0); w16(0);
      w32(e.crc);
      w32(static_cast<uint32_t>(e.payload.size()));
      w32(static_cast<uint32_t>(e.payload.size()));
      w16(static_cast<uint16_t>(e.filename.size()));
      w16(0); w16(0); w16(0); w16(0); w32(0);
      w32(offsets[i]);
      f.write(e.filename.data(), e.filename.size());
    }
    uint32_t cd_size = static_cast<uint32_t>(f.tellp()) - cd_start;
    w32(0x06054b50u); w16(0); w16(0);
    w16(static_cast<uint16_t>(entries_.size()));
    w16(static_cast<uint16_t>(entries_.size()));
    w32(cd_size); w32(cd_start); w16(0);
    return f.good();
  }

 private:
  struct Entry {
    std::string filename;
    uint32_t crc = 0;
    std::vector<uint8_t> payload;
  };
  std::vector<Entry> entries_;
};

// 100 Hz Telemetry Logger -> standard .npz
class RunLogger {
 public:
  RunLogger(const std::string& log_dir, int log_hz, int ctrl_hz)
      : log_dir_(log_dir),
        stride_(std::max(1, ctrl_hz / std::max(1, log_hz))) {
    const size_t reserve_n = 30000;
    t_.reserve(reserve_n);
    mode_.reserve(reserve_n);
    q_.reserve(reserve_n * 12);
    dq_.reserve(reserve_n * 12);
    tau_est_.reserve(reserve_n * 12);
    quat_.reserve(reserve_n * 4);
    gyro_.reserve(reserve_n * 3);
    acc_.reserve(reserve_n * 3);
    foot_force_.reserve(reserve_n * 4);
    target_q_.reserve(reserve_n * 12);
    kp_.reserve(reserve_n * 12);
    kd_.reserve(reserve_n * 12);
    command_.reserve(reserve_n * 3);
    loop_dt_.reserve(reserve_n);
    policy_ms_.reserve(reserve_n);
    base_pos_.reserve(reserve_n * 3);
  }

  void log(
      double now, Mode m, const RobotState& st,
      const std::array<double, 12>& tq,
      const std::array<double, 12>& kp,
      const std::array<double, 12>& kd,
      const std::array<double, 3>& cmd,
      double ldt, double pms,
      const Eigen::Vector3d& bp) {
    if ((counter_++ % stride_) != 0) return;
    t_.push_back(now);
    mode_.push_back(static_cast<double>(static_cast<int>(m)));
    q_.insert(q_.end(), st.q.begin(), st.q.end());
    dq_.insert(dq_.end(), st.dq.begin(), st.dq.end());
    tau_est_.insert(tau_est_.end(), st.tau_est.begin(), st.tau_est.end());
    quat_.insert(quat_.end(), st.quat.begin(), st.quat.end());
    gyro_.insert(gyro_.end(), st.gyro.begin(), st.gyro.end());
    acc_.insert(acc_.end(), st.acc.begin(), st.acc.end());
    foot_force_.insert(foot_force_.end(), st.foot_force.begin(), st.foot_force.end());
    target_q_.insert(target_q_.end(), tq.begin(), tq.end());
    kp_.insert(kp_.end(), kp.begin(), kp.end());
    kd_.insert(kd_.end(), kd.begin(), kd.end());
    command_.insert(command_.end(), cmd.begin(), cmd.end());
    loop_dt_.push_back(ldt);
    policy_ms_.push_back(pms);
    base_pos_.push_back(bp.x());
    base_pos_.push_back(bp.y());
    base_pos_.push_back(bp.z());
  }

  std::string save() const {
    mkdir(log_dir_.c_str(), 0755);
    std::time_t tt = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&tt, &tm_now);
    char fname[128];
    std::strftime(fname, sizeof(fname), "run_cpp_%Y%m%d_%H%M%S.npz", &tm_now);
    std::string full = log_dir_ + "/" + fname;

    size_t N = t_.size();
    NpzWriter w;
    w.add_f64("t", t_.data(), {N});
    w.add_f64("mode", mode_.data(), {N});
    w.add_f64("q", q_.data(), {N, 12});
    w.add_f64("dq", dq_.data(), {N, 12});
    w.add_f64("tau_est", tau_est_.data(), {N, 12});
    w.add_f64("quat", quat_.data(), {N, 4});
    w.add_f64("gyro", gyro_.data(), {N, 3});
    w.add_f64("acc", acc_.data(), {N, 3});
    w.add_f64("foot_force", foot_force_.data(), {N, 4});
    w.add_f64("target_q", target_q_.data(), {N, 12});
    w.add_f64("kp", kp_.data(), {N, 12});
    w.add_f64("kd", kd_.data(), {N, 12});
    w.add_f64("command", command_.data(), {N, 3});
    w.add_f64("loop_dt", loop_dt_.data(), {N});
    w.add_f64("policy_ms", policy_ms_.data(), {N});
    w.add_f64("base_pos", base_pos_.data(), {N, 3});
    if (!w.save(full)) return "(save failed)";
    return full;
  }

 private:
  std::string log_dir_;
  int stride_;
  uint64_t counter_ = 0;
  std::vector<double> t_, mode_, q_, dq_, tau_est_, quat_, gyro_, acc_, foot_force_;
  std::vector<double> target_q_, kp_, kd_, command_, loop_dt_, policy_ms_, base_pos_;
};

// Direct ROS1 C++ Elevation + TF2 HeightScanProvider (replaces ros1_emc_bridge.py)
class RosElevationProvider {
 public:
  struct Config {
    std::string mode = "emc";  // emc | flat | blind
    std::string topic = "/perception/elevation_map";
    std::string layer = "elevation";
    std::string map_frame = "";
    std::string base_frame = "base_link";
    double map_timeout_s = 2.0;
    double tf_timeout_s = 0.5;
    bool enable_wall_filter = true;
    double wall_thresh = 0.32;
    FillMode wall_fill = FillMode::NEAREST;
    FillMode nan_fill = FillMode::NEAREST;
    double extrapolate_max_s = 0.12;
    double max_z_jump_m = 0.15;
  };

  struct Stats {
    uint64_t map_rx = 0;
    double map_age_s = 1e9;
    double tf_age_s = 1e9;
    double nan_ratio = 1.0;
    std::array<double, 4> foot_center_h{NAN, NAN, NAN, NAN};
    Eigen::Vector3d p_base = Eigen::Vector3d::Zero();
    uint64_t z_spikes = 0;
    uint64_t z_resyncs = 0;
  };

  explicit RosElevationProvider(const Config& cfg, int argc, char** argv)
      : cfg_(cfg),
        rng_(42),
        pose_tracker_(cfg.extrapolate_max_s, cfg.max_z_jump_m, 1.5, 0.50) {
    if (cfg_.mode == "emc" || cfg_.mode == "ros1") {
      ros::init(argc, argv, "wild_real_cpp",
                ros::init_options::NoSigintHandler | ros::init_options::AnonymousName);
      nh_ = std::make_unique<ros::NodeHandle>();
      tf_buf_ = std::make_unique<tf2_ros::Buffer>(ros::Duration(5.0));
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buf_);
      sub_ = nh_->subscribe(cfg_.topic, 1, &RosElevationProvider::on_grid_map, this);
      spinner_ = std::make_unique<ros::AsyncSpinner>(2);
      spinner_->start();
      ros_active_ = true;
      std::printf("[ros_emc] Subscribed %s (layer=%s, base_frame=%s, extrap=%.3fs, max_z_jump=%.2fm)\n",
                  cfg_.topic.c_str(), cfg_.layer.c_str(), cfg_.base_frame.c_str(),
                  cfg_.extrapolate_max_s, cfg_.max_z_jump_m);
      std::fflush(stdout);
    }
  }

  ~RosElevationProvider() {
    close();
  }

  void close() {
    if (ros_active_) {
      ros_active_ = false;
      sub_.shutdown();
      if (spinner_) spinner_->stop();
      if (ros::ok()) ros::shutdown();
    }
  }

  const std::string& mode() const { return cfg_.mode; }

  Stats stats() const {
    std::lock_guard<std::mutex> lk(stat_mtx_);
    Stats s = stats_;
    s.map_age_s = (s.map_rx > 0) ? (mono_now() - last_map_rx_mono_) : 1e9;
    return s;
  }

  std::array<double, kScanDim> sample(
      const std::array<double, 12>& q_sdk,
      const std::array<double, 4>& quat_wxyz) {
    std::array<double, kScanDim> out{};
    if (cfg_.mode == "flat") {
      out.fill(-0.022);
      return out;
    }
    if (cfg_.mode == "blind") {
      std::normal_distribution<double> nd(0.0, 0.25);
      for (double& v : out) v = std::max(-0.5, std::min(0.5, nd(rng_)));
      return out;
    }

    std::shared_ptr<const ElevationGrid> grid;
    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      grid = latest_grid_;
    }

    double now_m = mono_now();
    if (!grid || (now_m - grid->rx_mono) > cfg_.map_timeout_s) {
      if (now_m - last_warn_ > 2.0) {
        double age = grid ? (now_m - grid->rx_mono) : 1e9;
        std::printf("[ros_emc] map stale/missing (age=%.2fs > %.2fs) -> blind GRU fallback\n",
                    age, cfg_.map_timeout_s);
        std::fflush(stdout);
        last_warn_ = now_m;
      }
      std::normal_distribution<double> nd(0.0, 0.25);
      for (double& v : out) v = std::max(-0.5, std::min(0.5, nd(rng_)));
      return out;
    }

    std::string mframe = cfg_.map_frame.empty() ? grid->frame_id : cfg_.map_frame;
    while (!mframe.empty() && mframe.front() == '/') mframe.erase(mframe.begin());

    Eigen::Vector3d p_raw = Eigen::Vector3d::Zero();
    std::array<double, 4> q_raw = {1.0, 0.0, 0.0, 0.0};
    double tf_stamp = 0.0;
    double now_ros = ros::Time::now().toSec();
    bool got_tf = false;

    if (!mframe.empty() && mframe != cfg_.base_frame) {
      try {
        auto tr = tf_buf_->lookupTransform(mframe, cfg_.base_frame, ros::Time(0), ros::Duration(0.005));
        p_raw = Eigen::Vector3d(tr.transform.translation.x,
                                tr.transform.translation.y,
                                tr.transform.translation.z);
        q_raw = {tr.transform.rotation.w, tr.transform.rotation.x,
                 tr.transform.rotation.y, tr.transform.rotation.z};
        tf_stamp = tr.header.stamp.toSec();
        got_tf = true;
      } catch (const std::exception&) {
        got_tf = false;
      }
    } else {
      got_tf = true;
      tf_stamp = now_ros;
    }

    if (!got_tf || (tf_stamp > 0.0 && (now_ros - tf_stamp) > cfg_.tf_timeout_s)) {
      if (now_m - last_warn_ > 2.0) {
        std::printf("[ros_emc] TF %s->%s missing/stale (age=%.2fs) -> blind GRU fallback\n",
                    mframe.c_str(), cfg_.base_frame.c_str(),
                    got_tf ? (now_ros - tf_stamp) : 1e9);
        std::fflush(stdout);
        last_warn_ = now_m;
      }
      std::normal_distribution<double> nd(0.0, 0.25);
      for (double& v : out) v = std::max(-0.5, std::min(0.5, nd(rng_)));
      return out;
    }

    PoseTracker::Output po;
    {
      std::lock_guard<std::mutex> lk(pose_mtx_);
      po = pose_tracker_.update(p_raw, q_raw, tf_stamp, now_ros);
    }

    if (po.z_spike_rejected && (now_m - last_z_warn_ > 0.5)) {
      std::printf("[pose_guard] REJECTED Z spike: raw_z=%.3f held_z=%.3f (dz=%.3fm)\n",
                  p_raw.z(), po.p_base.z(), p_raw.z() - po.p_base.z());
      std::fflush(stdout);
      last_z_warn_ = now_m;
    } else if (po.z_resynced) {
      std::printf("[pose_guard] Persistent Z shift confirmed -> resynced z=%.3f\n", po.p_base.z());
      std::fflush(stdout);
    }

    auto res = sample_feet_from_grid(
        *grid, po.p_base, po.q_base, q_sdk, rng_, 0.25,
        cfg_.enable_wall_filter, cfg_.wall_thresh, cfg_.wall_fill, cfg_.nan_fill);

    {
      std::lock_guard<std::mutex> lk(stat_mtx_);
      stats_.tf_age_s = po.tf_age_s;
      stats_.nan_ratio = res.nan_ratio;
      stats_.foot_center_h = res.foot_center_h;
      stats_.p_base = po.p_base;
      if (po.z_spike_rejected) stats_.z_spikes++;
      if (po.z_resynced) stats_.z_resyncs++;
    }
    return res.scans;
  }

 private:
  void on_grid_map(const grid_map_msgs::GridMap::ConstPtr& msg) {
    int chosen_idx = -1;
    const std::array<std::string, 5> cands = {
        cfg_.layer, "inpaint", "elevation_inpainted", "elevation", "smooth"};
    for (const auto& cand : cands) {
      if (cand.empty()) continue;
      for (size_t i = 0; i < msg->layers.size(); ++i) {
        if (msg->layers[i] == cand) { chosen_idx = static_cast<int>(i); break; }
      }
      if (chosen_idx >= 0) break;
    }
    if (chosen_idx < 0) {
      if (msg->layers.empty()) return;
      chosen_idx = 0;
    }
    const auto& arr = msg->data[chosen_idx];
    if (arr.layout.dim.size() < 2) return;
    int d0_sz = static_cast<int>(arr.layout.dim[0].size);
    int d1_sz = static_cast<int>(arr.layout.dim[1].size);
    if (static_cast<size_t>(d0_sz) * d1_sz != arr.data.size() || d0_sz <= 0 || d1_sz <= 0) return;

    auto g = std::make_shared<ElevationGrid>();
    unpack_grid_map_array(
        arr.data.data(), arr.layout.dim[0].label, d0_sz, d1_sz,
        static_cast<int>(msg->outer_start_index), static_cast<int>(msg->inner_start_index),
        g->data, g->nrows, g->ncols);
    g->resolution = msg->info.resolution;
    g->center_x = msg->info.pose.position.x;
    g->center_y = msg->info.pose.position.y;
    const auto& o = msg->info.pose.orientation;
    g->map_yaw = std::atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z));
    g->frame_id = msg->info.header.frame_id;
    g->rx_mono = mono_now();

    {
      std::lock_guard<std::mutex> lk(map_mtx_);
      latest_grid_ = g;
    }
    {
      std::lock_guard<std::mutex> lk(stat_mtx_);
      stats_.map_rx++;
      last_map_rx_mono_ = g->rx_mono;
    }
  }

  Config cfg_;
  std::mt19937_64 rng_;
  PoseTracker pose_tracker_;

  bool ros_active_ = false;
  std::unique_ptr<ros::NodeHandle> nh_;
  std::unique_ptr<tf2_ros::Buffer> tf_buf_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  ros::Subscriber sub_;
  std::unique_ptr<ros::AsyncSpinner> spinner_;

  mutable std::mutex map_mtx_;
  std::shared_ptr<const ElevationGrid> latest_grid_;

  std::mutex pose_mtx_;
  mutable std::mutex stat_mtx_;
  Stats stats_;
  double last_map_rx_mono_ = -1e9;
  double last_warn_ = 0.0;
  double last_z_warn_ = 0.0;
};

// Unitree SDK2 C++ DDS Backend
class UnitreeDdsBackend {
 public:
  UnitreeDdsBackend(int domain, const std::string& iface, bool real_mode)
      : real_mode_(real_mode) {
    unitree::robot::ChannelFactory::Instance()->Init(domain, iface);

    if (real_mode_) {
      std::printf("[real] Initializing DDS domain=%d iface=%s -> RecoveryStand\n", domain, iface.c_str());
      std::fflush(stdout);
      unitree::robot::go2::SportClient sport;
      sport.SetTimeout(5.0f);
      sport.Init();
      sport.RecoveryStand();
      std::this_thread::sleep_for(std::chrono::seconds(5));
    }

    init_low_cmd();
    pub_ = std::make_shared<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_>>("rt/lowcmd");
    pub_->InitChannel();
    sub_ = std::make_shared<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_>>("rt/lowstate");
    sub_->InitChannel(std::bind(&UnitreeDdsBackend::on_low_state, this, std::placeholders::_1), 1);
  }

  bool wait_for_state(double timeout_s) {
    double t0 = mono_now();
    while (mono_now() - t0 < timeout_s) {
      {
        std::lock_guard<std::mutex> lk(mtx_);
        if (has_state_) return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  }

  bool release_sport_mode() {
    unitree::robot::b2::MotionSwitcherClient msc;
    msc.SetTimeout(5.0f);
    msc.Init();
    for (int i = 0; i < 20; ++i) {
      std::string form, name;
      int32_t code = msc.CheckMode(form, name);
      if (code == 0 && name.empty()) return true;
      msc.ReleaseMode();
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    return false;
  }

  bool get_state(RobotState& out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!has_state_) return false;
    out = state_;
    return true;
  }

  void send(
      const std::array<double, 12>& q,
      const std::array<double, 12>& dq,
      const std::array<double, 12>& kp,
      const std::array<double, 12>& kd) {
    for (int i = 0; i < 12; ++i) {
      cmd_.motor_cmd()[i].mode() = 0x01;
      cmd_.motor_cmd()[i].q() = static_cast<float>(q[i]);
      cmd_.motor_cmd()[i].dq() = static_cast<float>(dq[i]);
      cmd_.motor_cmd()[i].kp() = static_cast<float>(kp[i]);
      cmd_.motor_cmd()[i].kd() = static_cast<float>(kd[i]);
      cmd_.motor_cmd()[i].tau() = 0.0f;
    }
    cmd_.crc() = crc32_core(
        reinterpret_cast<const uint32_t*>(&cmd_),
        (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);
    pub_->Write(cmd_);
  }

 private:
  void init_low_cmd() {
    cmd_.head()[0] = 0xFE;
    cmd_.head()[1] = 0xEF;
    cmd_.level_flag() = 0xFF;
    cmd_.gpio() = 0;
    for (int i = 0; i < 20; ++i) {
      cmd_.motor_cmd()[i].mode() = 0x01;
      cmd_.motor_cmd()[i].q() = 2.146e9f;
      cmd_.motor_cmd()[i].dq() = 16000.0f;
      cmd_.motor_cmd()[i].kp() = 0.0f;
      cmd_.motor_cmd()[i].kd() = 0.0f;
      cmd_.motor_cmd()[i].tau() = 0.0f;
    }
  }

  void on_low_state(const void* msg_ptr) {
    const auto& m = *static_cast<const unitree_go::msg::dds_::LowState_*>(msg_ptr);
    RobotState s;
    s.stamp = mono_now();
    for (int i = 0; i < 12; ++i) {
      s.q[i] = m.motor_state()[i].q();
      s.dq[i] = m.motor_state()[i].dq();
      s.tau_est[i] = m.motor_state()[i].tau_est();
      s.temperature[i] = static_cast<double>(m.motor_state()[i].temperature());
    }
    for (int i = 0; i < 4; ++i) {
      s.quat[i] = m.imu_state().quaternion()[i];
      s.foot_force[i] = static_cast<double>(m.foot_force()[i]);
    }
    for (int i = 0; i < 3; ++i) {
      s.gyro[i] = m.imu_state().gyroscope()[i];
      s.acc[i] = m.imu_state().accelerometer()[i];
    }
    s.wireless_remote = m.wireless_remote();
    s.has_remote = true;

    std::lock_guard<std::mutex> lk(mtx_);
    state_ = s;
    has_state_ = true;
  }

  bool real_mode_;
  unitree_go::msg::dds_::LowCmd_ cmd_{};
  std::shared_ptr<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_>> pub_;
  std::shared_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_>> sub_;
  mutable std::mutex mtx_;
  RobotState state_;
  bool has_state_ = false;
};

struct CliArgs {
  std::string backend = "real";
  std::string iface = "";
  int domain = -1;
  std::string policy_path = "";
  std::string policy_mode = "auto";
  std::string scan_mode = "emc";
  std::string wall_filter = "nearest";
  double wall_thresh = 0.32;
  std::string nan_fill = "nearest";
  double lift_height = 0.16;
  bool always_step = true;
  std::string elevation_topic = "/perception/elevation_map";
  std::string elevation_layer = "elevation";
  std::string map_frame = "";
  std::string base_frame = "base_link";
  double extrapolate_max_s = 0.12;
  double max_z_jump = 0.15;
  bool use_remote = false;
  bool has_fixed_cmd = false;
  std::array<double, 3> fixed_cmd{0.0, 0.0, 0.0};
  double max_vx = -1, max_vy = -1, max_wz = -1;
  double floor_vx = -1, floor_vy = -1, floor_wz = -1;
  double kp_override = -1, kd_override = -1;
  double max_tilt = 0.75;
  bool auto_policy = false;
  bool dry_run = false;
  double duration = 0.0;
  std::string config_dir = "config";
  std::string log_dir = "logs";
};

FillMode parse_fill_mode(const std::string& s) {
  if (s == "zero") return FillMode::ZERO;
  if (s == "noise") return FillMode::NOISE;
  return FillMode::NEAREST;
}

CliArgs parse_cli(int argc, char** argv) {
  CliArgs a;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--backend") a.backend = need(i);
    else if (k == "--interface") a.iface = need(i);
    else if (k == "--domain") a.domain = std::stoi(need(i));
    else if (k == "--policy") a.policy_path = need(i);
    else if (k == "--policy-mode") a.policy_mode = need(i);
    else if (k == "--scan-mode") a.scan_mode = need(i);
    else if (k == "--wall-filter") a.wall_filter = need(i);
    else if (k == "--wall-thresh") a.wall_thresh = std::stod(need(i));
    else if (k == "--nan-fill") a.nan_fill = need(i);
    else if (k == "--lift-height") a.lift_height = std::stod(need(i));
    else if (k == "--always-step") a.always_step = true;
    else if (k == "--no-always-step") a.always_step = false;
    else if (k == "--elevation-topic") a.elevation_topic = need(i);
    else if (k == "--elevation-layer") a.elevation_layer = need(i);
    else if (k == "--map-frame") a.map_frame = need(i);
    else if (k == "--base-frame") a.base_frame = need(i);
    else if (k == "--extrapolate-max-s") a.extrapolate_max_s = std::stod(need(i));
    else if (k == "--max-z-jump") a.max_z_jump = std::stod(need(i));
    else if (k == "--remote") a.use_remote = true;
    else if (k == "--auto-policy") a.auto_policy = true;
    else if (k == "--dry-run") a.dry_run = true;
    else if (k == "--duration") a.duration = std::stod(need(i));
    else if (k == "--max-vx") a.max_vx = std::stod(need(i));
    else if (k == "--max-vy") a.max_vy = std::stod(need(i));
    else if (k == "--max-wz") a.max_wz = std::stod(need(i));
    else if (k == "--floor-vx") a.floor_vx = std::stod(need(i));
    else if (k == "--floor-vy") a.floor_vy = std::stod(need(i));
    else if (k == "--floor-wz") a.floor_wz = std::stod(need(i));
    else if (k == "--kp") a.kp_override = std::stod(need(i));
    else if (k == "--kd") a.kd_override = std::stod(need(i));
    else if (k == "--max-tilt") a.max_tilt = std::stod(need(i));
    else if (k == "--config-dir") a.config_dir = need(i);
    else if (k == "--log-dir") a.log_dir = need(i);
    else if (k == "--cmd") {
      std::string v = need(i);
      std::sscanf(v.c_str(), "%lf,%lf,%lf", &a.fixed_cmd[0], &a.fixed_cmd[1], &a.fixed_cmd[2]);
      a.has_fixed_cmd = true;
    } else if (k == "-h" || k == "--help") {
      std::cout << "Usage: wild_real_cpp --policy <onnx> [--backend real|sim] [--interface eth0]\n"
                << "  [--scan-mode emc|flat|blind] [--elevation-topic /perception/elevation_map]\n"
                << "  [--elevation-layer elevation] [--base-frame base_link]\n"
                << "  [--wall-thresh 0.32] [--lift-height 0.16] [--max-z-jump 0.15]\n"
                << "  [--max-vx 0.5] [--max-vy 0.25] [--max-wz 0.8] [--remote] [--duration 0]\n";
      std::exit(0);
    }
  }
  if (a.policy_path.empty()) throw std::runtime_error("--policy <onnx_path> is required");
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  CliArgs args;
  try {
    args = parse_cli(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[wild_cpp] CLI error: " << e.what() << "\n";
    return 1;
  }

  // Auto-fallback to ../config if invoked from build/ directory
  {
    struct stat st_buf{};
    if (args.config_dir == "config" && stat("config/robot.yaml", &st_buf) != 0 &&
        stat("../config/robot.yaml", &st_buf) == 0) {
      args.config_dir = "../config";
    }
  }
  YAML::Node robot_cfg = YAML::LoadFile(args.config_dir + "/robot.yaml");
  YAML::Node controller_cfg = YAML::LoadFile(args.config_dir + "/controller.yaml");
  YAML::Node policy_cfg = YAML::LoadFile(args.config_dir + "/policy.yaml");

  std::array<double, 12> nominal_sdk{}, nominal_policy{}, lower_b{}, upper_b{};
  std::array<double, 12> kp_stand{}, kd_stand{}, kp_policy{}, kd_policy{}, kd_damp{};
  std::array<int, 12> joint_map{};

  double margin = controller_cfg["safety"]["joint_margin_rad"].as<double>(0.10);
  auto jnames = robot_cfg["joint_names"].as<std::vector<std::string>>();
  auto lim_hip = robot_cfg["joint_limits"]["hip"].as<std::vector<double>>();
  auto lim_th  = robot_cfg["joint_limits"]["thigh"].as<std::vector<double>>();
  auto lim_rth = robot_cfg["joint_limits"]["rear_thigh"].as<std::vector<double>>();
  auto lim_cf  = robot_cfg["joint_limits"]["calf"].as<std::vector<double>>();

  double pol_kp = (args.kp_override >= 0.0) ? args.kp_override : policy_cfg["gains"]["policy"]["kp"].as<double>();
  double pol_kd = (args.kd_override >= 0.0) ? args.kd_override : policy_cfg["gains"]["policy"]["kd"].as<double>();
  double damp_kd = robot_cfg["gains"]["damp"]["kd"].as<double>();

  for (int i = 0; i < 12; ++i) {
    nominal_sdk[i] = robot_cfg["nominal_joint_pos"][i].as<double>();
    nominal_policy[i] = policy_cfg["default_joint_pos_policy"][i].as<double>();
    joint_map[i] = policy_cfg["joint_ids_map"][i].as<int>();
    kp_stand[i] = robot_cfg["gains"]["stand"]["kp_per_joint"][i].as<double>();
    kd_stand[i] = robot_cfg["gains"]["stand"]["kd_per_joint"][i].as<double>();
    kp_policy[i] = pol_kp;
    kd_policy[i] = pol_kd;
    kd_damp[i] = damp_kd;

    const std::string& nm = jnames[i];
    if (nm.find("hip_joint") != std::string::npos) {
      lower_b[i] = lim_hip[0] + margin; upper_b[i] = lim_hip[1] - margin;
    } else if (nm.find("thigh_joint") != std::string::npos) {
      const auto& lt = (nm[0] == 'R') ? lim_rth : lim_th;
      lower_b[i] = lt[0] + margin; upper_b[i] = lt[1] - margin;
    } else {
      lower_b[i] = lim_cf[0] + margin; upper_b[i] = lim_cf[1] - margin;
    }
  }

  const int ctrl_hz = controller_cfg["control"]["frequency_hz"].as<int>(500);
  const int log_hz = controller_cfg["control"]["log_frequency_hz"].as<int>(100);
  const double period = 1.0 / static_cast<double>(ctrl_hz);
  const double policy_dt = policy_cfg["step_dt"].as<double>(0.02);
  const double action_scale = policy_cfg["action"]["scale"].as<double>(0.25);
  const double state_timeout = controller_cfg["control"]["state_timeout_s"].as<double>(0.10);
  const double stand_duration = controller_cfg["control"]["stand_duration_s"].as<double>(2.0);
  const double policy_blend = controller_cfg["control"]["policy_blend_s"].as<double>(0.5);
  const double slew_rate = controller_cfg["control"]["command_slew_rate"].as<double>(1.0);

  SafetyConfig scfg;
  scfg.max_roll_rad = args.max_tilt;
  scfg.max_pitch_rad = args.max_tilt;
  scfg.max_motor_temperature_c = controller_cfg["safety"]["max_motor_temperature_c"].as<double>(85.0);
  scfg.max_joint_error_rad = controller_cfg["safety"]["max_joint_error_rad"].as<double>(0.8);
  scfg.joint_error_time_s = controller_cfg["safety"]["joint_error_time_s"].as<double>(0.20);
  scfg.joint_margin_rad = margin;

  auto dds_node = controller_cfg["dds"][args.backend];
  int domain = (args.domain >= 0) ? args.domain : dds_node["domain_id"].as<int>(0);
  std::string iface = !args.iface.empty() ? args.iface : dds_node["interface"].as<std::string>("eth0");

  // 1) Init ROS1 direct elevation subscriber (before DDS RecoveryStand so map is warm)
  RosElevationProvider::Config rcfg;
  rcfg.mode = args.scan_mode;
  rcfg.topic = args.elevation_topic;
  rcfg.layer = args.elevation_layer;
  rcfg.map_frame = args.map_frame;
  rcfg.base_frame = args.base_frame;
  rcfg.enable_wall_filter = (args.wall_filter != "off");
  rcfg.wall_thresh = args.wall_thresh;
  rcfg.wall_fill = (args.wall_filter == "off") ? FillMode::NEAREST : parse_fill_mode(args.wall_filter);
  rcfg.nan_fill = parse_fill_mode(args.nan_fill);
  rcfg.extrapolate_max_s = args.extrapolate_max_s;
  rcfg.max_z_jump_m = args.max_z_jump;
  RosElevationProvider scan_provider(rcfg, argc, argv);

  // 2) Init ONNX policy & decoder
  WildRecurrentOnnxPolicy policy(args.policy_path, args.policy_mode);
  std::unique_ptr<WildMikiPaperActionDecoder> ftg_decoder;
  if (policy.policy_mode() == "miki_paper") {
    ftg_decoder = std::make_unique<WildMikiPaperActionDecoder>(
        policy_dt, 1.6, 0.30, args.lift_height, -0.31, 0.25, 0.06, 0.08, args.always_step);
  }
  WildObsBuilder obs_builder(nominal_policy, joint_map, policy.act_dim(), ftg_decoder.get());

  // 3) Init remote parser
  std::unique_ptr<UnitreeRemoteParser> remote;
  if (args.use_remote) {
    auto cc = policy_cfg["command"];
    double mvx = (args.max_vx >= 0) ? args.max_vx : cc["max_vx"].as<double>(0.8);
    double mvy = (args.max_vy >= 0) ? args.max_vy : cc["max_vy"].as<double>(0.35);
    double mwz = (args.max_wz >= 0) ? args.max_wz : cc["max_wz"].as<double>(1.0);
    double fvx = (args.floor_vx >= 0) ? args.floor_vx : cc["floor_vx"].as<double>(0.0);
    double fvy = (args.floor_vy >= 0) ? args.floor_vy : cc["floor_vy"].as<double>(0.0);
    double fwz = (args.floor_wz >= 0) ? args.floor_wz : cc["floor_wz"].as<double>(0.0);
    remote = std::make_unique<UnitreeRemoteParser>(mvx, mvy, mwz, 0.08, fvx, fvy, fwz);
    std::printf("[remote] stick map: vx %.2f-%.2f  vy %.2f-%.2f  wz %.2f-%.2f\n",
                remote->floor_vx(), remote->max_vx(),
                remote->floor_vy(), remote->max_vy(),
                remote->floor_wz(), remote->max_wz());
  }

  // 4) Init Unitree SDK2 DDS backend (skip RecoveryStand in --dry-run)
  UnitreeDdsBackend backend(domain, iface, args.backend == "real" && !args.dry_run);
  if (!backend.wait_for_state(5.0)) {
    std::cerr << "[wild_cpp] ERROR: No LowState received! Check interface/Go2 power.\n";
    return 1;
  }

  std::mutex req_mtx, pol_mtx;
  std::atomic<bool> running{true};
  Mode requested_mode = Mode::STAND;
  bool policy_active = false;
  bool policy_reset_req = false;
  std::array<double, 3> shared_cmd{0.0, 0.0, 0.0};
  std::array<double, 12> policy_target_sdk = nominal_sdk;
  double last_infer_ms = 0.0;
  double max_infer_ms = 0.0;
  std::vector<double> infer_ms_hist;
  infer_ms_hist.reserve(20000);

  auto request_mode = [&](Mode m) {
    std::lock_guard<std::mutex> lk(req_mtx);
    requested_mode = m;
  };

  auto policy_scan_ready = [&](const RobotState& st, std::string& info) -> bool {
    if (scan_provider.mode() == "flat" || scan_provider.mode() == "blind") {
      info = scan_provider.mode();
      return true;
    }
    auto scans = scan_provider.sample(st.q, st.quat);
    auto ss = scan_provider.stats();
    if (ss.map_age_s > 2.0) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "EMC map stale (%.2fs > 2.0s)", ss.map_age_s);
      info = buf;
      return false;
    }
    if (ss.tf_age_s > 0.5) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "TF stale (%.2fs > 0.5s)", ss.tf_age_s);
      info = buf;
      return false;
    }
    if (ss.nan_ratio > 0.45) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "EMC scan too many NaNs (nan=%.0f%%)", ss.nan_ratio * 100.0);
      info = buf;
      return false;
    }
    int finite_cnt = 0;
    bool bad = false;
    for (int i = 0; i < 4; ++i) {
      if (std::isfinite(ss.foot_center_h[i])) {
        finite_cnt++;
        if (ss.foot_center_h[i] > 0.04 || ss.foot_center_h[i] < -0.07) bad = true;
      }
    }
    auto sorted_sc = scans;
    std::sort(sorted_sc.begin(), sorted_sc.end());
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "fh=[%.3f, %.3f, %.3f, %.3f] nan=%.0f%% scan=[%+.2f,%+.2f,%+.2f] tf_age=%.0fms",
                  ss.foot_center_h[0], ss.foot_center_h[1], ss.foot_center_h[2], ss.foot_center_h[3],
                  ss.nan_ratio * 100.0, sorted_sc.front(), sorted_sc[kScanDim / 2], sorted_sc.back(),
                  ss.tf_age_s * 1000.0);
    info = buf;
    if (finite_cnt < 4) { info += " (missing foot cells)"; return false; }
    if (bad) { info += " outside [-0.07, +0.04]"; return false; }
    return true;
  };

  // Thread 2: Dedicated 50 Hz Policy Inference Thread
  std::thread policy_thread([&]() {
    double next_t = mono_now();
    while (running.load(std::memory_order_relaxed) && !g_sigint_requested.load(std::memory_order_relaxed)) {
      bool active = false, need_reset = false;
      std::array<double, 3> cmd_vel{};
      {
        std::lock_guard<std::mutex> lk(pol_mtx);
        active = policy_active;
        need_reset = policy_reset_req;
        if (need_reset) policy_reset_req = false;
        cmd_vel = shared_cmd;
      }
      if (need_reset) {
        policy.reset();
        obs_builder.reset();
      }
      if (active) {
        RobotState st;
        if (backend.get_state(st)) {
          double t0 = mono_now();
          auto scans = scan_provider.sample(st.q, st.quat);
          auto obs = obs_builder.build(st, cmd_vel, scans);
          auto act = policy.act(obs);
          obs_builder.set_last_action(act);

          std::array<double, 12> q_des_sdk{};
          if (ftg_decoder) {
            q_des_sdk = ftg_decoder->decode(act, cmd_vel);
          } else {
            for (int i = 0; i < 12; ++i) {
              q_des_sdk[joint_map[i]] = nominal_policy[i] + action_scale * act[i];
            }
          }
          for (int i = 0; i < 12; ++i) {
            q_des_sdk[i] = std::max(lower_b[i], std::min(upper_b[i], q_des_sdk[i]));
          }
          double inf_ms = (mono_now() - t0) * 1000.0;
          {
            std::lock_guard<std::mutex> lk(pol_mtx);
            policy_target_sdk = q_des_sdk;
            last_infer_ms = inf_ms;
            if (inf_ms > max_infer_ms) max_infer_ms = inf_ms;
            infer_ms_hist.push_back(inf_ms);
          }
        }
      }
      next_t += policy_dt;
      double now = mono_now();
      if (next_t > now) {
        sleep_until_mono(next_t);
      } else {
        next_t = now;
      }
    }
  });

  // Handover thread (Sport -> LowCmd; disabled in --dry-run)
  std::thread handover_thread;
  if (args.dry_run) {
    std::printf("[dry_run] Read-only live diagnostic mode: NO motor commands will be sent!\n");
    std::fflush(stdout);
    handover_thread = std::thread([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(600));
      request_mode(Mode::POLICY);
    });
  } else if (args.backend == "real") {
    handover_thread = std::thread([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      bool ok = backend.release_sport_mode();
      std::printf("[real] Sport mode released: %s\n", ok ? "True" : "False");
      std::fflush(stdout);
      if (!ok) {
        request_mode(Mode::ESTOP);
        return;
      }
      std::printf("[real] Holding STAND. Press Start on remote (or 'p'+Enter) to enter POLICY!\n");
      std::fflush(stdout);
      if (args.auto_policy) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        request_mode(Mode::POLICY);
      }
    });
  } else if (args.auto_policy) {
    handover_thread = std::thread([&]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(2200));
      request_mode(Mode::POLICY);
    });
  }

  // Non-blocking keyboard thread (when interactive TTY)
  std::thread kb_thread;
  if (isatty(STDIN_FILENO)) {
    kb_thread = std::thread([&]() {
      while (running.load(std::memory_order_relaxed) && !g_sigint_requested.load(std::memory_order_relaxed)) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(STDIN_FILENO, &fds);
        struct timeval tv{0, 100000};
        int rv = select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv);
        if (rv > 0 && FD_ISSET(STDIN_FILENO, &fds)) {
          std::string line;
          if (!std::getline(std::cin, line)) break;
          if (line.empty()) continue;
          char c = static_cast<char>(std::tolower(static_cast<unsigned char>(line[0])));
          if (c == 'q') { running.store(false); break; }
          else if (c == 'e') request_mode(Mode::ESTOP);
          else if (c == 'd' || c == 'r') request_mode(Mode::DAMP);
          else if (c == 's') request_mode(Mode::STAND);
          else if (c == 'p') request_mode(Mode::POLICY);
        }
      }
    });
  }

  std::printf("[wild_cpp] mode=%s(%d->%d,clip=%.1f) backend=%s scan=%s wall=%s(th=%.2f) "
              "nan_fill=%s remote=%d kp=%.1f kd=%.1f max_z_jump=%.2f\n",
              policy.policy_mode().c_str(), policy.obs_dim(), policy.act_dim(), policy.clip_actions(),
              args.backend.c_str(), args.scan_mode.c_str(), args.wall_filter.c_str(), args.wall_thresh,
              args.nan_fill.c_str(), args.use_remote ? 1 : 0, pol_kp, pol_kd, args.max_z_jump);
  std::fflush(stdout);

  // Thread 1: 500 Hz Motor Control Loop
  SafetyMonitor safety(scfg);
  RunLogger logger(args.log_dir, log_hz, ctrl_hz);
  Mode cur_mode = Mode::INIT;
  double mode_t0 = 0.0;
  std::array<double, 12> start_q = nominal_sdk;
  std::array<double, 12> target_sdk = nominal_sdk;
  std::array<double, 12> zeros12{};
  std::array<double, 3> cur_cmd{0.0, 0.0, 0.0};
  bool estop_latched = false;
  uint64_t loop_count = 0;
  uint64_t overruns = 0;
  std::vector<double> loop_dt_ms_hist;
  loop_dt_ms_hist.reserve(100000);

  double t_start = mono_now();
  double prev_loop_t = t_start;
  double next_t = t_start;

  while (running.load(std::memory_order_relaxed) && !g_sigint_requested.load(std::memory_order_relaxed)) {
    Mode req;
    {
      std::lock_guard<std::mutex> lk(req_mtx);
      req = requested_mode;
    }

    double now = mono_now();
    double actual_dt = now - prev_loop_t;
    prev_loop_t = now;
    if (loop_count > 0) loop_dt_ms_hist.push_back(actual_dt * 1000.0);

    if (args.duration > 0.0 && (now - t_start) >= args.duration) break;

    RobotState st;
    if (!backend.get_state(st) || (now - st.stamp) > state_timeout) {
      estop_latched = true;
      cur_mode = Mode::ESTOP;
      {
        std::lock_guard<std::mutex> lk(pol_mtx);
        policy_active = false;
      }
      if (!args.dry_run) backend.send(zeros12, zeros12, zeros12, kd_damp);
      next_t = mono_now() + period;
      sleep_until_mono(next_t);
      continue;
    }

    std::array<double, 3> target_cmd = args.has_fixed_cmd ? args.fixed_cmd : std::array<double, 3>{0.0, 0.0, 0.0};
    if (remote && st.has_remote) {
      std::array<double, 3> rem_vel{};
      std::string rem_evt = remote->parse(st.wireless_remote, rem_vel);
      if (!args.has_fixed_cmd) target_cmd = rem_vel;
      if (!rem_evt.empty()) {
        std::printf("[remote] event -> %s\n", rem_evt.c_str());
        std::fflush(stdout);
        if (rem_evt == "estop") { estop_latched = true; req = Mode::ESTOP; }
        else if (rem_evt == "damp") req = Mode::DAMP;
        else if (rem_evt == "policy") req = Mode::POLICY;
        else if (rem_evt == "stand") req = Mode::STAND;
        request_mode(req);
      }
    }

    if (!args.dry_run && (cur_mode == Mode::STAND || cur_mode == Mode::POLICY)) {
      std::string reasons;
      if (safety.check(now, st, target_sdk, cur_mode, state_timeout, cur_mode == Mode::POLICY, reasons)) {
        std::printf("[safety] TRIPPED: [%s] -> ESTOP\n", reasons.c_str());
        std::fflush(stdout);
        estop_latched = true;
      }
    }

    if (req == Mode::DAMP) {
      if (estop_latched) {
        std::printf("[mode] estop latch cleared by damp\n");
        std::fflush(stdout);
      }
      estop_latched = false;
      safety.reset();
    }

    Mode desired = estop_latched ? Mode::ESTOP : req;
    if (desired == Mode::POLICY && cur_mode != Mode::POLICY) {
      std::string info;
      if (!policy_scan_ready(st, info)) {
        std::printf("[policy] BLOCKED: %s; stay %s\n", info.c_str(), mode_name(cur_mode));
        std::fflush(stdout);
        if (!args.dry_run) {
          request_mode(cur_mode);
          desired = cur_mode;
        }
      } else {
        std::printf("[policy] preflight OK: %s\n", info.c_str());
        std::fflush(stdout);
      }
    }

    if (desired != cur_mode) {
      cur_mode = desired;
      mode_t0 = now;
      start_q = st.q;
      {
        std::lock_guard<std::mutex> lk(pol_mtx);
        if (cur_mode == Mode::POLICY) {
          policy_target_sdk = st.q;
          policy_reset_req = true;
          policy_active = true;
          cur_cmd = {0.0, 0.0, 0.0};
          shared_cmd = {0.0, 0.0, 0.0};
        } else {
          policy_active = false;
        }
      }
      std::printf("[mode] -> %s\n", mode_name(cur_mode));
      std::fflush(stdout);
    }

    std::array<double, 12> q_cmd = st.q;
    std::array<double, 12> kp = zeros12;
    std::array<double, 12> kd = kd_damp;
    double inf_ms = 0.0;

    if (cur_mode == Mode::STAND) {
      double alpha = std::min(1.0, (now - mode_t0) / std::max(stand_duration, 1e-3));
      for (int i = 0; i < 12; ++i) q_cmd[i] = (1.0 - alpha) * start_q[i] + alpha * nominal_sdk[i];
      kp = kp_stand;
      kd = kd_stand;
    } else if (cur_mode == Mode::POLICY) {
      slew_command(cur_cmd, target_cmd, period, slew_rate);
      std::array<double, 12> pol_tgt;
      {
        std::lock_guard<std::mutex> lk(pol_mtx);
        shared_cmd = cur_cmd;
        pol_tgt = policy_target_sdk;
        inf_ms = last_infer_ms;
      }
      double blend = std::min(1.0, (now - mode_t0) / std::max(policy_blend, 1e-3));
      for (int i = 0; i < 12; ++i) {
        q_cmd[i] = (1.0 - blend) * start_q[i] + blend * pol_tgt[i];
        kp[i] = (1.0 - blend) * kp_stand[i] + blend * kp_policy[i];
        kd[i] = (1.0 - blend) * kd_stand[i] + blend * kd_policy[i];
      }
    }

    target_sdk = q_cmd;
    if (!args.dry_run) backend.send(q_cmd, zeros12, kp, kd);
    auto ss = scan_provider.stats();
    logger.log(now, cur_mode, st, q_cmd, kp, kd, cur_cmd, actual_dt, inf_ms, ss.p_base);

    next_t += period;
    loop_count++;
    double after = mono_now();
    if (next_t > after) {
      sleep_until_mono(next_t);
    } else {
      overruns++;
      next_t = after;
    }
  }

  running.store(false);
  if (!args.dry_run) backend.send(zeros12, zeros12, zeros12, kd_damp);
  if (policy_thread.joinable()) policy_thread.join();
  if (handover_thread.joinable()) handover_thread.join();
  if (kb_thread.joinable()) kb_thread.join();
  scan_provider.close();
  if (!args.dry_run) backend.send(zeros12, zeros12, zeros12, kd_damp);

  std::string log_path = logger.save();
  auto ss = scan_provider.stats();
  double p50_inf = 0, p99_inf = 0;
  if (!infer_ms_hist.empty()) {
    std::sort(infer_ms_hist.begin(), infer_ms_hist.end());
    p50_inf = infer_ms_hist[infer_ms_hist.size() / 2];
    p99_inf = infer_ms_hist[(infer_ms_hist.size() * 99) / 100];
  }
  double p50_dt = 0, p99_dt = 0, max_dt = 0;
  if (!loop_dt_ms_hist.empty()) {
    std::sort(loop_dt_ms_hist.begin(), loop_dt_ms_hist.end());
    p50_dt = loop_dt_ms_hist[loop_dt_ms_hist.size() / 2];
    p99_dt = loop_dt_ms_hist[(loop_dt_ms_hist.size() * 99) / 100];
    max_dt = loop_dt_ms_hist.back();
  }
  std::printf("[wild_cpp] Done. infer_ms p50=%.3f p99=%.3f max=%.3f | "
              "loop_dt_ms p50=%.3f p99=%.3f max=%.3f | loops=%lu overruns=%lu | "
              "z_spikes=%lu z_resyncs=%lu | log=%s\n",
              p50_inf, p99_inf, max_infer_ms,
              p50_dt, p99_dt, max_dt,
              static_cast<unsigned long>(loop_count), static_cast<unsigned long>(overruns),
              static_cast<unsigned long>(ss.z_spikes), static_cast<unsigned long>(ss.z_resyncs),
              log_path.c_str());
  return 0;
}
