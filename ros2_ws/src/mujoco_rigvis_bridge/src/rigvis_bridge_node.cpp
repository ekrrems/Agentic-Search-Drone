// RigVis <-> ROS 2 bridge.
//
// In:  stereo pair (sensor_msgs/Image) + CameraInfo, IMU (sensor_msgs/Imu),
//      optional Gazebo ground-truth pose (geometry_msgs/Pose) for alignment.
// Out: /rigvis/odom, /rigvis/path, /rigvis/ground_truth_path,
//      /rigvis/map_sparse, /rigvis/map_dense (PointCloud2),
//      TF  <parent_frame> -> <map_frame> (static, anchored at RigVis init)
//          <map_frame>    -> <base_frame> (dynamic).
//
// Frames:
//   RigVis world = left optical camera frame at map initialization (z forward).
//   <map_frame>  = body (base_link, FLU, z up) frame at that same moment:
//                  T_map_world = T_body_leftcam.
//
// Pure plumbing: all estimation stays inside RigVis.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/sync_policies/approximate_time.hpp>
#include <message_filters/synchronizer.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "Evaluation.hpp"
#include "StereoFrontend.hpp"
#include "VisualInertialFusion.hpp"
#include "types.hpp"

namespace
{
using Image = sensor_msgs::msg::Image;
using CameraInfo = sensor_msgs::msg::CameraInfo;

Eigen::Isometry3d isometryFromRowMajor(const std::vector<double> & m, const std::string & name)
{
  if (m.size() != 16) {
    throw std::runtime_error(name + " must have 16 values (row-major 4x4)");
  }
  Eigen::Matrix4d matrix;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      matrix(r, c) = m[static_cast<std::size_t>(4 * r + c)];
    }
  }
  Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
  // Re-orthonormalize: YAML values are typed by hand.
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
    matrix.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
  iso.linear() = svd.matrixU() * svd.matrixV().transpose();
  iso.translation() = matrix.block<3, 1>(0, 3);
  return iso;
}

Eigen::Isometry3d isometryFromPose(const geometry_msgs::msg::Pose & p)
{
  Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
  iso.linear() =
    Eigen::Quaterniond(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z)
    .normalized().toRotationMatrix();
  iso.translation() = Eigen::Vector3d(p.position.x, p.position.y, p.position.z);
  return iso;
}

geometry_msgs::msg::Pose poseFromIsometry(const Eigen::Isometry3d & iso)
{
  geometry_msgs::msg::Pose p;
  const Eigen::Quaterniond q(iso.linear());
  p.position.x = iso.translation().x();
  p.position.y = iso.translation().y();
  p.position.z = iso.translation().z();
  p.orientation.x = q.x();
  p.orientation.y = q.y();
  p.orientation.z = q.z();
  p.orientation.w = q.w();
  return p;
}

geometry_msgs::msg::TransformStamped transformFromIsometry(
  const Eigen::Isometry3d & iso, const std::string & parent, const std::string & child,
  const builtin_interfaces::msg::Time & stamp)
{
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = stamp;
  t.header.frame_id = parent;
  t.child_frame_id = child;
  const auto p = poseFromIsometry(iso);
  t.transform.translation.x = p.position.x;
  t.transform.translation.y = p.position.y;
  t.transform.translation.z = p.position.z;
  t.transform.rotation = p.orientation;
  return t;
}

RigVis::CameraCalibration calibrationFromInfo(const CameraInfo & info)
{
  RigVis::CameraCalibration c;
  c.width = static_cast<int>(info.width);
  c.height = static_cast<int>(info.height);
  // Prefer the rectified projection P; fall back to K.
  const bool hasP = info.p[0] > 0.0;
  c.fx = hasP ? info.p[0] : info.k[0];
  c.fy = hasP ? info.p[5] : info.k[4];
  c.cx = hasP ? info.p[2] : info.k[2];
  c.cy = hasP ? info.p[6] : info.k[5];
  c.distortion.assign(info.d.begin(), info.d.end());
  bool zeroDistortion = true;
  for (double d : info.d) {zeroDistortion = zeroDistortion && std::abs(d) < 1e-12;}
  c.is_rectified = zeroDistortion;
  return c;
}

struct StereoInput
{
  double timestamp_s = 0.0;
  builtin_interfaces::msg::Time stamp;
  cv::Mat left;
  cv::Mat right;
  cv::Mat color;   // BGR left image, only for coloring the dense map (empty if dense_color is off)
};

}  // namespace

class RigVisBridgeNode final : public rclcpp::Node
{
public:
	using StereoPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

	RigVisBridgeNode()
	: Node("rigvis_bridge")
	{
	leftImageTopic_ = declare_parameter<std::string>(
		"left_image_topic", "/drone/camera/stereo_left/image_raw");
	rightImageTopic_ = declare_parameter<std::string>(
		"right_image_topic", "/drone/camera/stereo_right/image_raw");
	leftInfoTopic_ = declare_parameter<std::string>(
		"left_info_topic", "/drone/camera/stereo_left/camera_info");
	rightInfoTopic_ = declare_parameter<std::string>(
		"right_info_topic", "/drone/camera/stereo_right/camera_info");
	imuTopic_ = declare_parameter<std::string>("imu_topic", "/drone/imu");
	groundTruthTopic_ = declare_parameter<std::string>(
		"ground_truth_pose_topic", "/drone/gazebo/pose");

	parentFrame_ = declare_parameter<std::string>("parent_frame", "odom");
	mapFrame_ = declare_parameter<std::string>("map_frame", "rigvis_map");
	baseFrame_ = declare_parameter<std::string>("base_frame", "rigvis_base_link");

	// p_body = body_T_cam * p_cam (camera = optical frame: x right, y down, z forward).
	// Defaults: mapping_camera_drone, stereo_left at (0.10, 0.08, 0.10), right at y = -0.08.
	bodyFromLeft_ = isometryFromRowMajor(
		declare_parameter<std::vector<double>>(
		"body_T_left_camera",
		{0.0, 0.0, 1.0, 0.10, -1.0, 0.0, 0.0, 0.08, 0.0, -1.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0}),
		"body_T_left_camera");
	bodyFromRight_ = isometryFromRowMajor(
		declare_parameter<std::vector<double>>(
		"body_T_right_camera",
		{0.0, 0.0, 1.0, 0.10, -1.0, 0.0, 0.0, -0.08, 0.0, -1.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0}),
		"body_T_right_camera");

	useImu_ = declare_parameter<bool>("use_imu", true);
	// IMU-predicted motion as the frontend's prediction (instead of constant velocity), and a
	// gate that rejects PnP poses far from it (wrong solutions on nearly blank views).
	imuMotionPrior_ = declare_parameter<bool>("imu_motion_prior", true);
	priorGateTranslation_m_ = declare_parameter<double>("prior_gate_translation_m", 0.20);
	priorGateRotation_deg_ = declare_parameter<double>("prior_gate_rotation_deg", 6.0);
	// Loop closure limits for a house (RigVis defaults are for KITTI: 50 m search, no limit).
	loopMaxCorrection_m_ = declare_parameter<double>("loop_max_correction_m", 1.0);
	loopMaxCorrection_deg_ = declare_parameter<double>("loop_max_correction_deg", 15.0);
	loopSearchRadius_m_ = declare_parameter<double>("loop_search_radius_m", 4.0);
	// Published pose: the frontend's (keyframe-consistent, loop-corrected, IMU-predicted while
	// lost) or the loosely coupled VIO filter's. The dense map is built on the frontend's.
	publishFusedPose_ = declare_parameter<bool>("publish_fused_pose", false);
	publishTf_ = declare_parameter<bool>("publish_tf", true);
	maxFrameQueue_ = static_cast<std::size_t>(declare_parameter<int>("max_frame_queue", 2));
	sparsePeriod_s_ = declare_parameter<double>("sparse_publish_period_s", 1.0);
	densePeriod_s_ = declare_parameter<double>("dense_publish_period_s", 3.0);
	denseVoxel_m_ = declare_parameter<double>("dense_voxel_m", 0.05);
	// Stereo depth noise grows with Z^2: indoors, far SGBM points are mostly streaks.
	denseMaxDepth_m_ = declare_parameter<double>("dense_max_depth_m", 5.0);
	// Dense stereo inside RigVis (per keyframe). Defaults are for KITTI (outdoor, far): indoors the
	// near range matters, sim: fx 320 px, baseline 0.16 m -> at image_scale 0.5 the closest depth with
	// 96 disparities is 160*0.16/96 = 0.27 m.
	denseMinDepthSgbm_m_ = declare_parameter<double>("dense_min_depth_m", 0.3);
	denseNumDisp_ = declare_parameter<int>("dense_num_disparities", 96);      // multiple of 16
	denseImageScale_ = declare_parameter<double>("dense_image_scale", 0.5);
	denseEveryNth_ = declare_parameter<int>("dense_every_nth_keyframe", 2);
	densePixelStride_ = declare_parameter<int>("dense_pixel_stride", 2);
	denseColor_ = declare_parameter<bool>("dense_color", true);            // RGB from the left camera
	denseMinHits_ = declare_parameter<int>("dense_min_hits", 2);            // points per voxel to publish it
	denseMapping_ = declare_parameter<bool>("dense_mapping", true);
	denseIcp_ = declare_parameter<bool>("dense_icp", false);
	localBa_ = declare_parameter<bool>("local_bundle_adjustment", true);
	outputDir_ = declare_parameter<std::string>("output_dir", "");

	vioGyroNoise_ = declare_parameter<double>("vio.gyro_noise", -1.0);
	vioAccelNoise_ = declare_parameter<double>("vio.accel_noise", -1.0);
	vioGyroWalk_ = declare_parameter<double>("vio.gyro_bias_walk", -1.0);
	vioAccelWalk_ = declare_parameter<double>("vio.accel_bias_walk", -1.0);

	const auto latched = rclcpp::QoS(1).reliable().transient_local();
	odomPub_ = create_publisher<nav_msgs::msg::Odometry>("/rigvis/odom", 10);
	pathPub_ = create_publisher<nav_msgs::msg::Path>("/rigvis/path", latched);
	gtPathPub_ = create_publisher<nav_msgs::msg::Path>("/rigvis/ground_truth_path", latched);
	sparsePub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/rigvis/map_sparse", latched);
	densePub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/rigvis/map_dense", latched);
	tfBroadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
	staticTfBroadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

	leftInfoSub_ = create_subscription<CameraInfo>(
		leftInfoTopic_, rclcpp::SensorDataQoS(),
		[this](CameraInfo::ConstSharedPtr m) {
		std::scoped_lock lock(infoMutex_);
		if (!leftInfo_) {leftInfo_ = *m;}
		});
	rightInfoSub_ = create_subscription<CameraInfo>(
		rightInfoTopic_, rclcpp::SensorDataQoS(),
		[this](CameraInfo::ConstSharedPtr m) {
		std::scoped_lock lock(infoMutex_);
		if (!rightInfo_) {rightInfo_ = *m;}
		});

	if (useImu_) {
		imuSub_ = create_subscription<sensor_msgs::msg::Imu>(
		imuTopic_, rclcpp::SensorDataQoS(),
		[this](sensor_msgs::msg::Imu::ConstSharedPtr m) {onImu(*m);});
	}

	if (!groundTruthTopic_.empty()) {
		gtSub_ = create_subscription<geometry_msgs::msg::Pose>(
		groundTruthTopic_, rclcpp::SensorDataQoS(),
		[this](geometry_msgs::msg::Pose::ConstSharedPtr m) {
			std::scoped_lock lock(gtMutex_);
			latestGt_ = isometryFromPose(*m);
		});
	}

	const auto imageQos = rclcpp::SensorDataQoS().get_rmw_qos_profile();
	leftSub_.subscribe(this, leftImageTopic_, imageQos);
	rightSub_.subscribe(this, rightImageTopic_, imageQos);
	sync_ = std::make_shared<message_filters::Synchronizer<StereoPolicy>>(
		StereoPolicy(10), leftSub_, rightSub_);
	sync_->registerCallback(
		std::bind(&RigVisBridgeNode::onStereo, this, std::placeholders::_1, std::placeholders::_2));

	worker_ = std::thread([this] {workerLoop();});

	RCLCPP_INFO(
		get_logger(), "RigVis bridge up. Waiting for camera_info on %s and %s",
		leftInfoTopic_.c_str(), rightInfoTopic_.c_str());
	}

	~RigVisBridgeNode() override
	{
		stop_ = true;
		queueCv_.notify_all();
		if (worker_.joinable()) {worker_.join();}
		exportOutputs();
	}

private:
	// ---------------------------------------------------------------- callbacks
	void onImu(const sensor_msgs::msg::Imu & m)
	{
		RigVis::ImuSample s;
		s.timestamp_s = rclcpp::Time(m.header.stamp).seconds();
		// Gazebo IMU on base_link is FLU, specific force (+9.81 z at rest):
		// same convention as KITTI OXTS, which RigVis was written for.
		s.acceleration = Eigen::Vector3d(
			m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z);
		s.angularVel = Eigen::Vector3d(m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z);
		std::scoped_lock lock(queueMutex_);
		imuQueue_.push_back(s);
		queueCv_.notify_one();
	}

	void onStereo(const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right)
	{
		StereoInput in;
		try {
			in.left = cv_bridge::toCvCopy(left, sensor_msgs::image_encodings::MONO8)->image;
			in.right = cv_bridge::toCvCopy(right, sensor_msgs::image_encodings::MONO8)->image;
			if (denseColor_) {
				in.color = cv_bridge::toCvCopy(left, sensor_msgs::image_encodings::BGR8)->image;
			}
		} catch (const std::exception & e) {
			RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "cv_bridge: %s", e.what());
			return;
		}
		in.stamp = left->header.stamp;
		in.timestamp_s = rclcpp::Time(left->header.stamp).seconds();

		std::scoped_lock lock(queueMutex_);
		frameQueue_.push_back(std::move(in));
		while (frameQueue_.size() > maxFrameQueue_) {
			frameQueue_.pop_front();  // SLAM slower than the camera: drop the oldest
			++droppedFrames_;
		}
		queueCv_.notify_one();
	}

	// ---------------------------------------------------------------- worker
	bool tryCreateSlam()
	{
		std::scoped_lock lock(infoMutex_);
		if (!leftInfo_ || !rightInfo_) {return false;}

		RigVis::StereoCalibration calib;
		calib.left = calibrationFromInfo(*leftInfo_);
		calib.right = calibrationFromInfo(*rightInfo_);
		calib.left_from_right = bodyFromLeft_.inverse() * bodyFromRight_;
		calib.baseline_m = calib.left_from_right.translation().norm();
		// The sim's left camera is RGB: it is its own "color camera", so the projection into the
		// color image is just K of the left camera: [u v 1] ~ [K | 0] [X Y Z 1].
		calib.has_color_camera = denseColor_;
		calib.color_projection.setZero();
		calib.color_projection(0, 0) = calib.left.fx;
		calib.color_projection(1, 1) = calib.left.fy;
		calib.color_projection(0, 2) = calib.left.cx;
		calib.color_projection(1, 2) = calib.left.cy;
		calib.color_projection(2, 2) = 1.0;
		calib.has_imu_extrinsics = true;
		calib.camera_from_imu = bodyFromLeft_.inverse();  // IMU sits at base_link

		const Eigen::Vector3d t = calib.left_from_right.translation();
		if (std::abs(t.y()) > 1e-3 || std::abs(t.z()) > 1e-3 ||
			!calib.left_from_right.linear().isIdentity(1e-3))
		{
			RCLCPP_WARN(
			get_logger(),
			"Stereo pair is not a pure x-baseline (t = %.3f %.3f %.3f). RigVis assumes rectified input.",
			t.x(), t.y(), t.z());
		}
		if (!calib.left.is_rectified) {
			RCLCPP_WARN(get_logger(), "camera_info has distortion; RigVis expects rectified images.");
		}

		frontend_ = std::make_unique<RigVis::StereoFrontend>(calib);
		frontend_->setLocalBundleAdjustment(localBa_);
		frontend_->setDenseMapping(denseMapping_);
		frontend_->setDenseIcp(denseIcp_);
		frontend_->setMotionPriorGate(priorGateTranslation_m_, priorGateRotation_deg_);
		frontend_->setLoopLimits(loopMaxCorrection_m_, loopMaxCorrection_deg_, loopSearchRadius_m_);
		{
			RigVis::DenseCloudOptions opt = frontend_->denseOptions();
			opt.minDepthMeters = denseMinDepthSgbm_m_;
			opt.maxDepthMeters = std::max(denseMaxDepth_m_, denseMinDepthSgbm_m_ + 0.1);
			opt.numDisparities = std::max(16, (denseNumDisp_ / 16) * 16);
			opt.imageScale = denseImageScale_;
			opt.everyNthKeyframe = static_cast<std::size_t>(std::max(1, denseEveryNth_));
			opt.pixelStride = std::max(1, densePixelStride_);
			frontend_->setDenseOptions(opt);
		}

		fusion_ = std::make_unique<RigVis::VisualInertialFusion>(calib);
		RigVis::ImuNoise noise = fusion_->imuNoise();
		if (vioGyroNoise_ > 0.0) {noise.gyroMeasurementStd = vioGyroNoise_;}
		if (vioAccelNoise_ > 0.0) {noise.accelMeasurementStd = vioAccelNoise_;}
		if (vioGyroWalk_ > 0.0) {noise.gyroBiasWalkStd = vioGyroWalk_;}
		if (vioAccelWalk_ > 0.0) {noise.accelBiasWalkStd = vioAccelWalk_;}
		fusion_->setImuNoise(noise);

		RCLCPP_INFO(
			get_logger(), "RigVis created: %dx%d fx=%.1f fy=%.1f cx=%.1f cy=%.1f baseline=%.3f m, IMU %s",
			calib.left.width, calib.left.height, calib.left.fx, calib.left.fy, calib.left.cx,
			calib.left.cy, calib.baseline_m, useImu_ ? "on" : "off");
		return true;
	}

	void workerLoop()
	{
		while (!stop_) {
			if (!frontend_ && !tryCreateSlam()) {
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
			RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "Still waiting for camera_info...");
			continue;
			}

			StereoInput frame;
			std::vector<RigVis::ImuSample> imu;
			{
			std::unique_lock lock(queueMutex_);
			queueCv_.wait_for(lock, std::chrono::milliseconds(200), [this] {
				return stop_ || !frameQueue_.empty();
			});
			if (stop_) {break;}
			if (frameQueue_.empty()) {continue;}
			frame = std::move(frameQueue_.front());
			frameQueue_.pop_front();
			// Every IMU sample up to the image time goes in first (time order).
			while (!imuQueue_.empty() && imuQueue_.front().timestamp_s <= frame.timestamp_s) {
				imu.push_back(imuQueue_.front());
				imuQueue_.pop_front();
			}
			}
			processFrame(frame, imu);
		}
	}

	void processFrame(const StereoInput & in, const std::vector<RigVis::ImuSample> & imu)
	{
		if (in.timestamp_s <= lastFrameTime_s_) {return;}  // sim reset / out of order
		lastFrameTime_s_ = in.timestamp_s;

		for (const auto & s : imu) {
			if (s.timestamp_s > lastImuTime_s_) {
			fusion_->addImu(s);
			lastImuTime_s_ = s.timestamp_s;
			}
		}

		RigVis::StereoFrame stereo;
		stereo.timestamp_s = in.timestamp_s;
		stereo.left.timestamp_s = in.timestamp_s;
		stereo.right.timestamp_s = in.timestamp_s;
		stereo.left.image = in.left;
		stereo.right.image = in.right;
		stereo.color = in.color;

		if (useImu_ && imuMotionPrior_) {
			Eigen::Isometry3d previousFromCurrent;
			if (fusion_->predictCameraMotion(stereo.timestamp_s, previousFromCurrent)) {
				frontend_->setMotionPrior(previousFromCurrent);
			}
		}

		const auto t0 = std::chrono::steady_clock::now();
		frontend_->process(stereo);
		const double ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

		const RigVis::FrameStats & stats = frontend_->lastStats();
		const bool visualValid =
			(stats.path == "local" || stats.path == "prev_stereo" || stats.path == "init") &&
			!stats.loopCorrected;
		fusion_->addCameraFrame(stereo.timestamp_s, frontend_->currentPose(), visualValid);

		// Anchor RigVis' world to the parent frame when the map is first created.
		if (!anchored_ && stats.path == "init") {
			anchorMap(in.stamp);
		}
		if (!anchored_) {
			RCLCPP_INFO_THROTTLE(
			get_logger(), *get_clock(), 2000, "Waiting for map init (path=%s, stereo=%zu)",
			stats.path.c_str(), stats.stereoMatches);
			return;
		}

		const Eigen::Isometry3d worldFromCamera =
			(useImu_ && publishFusedPose_) ? fusion_->cameraPose() : frontend_->currentPose();
		const Eigen::Isometry3d mapFromBody = bodyFromLeft_ * worldFromCamera * bodyFromLeft_.inverse();
		publishPose(mapFromBody, in.stamp);

		const double now_s = in.timestamp_s;
		if (now_s - lastSparsePub_s_ >= sparsePeriod_s_) {
			publishSparse(in.stamp);
			lastSparsePub_s_ = now_s;
		}
		if (denseMapping_ && now_s - lastDensePub_s_ >= densePeriod_s_) {
			publishDense(in.stamp);
			lastDensePub_s_ = now_s;
		}

		RCLCPP_INFO_THROTTLE(
			get_logger(), *get_clock(), 2000,
			"t=%.2f path=%s%s feat=%zu stereo=%zu inl=%zu kf=%zu pts=%zu ba=%s loop=%s vio=%s %.1f ms drop=%zu",
			now_s, stats.path.c_str(), stats.rejectedByPrior ? "(imu-gate)" : "", stats.features,
			stats.stereoMatches, stats.localInliers,
			frontend_->keyframes().size(), frontend_->mapPoints().size(),
			stats.bundleAdjustmentRan ? "y" : "n", stats.loopCorrected ? "y" : "n",
			fusion_->initialized() ? "y" : "n", ms, droppedFrames_.load());
	}

	// ---------------------------------------------------------------- outputs
	void anchorMap(const builtin_interfaces::msg::Time & stamp)
	{
		Eigen::Isometry3d parentFromMap = Eigen::Isometry3d::Identity();
		{
			std::scoped_lock lock(gtMutex_);
			if (latestGt_) {
			parentFromMap = *latestGt_;  // map = body frame at init, placed at its true pose
			RCLCPP_INFO(get_logger(), "Map anchored to ground truth at init.");
			} else {
			RCLCPP_WARN(get_logger(), "No ground truth yet: %s -> %s is identity.",
				parentFrame_.c_str(), mapFrame_.c_str());
			}
		}
		parentFromMap_ = parentFromMap;
		if (publishTf_) {
			staticTfBroadcaster_->sendTransform(
			transformFromIsometry(parentFromMap, parentFrame_, mapFrame_, stamp));
		}
		anchored_ = true;
	}

	void publishPose(const Eigen::Isometry3d & mapFromBody, const builtin_interfaces::msg::Time & stamp)
	{
		nav_msgs::msg::Odometry odom;
		odom.header.stamp = stamp;
		odom.header.frame_id = mapFrame_;
		odom.child_frame_id = baseFrame_;
		odom.pose.pose = poseFromIsometry(mapFromBody);
		odomPub_->publish(odom);

		if (publishTf_) {
			tfBroadcaster_->sendTransform(transformFromIsometry(mapFromBody, mapFrame_, baseFrame_, stamp));
		}

		geometry_msgs::msg::PoseStamped ps;
		ps.header = odom.header;
		ps.pose = odom.pose.pose;
		path_.header = odom.header;
		path_.poses.push_back(ps);
		pathPub_->publish(path_);

		// Ground truth in the same map frame, for a direct visual comparison.
		std::optional<Eigen::Isometry3d> gt;
		{
			std::scoped_lock lock(gtMutex_);
			gt = latestGt_;
		}
		if (gt) {
			geometry_msgs::msg::PoseStamped g;
			g.header = odom.header;
			g.pose = poseFromIsometry(parentFromMap_.inverse() * *gt);
			gtPath_.header = odom.header;
			gtPath_.poses.push_back(g);
			gtPathPub_->publish(gtPath_);
		}
	}

	void publishSparse(const builtin_interfaces::msg::Time & stamp)
	{
		const auto & points = frontend_->mapPoints();
		std::vector<Eigen::Vector3f> xyz;
		std::vector<std::uint8_t> gray;
		xyz.reserve(points.size());
		gray.reserve(3 * points.size());
		for (const auto & p : points) {
			if (!p.valid) {continue;}
			xyz.push_back((bodyFromLeft_ * p.positionWorld).cast<float>());
			gray.push_back(p.intensity);
			gray.push_back(p.intensity);
			gray.push_back(p.intensity);
		}
		sparsePub_->publish(makeCloud(xyz, gray, stamp));
	}

	void publishDense(const builtin_interfaces::msg::Time & stamp)
	{
#if !RIGVIS_HAS_DENSE_ACCESSOR
	(void)stamp;
	RCLCPP_WARN_ONCE(get_logger(),
		"Live dense map off: add `denseClouds()` getter to RigVis' StereoFrontend (PLY export still works).");
	return;
#else
	struct Voxel
	{
		Eigen::Vector3d sum = Eigen::Vector3d::Zero();
		Eigen::Vector3d rgb = Eigen::Vector3d::Zero();
		int n = 0;
	};
	const double inv = 1.0 / denseVoxel_m_;
	auto key = [inv](const Eigen::Vector3d & p) {
		constexpr std::int64_t off = 1 << 20;
		auto cell = [&](double v) {
			return static_cast<std::uint64_t>(
				(static_cast<std::int64_t>(std::floor(v * inv)) + off) & 0x1FFFFF);
			};
		return (cell(p.x()) << 42) | (cell(p.y()) << 21) | cell(p.z());
		};

	std::unordered_map<std::uint64_t, Voxel> voxels;
	const auto & keyframes = frontend_->keyframes();
	for (const auto & [id, cloud] : frontend_->denseClouds()) {
		if (id >= keyframes.size() || !keyframes[id].active) {continue;}
		const Eigen::Isometry3d mapFromCam = bodyFromLeft_ * keyframes[id].worldFromCamera;
		const bool hasRgb = cloud.rgb.size() == 3 * cloud.pointsCamera.size();
		for (std::size_t i = 0; i < cloud.pointsCamera.size(); ++i) {
		const double depth = cloud.pointsCamera[i].z();   // camera z = depth
		if (depth > denseMaxDepth_m_ || depth < denseMinDepthSgbm_m_) {continue;}
		const Eigen::Vector3d p = mapFromCam * cloud.pointsCamera[i].cast<double>();
		Voxel & v = voxels[key(p)];
		v.sum += p;
		if (hasRgb) {
			v.rgb += Eigen::Vector3d(cloud.rgb[3 * i], cloud.rgb[3 * i + 1], cloud.rgb[3 * i + 2]);
		} else {
			v.rgb += Eigen::Vector3d::Constant(cloud.intensity[i]);
		}
		++v.n;
		}
	}
	std::vector<Eigen::Vector3f> xyz;
	std::vector<std::uint8_t> rgb;
	xyz.reserve(voxels.size());
	rgb.reserve(3 * voxels.size());
	for (const auto & [k, v] : voxels) {
		if (v.n < denseMinHits_) {continue;}   // a voxel hit by one stray SGBM pixel is noise
		xyz.push_back((v.sum / v.n).cast<float>());
		for (int c = 0; c < 3; ++c) {rgb.push_back(static_cast<std::uint8_t>(v.rgb[c] / v.n));}
	}
	densePub_->publish(makeCloud(xyz, rgb, stamp));
#endif
	}

	sensor_msgs::msg::PointCloud2 makeCloud(
	const std::vector<Eigen::Vector3f> & xyz, const std::vector<std::uint8_t> & rgb,   // 3 per point
	const builtin_interfaces::msg::Time & stamp) const
	{
	sensor_msgs::msg::PointCloud2 cloud;
	cloud.header.stamp = stamp;
	cloud.header.frame_id = mapFrame_;
	sensor_msgs::PointCloud2Modifier mod(cloud);
	mod.setPointCloud2FieldsByString(2, "xyz", "rgb");
	mod.resize(xyz.size());
	sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
	sensor_msgs::PointCloud2Iterator<std::uint8_t> r(cloud, "r"), g(cloud, "g"), b(cloud, "b");
	for (std::size_t i = 0; i < xyz.size(); ++i, ++x, ++y, ++z, ++r, ++g, ++b) {
		*x = xyz[i].x();
		*y = xyz[i].y();
		*z = xyz[i].z();
		*r = rgb[3 * i];
		*g = rgb[3 * i + 1];
		*b = rgb[3 * i + 2];
	}
	return cloud;
	}

	void exportOutputs()
	{
		if (outputDir_.empty() || !frontend_ || !anchored_) {return;}
		try {
			std::filesystem::create_directories(outputDir_);
			const std::filesystem::path d(outputDir_);
			frontend_->exportSparseMapPly((d / "map_sparse.ply").string());
			frontend_->exportDenseMapPly((d / "map_dense.ply").string(), 0.05);
			frontend_->exportCamerasPly((d / "map_cameras.ply").string());
			frontend_->exportKeyframesCsv((d / "keyframes.csv").string());
			std::ofstream f(d / "trajectory_final.txt");
			f.precision(9);
			for (const auto & pose : frontend_->finalTrajectory()) {RigVis::writeKittiPose(f, pose);}
			std::cout << "[rigvis_bridge] exported map + trajectory to " << outputDir_ << std::endl;
		} catch (const std::exception & e) {
			std::cerr << "[rigvis_bridge] export failed: " << e.what() << std::endl;
		}
	}

	// ---------------------------------------------------------------- members
	std::string leftImageTopic_, rightImageTopic_, leftInfoTopic_, rightInfoTopic_;
	std::string imuTopic_, groundTruthTopic_;
	std::string parentFrame_, mapFrame_, baseFrame_, outputDir_;
	Eigen::Isometry3d bodyFromLeft_ = Eigen::Isometry3d::Identity();
	Eigen::Isometry3d bodyFromRight_ = Eigen::Isometry3d::Identity();
	Eigen::Isometry3d parentFromMap_ = Eigen::Isometry3d::Identity();
	bool imuMotionPrior_ = true, publishFusedPose_ = false;
	double priorGateTranslation_m_ = 0.20, priorGateRotation_deg_ = 6.0;
	double loopMaxCorrection_m_ = 1.0, loopMaxCorrection_deg_ = 15.0, loopSearchRadius_m_ = 4.0;
	bool useImu_ = true, publishTf_ = true, denseMapping_ = true, denseIcp_ = false, localBa_ = true;
	std::size_t maxFrameQueue_ = 2;
	double sparsePeriod_s_ = 1.0, densePeriod_s_ = 3.0, denseVoxel_m_ = 0.05, denseMaxDepth_m_ = 5.0;
	double denseMinDepthSgbm_m_ = 0.3, denseImageScale_ = 0.5;
	int denseNumDisp_ = 96, denseEveryNth_ = 2, densePixelStride_ = 2, denseMinHits_ = 2;
	bool denseColor_ = true;
	double vioGyroNoise_ = -1.0, vioAccelNoise_ = -1.0, vioGyroWalk_ = -1.0, vioAccelWalk_ = -1.0;

	std::mutex infoMutex_;
	std::optional<CameraInfo> leftInfo_, rightInfo_;
	std::mutex gtMutex_;
	std::optional<Eigen::Isometry3d> latestGt_;

	std::mutex queueMutex_;
	std::condition_variable queueCv_;
	std::deque<StereoInput> frameQueue_;
	std::deque<RigVis::ImuSample> imuQueue_;
	std::atomic<std::size_t> droppedFrames_{0};
	std::atomic<bool> stop_{false};
	std::thread worker_;

	// Worker-thread only.
	std::unique_ptr<RigVis::StereoFrontend> frontend_;
	std::unique_ptr<RigVis::VisualInertialFusion> fusion_;
	bool anchored_ = false;
	double lastFrameTime_s_ = -1.0, lastImuTime_s_ = -1.0;
	double lastSparsePub_s_ = -1e9, lastDensePub_s_ = -1e9;
	nav_msgs::msg::Path path_, gtPath_;

	rclcpp::Subscription<CameraInfo>::SharedPtr leftInfoSub_, rightInfoSub_;
	rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imuSub_;
	rclcpp::Subscription<geometry_msgs::msg::Pose>::SharedPtr gtSub_;
	message_filters::Subscriber<Image> leftSub_, rightSub_;
	std::shared_ptr<message_filters::Synchronizer<StereoPolicy>> sync_;

	rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odomPub_;
	rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pathPub_, gtPathPub_;
	rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr sparsePub_, densePub_;
	std::unique_ptr<tf2_ros::TransformBroadcaster> tfBroadcaster_;
	std::unique_ptr<tf2_ros::StaticTransformBroadcaster> staticTfBroadcaster_;
};

int main(int argc, char ** argv)
{
	rclcpp::init(argc, argv);
	{
	auto node = std::make_shared<RigVisBridgeNode>();
	rclcpp::spin(node);
	}  // destructor joins the worker and exports before shutdown
	rclcpp::shutdown();
	return 0;
}
