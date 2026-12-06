#include "zoe_pd_controller/zoe_pd_controller.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace zoe_pd_controller
{

controller_interface::CallbackReturn ZoePDController::on_init()
{
  try {
    auto_declare<std::vector<std::string>>("joints", std::vector<std::string>{});
    auto_declare<std::vector<double>>("default_positions", std::vector<double>{});
    auto_declare<double>("kp", 16.0);
    auto_declare<double>("kd", 1.6);
    auto_declare<double>("implicit_kd", 0.0);
    auto_declare<double>("effort_limit", 2.5);
    auto_declare<double>("velocity_limit", 4.71);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_node()->get_logger(), "Exception during on_init: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn ZoePDController::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  joint_names_ = get_node()->get_parameter("joints").as_string_array();
  if (joint_names_.empty()) {
    RCLCPP_ERROR(get_node()->get_logger(), "'joints' parameter is empty");
    return controller_interface::CallbackReturn::ERROR;
  }

  default_positions_ = get_node()->get_parameter("default_positions").as_double_array();
  if (!default_positions_.empty() && default_positions_.size() != joint_names_.size()) {
    RCLCPP_ERROR(
      get_node()->get_logger(),
      "'default_positions' size (%zu) != 'joints' size (%zu)",
      default_positions_.size(), joint_names_.size());
    return controller_interface::CallbackReturn::ERROR;
  }

  kp_ = get_node()->get_parameter("kp").as_double();
  kd_ = get_node()->get_parameter("kd").as_double();
  implicit_kd_ = get_node()->get_parameter("implicit_kd").as_double();
  effort_limit_ = get_node()->get_parameter("effort_limit").as_double();
  velocity_limit_ = get_node()->get_parameter("velocity_limit").as_double();

  rt_cmd_buffer_.writeFromNonRT(nullptr);

  cmd_sub_ = get_node()->create_subscription<std_msgs::msg::Float64MultiArray>(
    "~/commands", rclcpp::SystemDefaultsQoS(),
    [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
      if (msg->data.size() != joint_names_.size()) {
        RCLCPP_WARN_THROTTLE(
          get_node()->get_logger(), *get_node()->get_clock(), 2000,
          "Ignoring command of size %zu (expected %zu)",
          msg->data.size(), joint_names_.size());
        return;
      }
      for (double v : msg->data) {
        if (!std::isfinite(v)) {
          RCLCPP_WARN_THROTTLE(
            get_node()->get_logger(), *get_node()->get_clock(), 2000,
            "Ignoring non-finite command value");
          return;
        }
      }
      auto cmd_ptr = std::make_shared<std::vector<double>>(msg->data);
      rt_cmd_buffer_.writeFromNonRT(cmd_ptr);
    });

  RCLCPP_INFO(
    get_node()->get_logger(),
    "Configured ZoePDController: %zu joints, kp=%.2f, kd=%.2f, implicit_kd=%.2f, effort_limit=%.2f, vel_limit=%.2f",
    joint_names_.size(), kp_, kd_, implicit_kd_, effort_limit_, velocity_limit_);

  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
ZoePDController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration cfg;
  cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  cfg.names.reserve(joint_names_.size());
  for (const auto & jname : joint_names_) {
    cfg.names.push_back(jname + "/" + hardware_interface::HW_IF_EFFORT);
  }
  return cfg;
}

controller_interface::InterfaceConfiguration
ZoePDController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration cfg;
  cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  cfg.names.reserve(joint_names_.size() * 2);
  for (const auto & jname : joint_names_) {
    cfg.names.push_back(jname + "/" + hardware_interface::HW_IF_POSITION);
    cfg.names.push_back(jname + "/" + hardware_interface::HW_IF_VELOCITY);
  }
  return cfg;
}

controller_interface::CallbackReturn ZoePDController::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  std::vector<double> init_pos(joint_names_.size(), 0.0);
  if (default_positions_.size() == joint_names_.size()) {
    init_pos = default_positions_;
  } else {
    for (size_t i = 0; i < joint_names_.size(); ++i) {
      init_pos[i] = state_interfaces_[2 * i].get_value();
    }
  }
  rt_cmd_buffer_.writeFromNonRT(std::make_shared<std::vector<double>>(init_pos));
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn ZoePDController::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  for (size_t i = 0; i < command_interfaces_.size(); ++i) {
    command_interfaces_[i].set_value(0.0);
  }
  rt_cmd_buffer_.writeFromNonRT(nullptr);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type ZoePDController::update(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  const auto cmd_ptr = *rt_cmd_buffer_.readFromRT();
  if (!cmd_ptr || cmd_ptr->size() != joint_names_.size()) {
    for (size_t i = 0; i < command_interfaces_.size(); ++i) {
      command_interfaces_[i].set_value(0.0);
    }
    return controller_interface::return_type::OK;
  }

  const auto & q_des = *cmd_ptr;
  for (size_t i = 0; i < joint_names_.size(); ++i) {
    const double q = state_interfaces_[2 * i].get_value();
    const double dq = state_interfaces_[2 * i + 1].get_value();
    double tau_total = kp_ * (q_des[i] - q) - (kd_ + implicit_kd_) * dq;

    if (velocity_limit_ > 0.0) {
      if (dq > velocity_limit_ && tau_total > 0.0) {
        tau_total = 0.0;
      } else if (dq < -velocity_limit_ && tau_total < 0.0) {
        tau_total = 0.0;
      }
    }

    tau_total = std::clamp(tau_total, -effort_limit_, effort_limit_);
    // Compensate for URDF implicit damping so net joint torque equals tau_total.
    // Clamp feed-forward velocity to velocity_limit_ to guard against contact spikes.
    const double dq_ff = (velocity_limit_ > 0.0)
      ? std::clamp(dq, -velocity_limit_, velocity_limit_)
      : dq;
    const double tau_cmd = tau_total + implicit_kd_ * dq_ff;
    command_interfaces_[i].set_value(tau_cmd);
  }

  return controller_interface::return_type::OK;
}

}  // namespace zoe_pd_controller

PLUGINLIB_EXPORT_CLASS(
  zoe_pd_controller::ZoePDController,
  controller_interface::ControllerInterface)

