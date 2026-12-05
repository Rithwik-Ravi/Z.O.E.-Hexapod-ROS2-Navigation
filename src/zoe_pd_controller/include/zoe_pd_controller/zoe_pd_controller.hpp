#ifndef ZOE_PD_CONTROLLER__ZOE_PD_CONTROLLER_HPP_
#define ZOE_PD_CONTROLLER__ZOE_PD_CONTROLLER_HPP_

#include <memory>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/subscription.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "realtime_tools/realtime_buffer.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

namespace zoe_pd_controller
{

class ZoePDController : public controller_interface::ControllerInterface
{
public:
  ZoePDController() = default;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  std::vector<std::string> joint_names_;
  std::vector<double> default_positions_;
  double kp_{16.0};
  double kd_{1.6};
  double implicit_kd_{0.0};
  double effort_limit_{2.5};
  double velocity_limit_{4.71};

  realtime_tools::RealtimeBuffer<std::shared_ptr<std::vector<double>>> rt_cmd_buffer_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_sub_;
};

}  // namespace zoe_pd_controller

#endif  // ZOE_PD_CONTROLLER__ZOE_PD_CONTROLLER_HPP_

